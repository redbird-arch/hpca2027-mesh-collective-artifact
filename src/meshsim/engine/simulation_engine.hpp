#pragma once

#include "../core/types.hpp"
#include "../core/config_parser.hpp"
#include "../event/event.hpp"
#include "../component/component.hpp"
#include "../component/card.hpp"
#include "../component/link.hpp"
#include "../component/compute_resource.hpp"
#include "../component/memory_node.hpp"
#include "dependency_tracker.hpp"
#include "thread_pool.hpp"
#include <vector>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <memory>
#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>
#include <condition_variable>

namespace meshsim {

struct SimulationStats {
    size_t total_events = 0;
    size_t completed_events = 0;
    Time max_time_reached = 0;
    double wall_clock_time_ms = 0;
};

struct LocalResourceIds {
    std::vector<ComponentId> compute_resources;
    std::vector<ComponentId> memory_nodes;
};

// Barrier for thread synchronization in multi-threaded simulation
// Reusable barrier that allows threads to synchronize at phase boundaries
class SimulationBarrier {
public:
    explicit SimulationBarrier(size_t num_threads)
        : num_threads_(num_threads), count_(0), generation_(0) {}

    // Wait at barrier, returns when all threads have arrived
    void wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        size_t gen = generation_;
        if (++count_ == num_threads_) {
            // Last thread to arrive - release all
            generation_++;
            count_ = 0;
            cv_.notify_all();
        } else {
            // Wait for other threads
            cv_.wait(lock, [this, gen] { return gen != generation_; });
        }
    }

    void reset(size_t num_threads) {
        std::lock_guard<std::mutex> lock(mutex_);
        num_threads_ = num_threads;
        count_ = 0;
        generation_ = 0;
    }

private:
    size_t num_threads_;
    size_t count_;
    size_t generation_;
    std::mutex mutex_;
    std::condition_variable cv_;
};

// Global ready queue for event-driven architecture
// Stores components that have ready events waiting to be processed
class ActiveComponentQueue {
public:
    void push(Component* comp) {
        std::lock_guard<std::mutex> lock(mutex_);
        // Only add if not already in queue (avoid duplicates)
        if (in_queue_.find(comp) == in_queue_.end()) {
            queue_.push_back(comp);
            in_queue_.insert(comp);
        }
        cv_.notify_one();
    }

    Component* pop() {
        std::unique_lock<std::mutex> lock(mutex_);
        if (queue_.empty()) {
            return nullptr;
        }
        Component* comp = queue_.front();
        queue_.pop_front();
        in_queue_.erase(comp);
        return comp;
    }

    // Wait for a component or timeout
    Component* waitPop(std::chrono::microseconds timeout) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (queue_.empty()) {
            cv_.wait_for(lock, timeout, [this] { return !queue_.empty() || stopped_; });
        }
        if (queue_.empty() || stopped_) {
            return nullptr;
        }
        Component* comp = queue_.front();
        queue_.pop_front();
        in_queue_.erase(comp);
        return comp;
    }

    bool empty() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return queue_.empty();
    }

    size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return queue_.size();
    }

    void stop() {
        std::lock_guard<std::mutex> lock(mutex_);
        stopped_ = true;
        cv_.notify_all();
    }

    void reset() {
        std::lock_guard<std::mutex> lock(mutex_);
        queue_.clear();
        in_queue_.clear();
        stopped_ = false;
    }

private:
    std::deque<Component*> queue_;
    std::unordered_set<Component*> in_queue_;  // For O(1) duplicate check
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    bool stopped_ = false;
};

class SimulationEngine {
public:
    explicit SimulationEngine(const SimulationConfig& config);
    ~SimulationEngine();

    // Create components
    ComponentId createCard();
    ComponentId createLink();
    ComponentId createLink(ComponentId src_card, ComponentId dst_card);
    ComponentId createComputeResource(ComponentId attached_card = INVALID_COMPONENT_ID,
                                      ComponentId memory_node = INVALID_COMPONENT_ID);
    ComponentId createMemoryNode(ComponentId attached_card = INVALID_COMPONENT_ID);
    LocalResourceIds createDefaultLocalResourcesForCards(const std::vector<ComponentId>& cards);
    void attachComputeResourceToMemory(ComponentId compute_resource, ComponentId memory_node);

    ComponentId getDefaultComputeResource(ComponentId card, size_t slot = 0) const;
    ComponentId getDefaultMemoryNode(ComponentId card, size_t slot = 0) const;
    ComponentId resolveMemoryNodeForComponent(ComponentId component_id) const;
    void applyMemoryRelease(ComponentId memory_node, uint64_t bits, Time time, EventId event_id,
                            EventKind kind);
    void applyMemoryStore(ComponentId memory_node, uint64_t bits, Time time, EventId event_id,
                          EventKind kind);

    // Add events (call before run)
    void addEvent(Event event);
    void addEvents(std::vector<Event> events);

    // Run simulation
    SimulationStats run();

    // Get results
    const std::vector<Event>& getEvents() const { return events_; }
    Component* getComponent(ComponentId id);
    std::vector<ExecutionRecord> getComponentLog(ComponentId id);

    // Export results (files saved to config_.output_dir)
    void exportResults();
    void exportEventTrace(const std::string& filepath);
    void exportComponentLogs(const std::string& filepath);
    void exportCapacityUsage(const std::string& filepath);

    // Get output directory
    const std::string& getOutputDir() const { return config_.output_dir; }

    // Get configuration
    const SimulationConfig& getConfig() const { return config_; }

    // Reset engine state for next task (keeps components, clears events)
    void resetForNextTask();

    // Called by DependencyTracker when an event becomes ready
    void onEventReady(Event* event);

private:
    void processComponent(Component* component);
    bool isSimulationComplete();
    Time getMaxLocalTime();
    void workerLoop();  // Worker thread function (legacy)
    void workerLoopPartitioned(size_t thread_id);  // Partitioned worker

    SimulationConfig config_;
    std::vector<Event> events_;
    std::vector<std::unique_ptr<Component>> components_;
    std::unordered_map<ComponentId, Component*> component_map_;
    DependencyTracker dependency_tracker_;

    // Event-driven architecture
    ActiveComponentQueue active_queue_;
    std::vector<std::thread> workers_;

    // Component partitioning for reduced contention
    std::vector<std::vector<Component*>> thread_components_;  // Components owned by each thread
    std::vector<std::atomic<bool>> thread_has_work_;          // Per-thread work flags

    std::atomic<size_t> completed_events_{0};
    std::atomic<bool> running_{false};

    // Global barrier synchronization for CMB-like behavior
    std::atomic<Time> global_safe_time_{0};      // Current safe time window (legacy)
    std::atomic<uint32_t> global_safe_order_{0}; // Current safe order window
    std::atomic<size_t> barrier_count_{0};       // Threads waiting at barrier
    std::atomic<size_t> barrier_phase_{0};       // Barrier phase for proper sync
    std::mutex barrier_mutex_;
    std::condition_variable barrier_cv_;

    // Thread pool for optimized multi-threaded execution
    std::unique_ptr<SimulationBarrier> worker_barrier_;  // Barrier for phase sync
    std::atomic<bool> phase1_active_{false};             // Workers should process eligible events
    std::atomic<size_t> phase1_progress_{0};             // Events processed in current phase1
    std::vector<std::atomic<size_t>> worker_progress_;   // Per-worker progress counters

    void runWithGlobalBarrier();  // Main simulation loop with barrier sync (legacy multi-threaded)
    void runSingleThreaded();     // Single-threaded simulation loop (correct ordering)
    void runMultiThreaded();      // Multi-threaded with thread pool and barrier sync
    void poolWorkerLoop(size_t thread_id);  // Persistent worker thread function
    Time computeMinReadyTime();   // Get minimum start_time across all ready events
    uint32_t computeMinReadyOrder();  // Get minimum order across all ready events
    void workerLoopWithBarrier(size_t thread_id);  // Worker with safe order constraint (legacy)

    // Multi-threaded helpers
    void executeEligibleEventsParallel();   // Phase 1: Execute eligible events in parallel
    Time computeGlobalMinStartTime();       // Find global minimum start_time for time advancement
    void advanceTimeGlobal(Time global_min); // Phase 2: Advance time at global minimum

    // Chain analysis for deadlock detection
    ChainAnalyzer chain_analyzer_;
    std::unordered_map<EventId, Event*> event_map_;  // For chain analysis lookups

    ComponentId next_component_id_ = 0;

    std::unordered_map<ComponentId, std::vector<ComponentId>> card_compute_resources_;
    std::unordered_map<ComponentId, std::vector<ComponentId>> card_memory_nodes_;
    std::unordered_map<ComponentId, ComponentId> compute_resource_memory_;
};

} // namespace meshsim
