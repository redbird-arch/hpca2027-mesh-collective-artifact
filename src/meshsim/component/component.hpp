#pragma once

#include "../core/types.hpp"
#include "../event/event.hpp"
#include <queue>
#include <vector>
#include <mutex>
#include <atomic>
#include <functional>
#include <limits>

namespace meshsim {

// Execution record for logging
struct ExecutionRecord {
    EventId event_id;
    Time start_time;
    Time end_time;
    EventKind kind = EventKind::COMPUTE;
};

// Comparator for priority queue - events with lower order have higher priority
// Start time is used as tie-breaker when orders are equal
// Ready order (FIFO) is final tie-breaker: events that became ready earlier run first
struct EventStartTimeComparator {
    bool operator()(const Event* a, const Event* b) const {
        // Return true if a should come AFTER b (min-heap behavior)

        // Order first - lower order = higher priority
        if (a->order != b->order) {
            return a->order > b->order;
        }
        // Tie-break by start_time (lower time = higher priority)
        Time a_time = a->start_time.load(std::memory_order_acquire);
        Time b_time = b->start_time.load(std::memory_order_acquire);
        if (a_time != b_time) {
            return a_time > b_time;
        }
        // Tie-break by ready_order (lower = became ready earlier = higher priority)
        if (a->ready_order != b->ready_order) {
            return a->ready_order > b->ready_order;
        }
        // Final tie-break by event_id for deterministic ordering
        return a->event_id > b->event_id;
    }
};

// Base component class - optimized for reduced lock contention
class Component {
public:
    Component(ComponentId id, ComponentType type)
        : id_(id), type_(type), local_time_(0), busy_(false),
          ready_count_(0), pending_count_(0) {}

    virtual ~Component() = default;

    // Getters (lock-free where possible)
    ComponentId getId() const { return id_; }
    ComponentType getType() const { return type_; }
    Time getLocalTime() const { return local_time_.load(std::memory_order_acquire); }
    bool isBusy() const { return busy_.load(std::memory_order_acquire); }

    // Add event to pending queue (waiting for dependencies)
    void addPendingEvent(Event* event) {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        pending_queue_.push(event);
        pending_count_.fetch_add(1, std::memory_order_release);
    }

    // Move event from pending to ready (called when dependencies satisfied)
    void moveToReady(Event* event) {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        event->ready_order = next_ready_order_++;
        ready_queue_.push(event);
        ready_count_.fetch_add(1, std::memory_order_release);
    }

    // Lock-free checks for work availability
    bool hasReadyEvents() const {
        return ready_count_.load(std::memory_order_acquire) > 0;
    }

    bool hasPendingEvents() const {
        return pending_count_.load(std::memory_order_acquire) > 0;
    }

    bool hasAnyEvents() const {
        return hasReadyEvents() || hasPendingEvents();
    }

    // Try to get next ready event (returns nullptr if busy or no ready events)
    // Eligibility condition: start_time <= local_time
    // Among eligible events, pick by (order, start_time) - lower = higher priority
    // If no eligible events, pick the one with smallest start_time to advance time
    Event* tryGetNextEvent() {
        // Fast path: check without lock
        if (busy_.load(std::memory_order_acquire) ||
            ready_count_.load(std::memory_order_acquire) == 0) {
            return nullptr;
        }

        std::lock_guard<std::mutex> lock(queue_mutex_);
        // Double-check after acquiring lock
        if (busy_.load(std::memory_order_relaxed) || ready_queue_.empty()) {
            return nullptr;
        }

        Time local = local_time_.load(std::memory_order_acquire);

        // Check if top event is eligible (fast path)
        Event* top = ready_queue_.top();
        Time top_start = top->start_time.load(std::memory_order_acquire);
        if (top_start <= local) {
            // Top event is eligible, return it
            ready_queue_.pop();
            ready_count_.fetch_sub(1, std::memory_order_release);
            busy_.store(true, std::memory_order_release);
            return top;
        }

        // Top event is not eligible, need to scan for:
        // 1. Best eligible event by (order, start_time)
        // 2. Event with smallest start_time (fallback if no eligible)
        std::vector<Event*> temp;
        Event* best_eligible = nullptr;
        Event* smallest_start_event = top;
        Time smallest_start_time = top_start;

        // Pop all events to scan
        while (!ready_queue_.empty()) {
            Event* e = ready_queue_.top();
            ready_queue_.pop();
            temp.push_back(e);

            Time e_start = e->start_time.load(std::memory_order_acquire);

            // Track smallest start_time for fallback
            if (e_start < smallest_start_time) {
                smallest_start_time = e_start;
                smallest_start_event = e;
            }

            // Check if eligible
            if (e_start <= local) {
                // First eligible event found (queue was sorted by order, start_time)
                // so this is the best eligible event
                if (!best_eligible) {
                    best_eligible = e;
                }
            }
        }

        // Choose: best eligible if exists, otherwise smallest start_time
        Event* chosen = best_eligible ? best_eligible : smallest_start_event;

        // Put non-chosen events back
        for (Event* e : temp) {
            if (e != chosen) {
                ready_queue_.push(e);
            }
        }

        ready_count_.fetch_sub(1, std::memory_order_release);
        busy_.store(true, std::memory_order_release);
        return chosen;
    }

    // Try to get next ELIGIBLE event only (for parallel phase)
    // Returns nullptr if no eligible event or component is busy
    // Does NOT fall back to non-eligible events (that's for sequential phase)
    Event* tryGetEligibleEvent() {
        // Fast path: check without lock
        if (busy_.load(std::memory_order_acquire) ||
            ready_count_.load(std::memory_order_acquire) == 0) {
            return nullptr;
        }

        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (busy_.load(std::memory_order_relaxed) || ready_queue_.empty()) {
            return nullptr;
        }

        Time local = local_time_.load(std::memory_order_acquire);

        // Fast path: check if top event is eligible
        Event* top = ready_queue_.top();
        Time top_start = top->start_time.load(std::memory_order_acquire);
        if (top_start <= local) {
            ready_queue_.pop();
            ready_count_.fetch_sub(1, std::memory_order_release);
            busy_.store(true, std::memory_order_release);
            return top;
        }

        // Top is not eligible - scan for any eligible event
        std::vector<Event*> temp;
        Event* best_eligible = nullptr;

        while (!ready_queue_.empty()) {
            Event* e = ready_queue_.top();
            ready_queue_.pop();
            temp.push_back(e);

            Time e_start = e->start_time.load(std::memory_order_acquire);
            if (e_start <= local && !best_eligible) {
                best_eligible = e;
                // Don't break - need to empty queue to restore it
            }
        }

        // Restore non-chosen events
        for (Event* e : temp) {
            if (e != best_eligible) {
                ready_queue_.push(e);
            }
        }

        if (best_eligible) {
            ready_count_.fetch_sub(1, std::memory_order_release);
            busy_.store(true, std::memory_order_release);
        }

        return best_eligible;  // nullptr if no eligible event
    }

    // Try to get eligible event with order <= safe_order
    // Returns nullptr if no such event or component is busy
    Event* tryGetEligibleEventWithOrder(uint32_t safe_order) {
        if (busy_.load(std::memory_order_acquire) ||
            ready_count_.load(std::memory_order_acquire) == 0) {
            return nullptr;
        }

        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (busy_.load(std::memory_order_relaxed) || ready_queue_.empty()) {
            return nullptr;
        }

        Time local = local_time_.load(std::memory_order_acquire);

        // Fast path: check if top event is eligible and within order
        Event* top = ready_queue_.top();
        Time top_start = top->start_time.load(std::memory_order_acquire);
        if (top_start <= local && top->order <= safe_order) {
            ready_queue_.pop();
            ready_count_.fetch_sub(1, std::memory_order_release);
            busy_.store(true, std::memory_order_release);
            return top;
        }

        // Scan for eligible event with order <= safe_order
        std::vector<Event*> temp;
        Event* best = nullptr;

        while (!ready_queue_.empty()) {
            Event* e = ready_queue_.top();
            ready_queue_.pop();
            temp.push_back(e);

            Time e_start = e->start_time.load(std::memory_order_acquire);
            if (e_start <= local && e->order <= safe_order && !best) {
                best = e;
            }
        }

        for (Event* e : temp) {
            if (e != best) {
                ready_queue_.push(e);
            }
        }

        if (best) {
            ready_count_.fetch_sub(1, std::memory_order_release);
            busy_.store(true, std::memory_order_release);
        }

        return best;
    }

    // Execute event and record results (virtual for derived class overrides)
    virtual void executeEvent(Event* event) {
        // Calculate actual start time: max of event's start_time and component's local_time
        Time current_local = local_time_.load(std::memory_order_acquire);
        Time event_start = event->start_time.load(std::memory_order_acquire);
        Time actual_start = std::max(event_start, current_local);
        Time actual_end = actual_start + event->execution_time;

        // Record in event
        event->actual_start_time = actual_start;
        event->actual_end_time = actual_end;

        // Update component state atomically
        local_time_.store(actual_end, std::memory_order_release);

        // Record execution and release busy flag
        {
            std::lock_guard<std::mutex> lock(log_mutex_);
            execution_log_.push_back({event->event_id, actual_start, actual_end, event->kind});
        }
        busy_.store(false, std::memory_order_release);
    }

    // Get execution log
    std::vector<ExecutionRecord> getExecutionLog() const {
        std::lock_guard<std::mutex> lock(log_mutex_);
        return execution_log_;
    }

    // Get counts for debugging (lock-free)
    size_t getReadyQueueSize() const {
        return ready_count_.load(std::memory_order_acquire);
    }

    size_t getPendingQueueSize() const {
        return pending_count_.load(std::memory_order_acquire);
    }

    // Reset component state for next task (keeps ID and type)
    virtual void reset() {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        std::lock_guard<std::mutex> log_lock(log_mutex_);

        local_time_.store(0, std::memory_order_release);
        busy_.store(false, std::memory_order_release);

        // Clear queues
        while (!pending_queue_.empty()) pending_queue_.pop();
        while (!ready_queue_.empty()) ready_queue_.pop();

        ready_count_.store(0, std::memory_order_release);
        pending_count_.store(0, std::memory_order_release);
        next_ready_order_ = 0;

        execution_log_.clear();
    }

    // Get the best eligible event for single-threaded execution
    // Eligibility: start_time <= local_time
    // Among eligible events, pick by (order, start_time) - lower = higher priority
    // If no eligible events, returns event with smallest start_time and sets is_eligible=false
    // Returns nullptr if no ready events
    Event* getBestEligibleEvent(bool& is_eligible) {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (ready_queue_.empty()) {
            is_eligible = false;
            return nullptr;
        }

        Time local = local_time_.load(std::memory_order_acquire);

        // Scan all events to find:
        // 1. Best eligible event (lowest order, then lowest start_time among eligible)
        // 2. Event with smallest start_time (fallback if no eligible)
        std::vector<Event*> all_events;
        Event* best_eligible = nullptr;
        Event* smallest_start_event = nullptr;
        Time smallest_start_time = std::numeric_limits<Time>::max();

        // Pop all events
        while (!ready_queue_.empty()) {
            Event* e = ready_queue_.top();
            ready_queue_.pop();
            all_events.push_back(e);

            Time e_start = e->start_time.load(std::memory_order_acquire);

            // Track smallest start_time for fallback
            if (e_start < smallest_start_time) {
                smallest_start_time = e_start;
                smallest_start_event = e;
            }

            // Check if eligible (start_time <= local_time)
            if (e_start <= local) {
                // Compare with current best eligible by (order, start_time)
                if (!best_eligible) {
                    best_eligible = e;
                } else {
                    // Lower order wins, then lower start_time
                    if (e->order < best_eligible->order ||
                        (e->order == best_eligible->order &&
                         e_start < best_eligible->start_time.load(std::memory_order_acquire))) {
                        best_eligible = e;
                    }
                }
            }
        }

        // Choose: best eligible if exists, otherwise smallest start_time
        Event* chosen;
        if (best_eligible) {
            chosen = best_eligible;
            is_eligible = true;
        } else {
            chosen = smallest_start_event;
            is_eligible = false;
        }

        // Put non-chosen events back
        for (Event* e : all_events) {
            if (e != chosen) {
                ready_queue_.push(e);
            }
        }

        if (chosen) {
            ready_count_.fetch_sub(1, std::memory_order_release);
        }

        return chosen;
    }

    // Get the event with smallest start_time across all ready events
    // Used to find which component should advance time
    // Must scan queue because start_time can be updated atomically after event is queued
    Time getMinReadyStartTime() const {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (ready_queue_.empty()) {
            return std::numeric_limits<Time>::max();
        }

        // Scan all events since start_time can change after queuing
        std::priority_queue<Event*, std::vector<Event*>, EventStartTimeComparator> temp_queue = ready_queue_;
        Time min_start = std::numeric_limits<Time>::max();

        while (!temp_queue.empty()) {
            Event* e = temp_queue.top();
            temp_queue.pop();
            Time e_start = e->start_time.load(std::memory_order_acquire);
            if (e_start < min_start) {
                min_start = e_start;
            }
        }
        return min_start;
    }

    // Get minimum order among eligible events (start_time <= local_time)
    // Returns UINT32_MAX if no eligible events
    uint32_t peekMinEligibleOrder(Time local_time) const {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (ready_queue_.empty()) {
            return std::numeric_limits<uint32_t>::max();
        }

        // Queue is sorted by (order, start_time), so scan for first eligible
        std::priority_queue<Event*, std::vector<Event*>, EventStartTimeComparator> temp = ready_queue_;
        uint32_t min_order = std::numeric_limits<uint32_t>::max();

        while (!temp.empty()) {
            Event* e = temp.top();
            temp.pop();
            Time e_start = e->start_time.load(std::memory_order_acquire);
            if (e_start <= local_time && e->order < min_order) {
                min_order = e->order;
            }
        }
        return min_order;
    }

    // Peek at minimum ready event start_time (for global barrier synchronization)
    // Returns TIME_MAX if no ready events
    Time peekMinReadyTime() const {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (ready_queue_.empty()) {
            return std::numeric_limits<Time>::max();
        }
        return ready_queue_.top()->start_time.load(std::memory_order_acquire);
    }

    // Peek at minimum ready event order (for order-based barrier synchronization)
    // Returns UINT32_MAX if no ready events
    uint32_t peekMinReadyOrder() const {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (ready_queue_.empty()) {
            return std::numeric_limits<uint32_t>::max();
        }
        return ready_queue_.top()->order;
    }

    // Try to get next ready event only if its start_time <= safe_time
    // Returns nullptr if no eligible event or component is busy
    Event* tryGetNextEventWithinTime(Time safe_time) {
        // Fast path: check without lock
        if (busy_.load(std::memory_order_acquire) ||
            ready_count_.load(std::memory_order_acquire) == 0) {
            return nullptr;
        }

        std::lock_guard<std::mutex> lock(queue_mutex_);
        // Double-check after acquiring lock
        if (busy_.load(std::memory_order_relaxed) || ready_queue_.empty()) {
            return nullptr;
        }

        Event* event = ready_queue_.top();
        Time event_time = event->start_time.load(std::memory_order_acquire);

        // Only process if event is within safe time window
        if (event_time > safe_time) {
            return nullptr;
        }

        ready_queue_.pop();
        ready_count_.fetch_sub(1, std::memory_order_release);
        busy_.store(true, std::memory_order_release);
        return event;
    }

    // Try to get next ready event, using order only as tie-breaker
    // If only one event is ready, execute it immediately regardless of order
    // Order (safe_order) is only used when multiple events are competing
    // Returns nullptr if no eligible event or component is busy
    Event* tryGetNextEventWithinOrder(uint32_t safe_order) {
        // Fast path: check without lock
        if (busy_.load(std::memory_order_acquire) ||
            ready_count_.load(std::memory_order_acquire) == 0) {
            return nullptr;
        }

        std::lock_guard<std::mutex> lock(queue_mutex_);
        // Double-check after acquiring lock
        if (busy_.load(std::memory_order_relaxed) || ready_queue_.empty()) {
            return nullptr;
        }

        Event* event = ready_queue_.top();

        // If only one event is ready, execute it immediately regardless of order
        // Order is only a tie-breaker when multiple events are competing
        if (ready_queue_.size() > 1 && event->order > safe_order) {
            return nullptr;
        }

        ready_queue_.pop();
        ready_count_.fetch_sub(1, std::memory_order_release);
        busy_.store(true, std::memory_order_release);
        return event;
    }

protected:
    const ComponentId id_;
    const ComponentType type_;
    std::atomic<Time> local_time_;
    std::atomic<bool> busy_;

    // Separate counters for lock-free checks
    std::atomic<size_t> ready_count_;
    std::atomic<size_t> pending_count_;

    // Monotonic counter for FIFO tie-breaking in ready queue
    uint64_t next_ready_order_ = 0;

    // Queue mutex - only for queue operations
    std::queue<Event*> pending_queue_;
    std::priority_queue<Event*, std::vector<Event*>, EventStartTimeComparator> ready_queue_;
    mutable std::mutex queue_mutex_;

    // Separate mutex for logging to reduce contention
    std::vector<ExecutionRecord> execution_log_;
    mutable std::mutex log_mutex_;
};

} // namespace meshsim
