#include "simulation_engine.hpp"
#include <fstream>
#include <iostream>
#include <algorithm>
#include <thread>
#include <sys/stat.h>
#include <iomanip>
#include <sstream>
#include <ctime>
#include <limits>
#include <cmath>

namespace meshsim {

// Helper function to format bits with smart units (KB, MB, GB)
// Uses floor logic for available capacity display
static std::string formatBitsToBytes(int64_t bits, bool use_floor = false) {
    double bytes = std::abs(bits) / 8.0;
    std::string sign = (bits < 0) ? "-" : "";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);

    double value;
    std::string unit;

    if (bytes >= 1024.0 * 1024 * 1024) {
        value = bytes / (1024.0 * 1024 * 1024);
        unit = "GB";
    } else if (bytes >= 1024.0 * 1024) {
        value = bytes / (1024.0 * 1024);
        unit = "MB";
    } else if (bytes >= 1024.0) {
        value = bytes / 1024.0;
        unit = "KB";
    } else {
        value = bytes;
        unit = "B";
    }

    if (use_floor) {
        value = std::floor(value * 100) / 100;  // floor to 2 decimal places
    }

    oss << sign << value << unit;
    return oss.str();
}

// DependencyTracker::onEventCompleted implementation
// Defined here to avoid circular dependency with SimulationEngine
void DependencyTracker::onEventCompleted(Event* completed_event,
                                          std::unordered_map<ComponentId, Component*>& components,
                                          SimulationEngine* engine) {
    Time end_time = completed_event->actual_end_time;

    // ========== Memory Update ==========
    // Update memory-node capacity ledgers from release/store side effects.
    if (completed_event->released_data_bits > 0 || completed_event->stored_data_bits > 0) {
        ComponentId src_card = completed_event->src_card;
        ComponentId dst_card = completed_event->dst_card;
        bool is_communication = completed_event->kind == EventKind::COMMUNICATION;

        auto loc_it = components.find(completed_event->location);
        if (loc_it != components.end()) {
            Link* link = dynamic_cast<Link*>(loc_it->second);
            if (link && link->hasEndpoints()) {
                is_communication = true;
                if (src_card == INVALID_COMPONENT_ID) {
                    src_card = link->getSrcCard();
                }
                if (dst_card == INVALID_COMPONENT_ID) {
                    dst_card = link->getDstCard();
                }
            }
        }

        SimulationEngine* eng = engine ? engine : engine_;

        if (is_communication) {
            ComponentId release_node = completed_event->release_memory_node;
            ComponentId store_node = completed_event->store_memory_node;

            if (release_node == INVALID_COMPONENT_ID && src_card != INVALID_COMPONENT_ID && eng) {
                release_node = eng->getDefaultMemoryNode(src_card);
            }
            if (store_node == INVALID_COMPONENT_ID && dst_card != INVALID_COMPONENT_ID && eng) {
                store_node = eng->getDefaultMemoryNode(dst_card);
            }

            if (eng && release_node != INVALID_COMPONENT_ID) {
                eng->applyMemoryRelease(release_node, completed_event->released_data_bits,
                                        end_time, completed_event->event_id,
                                        completed_event->kind);
            }
            if (eng && store_node != INVALID_COMPONENT_ID) {
                eng->applyMemoryStore(store_node, completed_event->stored_data_bits,
                                      end_time, completed_event->event_id,
                                      completed_event->kind);
            }
        } else {
            ComponentId release_node = completed_event->release_memory_node;
            ComponentId store_node = completed_event->store_memory_node;

            if (eng) {
                ComponentId default_node = eng->resolveMemoryNodeForComponent(completed_event->location);
                if (release_node == INVALID_COMPONENT_ID) {
                    release_node = default_node;
                }
                if (store_node == INVALID_COMPONENT_ID) {
                    store_node = default_node;
                }
            }

            if (eng && release_node != INVALID_COMPONENT_ID) {
                eng->applyMemoryRelease(release_node, completed_event->released_data_bits,
                                        end_time, completed_event->event_id,
                                        completed_event->kind);
            }
            if (eng && store_node != INVALID_COMPONENT_ID) {
                eng->applyMemoryStore(store_node, completed_event->stored_data_bits,
                                      end_time, completed_event->event_id,
                                      completed_event->kind);
            }
        }
    }

    // For bypass: time when latency phase completes
    // Events with same bypass_id can start after latency (not full transfer)
    Time latency_end_time = completed_event->actual_start_time + completed_event->latency;
    uint64_t completed_bypass_id = completed_event->bypass_id;

    // Latency hiding: a dependency between two events on the same link is an ordering
    // constraint, so the successor's latency may overlap this event's transfer.
    SimulationEngine* hide_eng = engine ? engine : engine_;
    const bool hide_same_link = hide_eng && hide_eng->getConfig().latency_hidden &&
                                completed_event->kind == EventKind::COMMUNICATION &&
                                completed_event->latency > 0;

    // Process all events using pre-resolved pointers (no map lookup needed)
    for (Event* issued_event : completed_event->issue_ptrs) {
        // Determine which time to propagate based on bypass
        Time propagate_time;
        if (completed_bypass_id != 0 &&
            issued_event->bypass_id == completed_bypass_id) {
            // Same bypass group: use latency end time (enables parallel transfer)
            propagate_time = latency_end_time;
        } else if (hide_same_link && issued_event->location == completed_event->location) {
            propagate_time = latency_end_time;
        } else {
            // Normal case: use full completion time
            propagate_time = end_time;
        }

        // Update the start time atomically (lock-free CAS loop)
        issued_event->updateStartTime(propagate_time);

        // Decrement dependency counter atomically
        if (issued_event->satisfyDependency()) {
            // All dependencies satisfied, move to ready queue
            Component* comp = components[issued_event->location];

            comp->moveToReady(issued_event);

            // Notify engine that this event is ready (for event-driven architecture)
            SimulationEngine* eng = engine ? engine : engine_;
            if (eng) {
                eng->onEventReady(issued_event);
            }
        }
    }
}

SimulationEngine::SimulationEngine(const SimulationConfig& config)
    : config_(config) {
}

SimulationEngine::~SimulationEngine() = default;

ComponentId SimulationEngine::createCard() {
    ComponentId id = next_component_id_++;
    auto card = std::make_unique<Card>(id);
    component_map_[id] = card.get();
    components_.push_back(std::move(card));
    return id;
}

ComponentId SimulationEngine::createLink() {
    ComponentId id = next_component_id_++;
    auto link = std::make_unique<Link>(id, config_.latency_hidden);
    component_map_[id] = link.get();
    components_.push_back(std::move(link));
    return id;
}

ComponentId SimulationEngine::createLink(ComponentId src_card, ComponentId dst_card) {
    ComponentId id = next_component_id_++;
    auto link = std::make_unique<Link>(id, src_card, dst_card, config_.latency_hidden);
    component_map_[id] = link.get();
    components_.push_back(std::move(link));
    return id;
}

ComponentId SimulationEngine::createComputeResource(ComponentId attached_card,
                                                    ComponentId memory_node) {
    ComponentId id = next_component_id_++;
    int slot = 0;
    if (attached_card != INVALID_COMPONENT_ID) {
        auto& existing = card_compute_resources_[attached_card];
        slot = static_cast<int>(existing.size());
    }
    auto resource = std::make_unique<ComputeResource>(id, attached_card, memory_node, slot);
    component_map_[id] = resource.get();
    components_.push_back(std::move(resource));

    if (attached_card != INVALID_COMPONENT_ID) {
        card_compute_resources_[attached_card].push_back(id);
    }
    if (memory_node != INVALID_COMPONENT_ID) {
        compute_resource_memory_[id] = memory_node;
    }

    return id;
}

ComponentId SimulationEngine::createMemoryNode(ComponentId attached_card) {
    ComponentId id = next_component_id_++;
    int slot = 0;
    if (attached_card != INVALID_COMPONENT_ID) {
        auto& existing = card_memory_nodes_[attached_card];
        slot = static_cast<int>(existing.size());
    }
    auto memory = std::make_unique<MemoryNode>(id, attached_card, slot);
    memory->setCapacityGB(config_.card_capacity_gb);
    component_map_[id] = memory.get();
    components_.push_back(std::move(memory));

    if (attached_card != INVALID_COMPONENT_ID) {
        card_memory_nodes_[attached_card].push_back(id);
    }

    return id;
}

LocalResourceIds SimulationEngine::createDefaultLocalResourcesForCards(
    const std::vector<ComponentId>& cards) {
    LocalResourceIds ids;

    size_t compute_count = std::max<size_t>(1, config_.compute_resources_per_card);
    size_t memory_count = std::max<size_t>(1, config_.memory_nodes_per_card);

    std::unordered_map<ComponentId, std::vector<ComponentId>> created_compute;
    std::unordered_map<ComponentId, std::vector<ComponentId>> created_memory;

    for (ComponentId card : cards) {
        for (size_t slot = 0; slot < compute_count; ++slot) {
            ComponentId id = createComputeResource(card);
            created_compute[card].push_back(id);
            ids.compute_resources.push_back(id);
        }
    }

    for (ComponentId card : cards) {
        for (size_t slot = 0; slot < memory_count; ++slot) {
            ComponentId id = createMemoryNode(card);
            created_memory[card].push_back(id);
            ids.memory_nodes.push_back(id);
        }
    }

    for (ComponentId card : cards) {
        ComponentId default_memory = created_memory[card].empty()
                                     ? INVALID_COMPONENT_ID
                                     : created_memory[card][0];
        for (ComponentId compute : created_compute[card]) {
            attachComputeResourceToMemory(compute, default_memory);
        }
    }

    return ids;
}

void SimulationEngine::attachComputeResourceToMemory(ComponentId compute_resource,
                                                     ComponentId memory_node) {
    auto comp_it = component_map_.find(compute_resource);
    if (comp_it == component_map_.end()) {
        return;
    }

    ComputeResource* resource = dynamic_cast<ComputeResource*>(comp_it->second);
    if (!resource) {
        return;
    }

    resource->setMemoryNode(memory_node);
    compute_resource_memory_[compute_resource] = memory_node;
}

ComponentId SimulationEngine::getDefaultComputeResource(ComponentId card, size_t slot) const {
    auto it = card_compute_resources_.find(card);
    if (it == card_compute_resources_.end() || slot >= it->second.size()) {
        return INVALID_COMPONENT_ID;
    }
    return it->second[slot];
}

ComponentId SimulationEngine::getDefaultMemoryNode(ComponentId card, size_t slot) const {
    auto it = card_memory_nodes_.find(card);
    if (it == card_memory_nodes_.end() || slot >= it->second.size()) {
        return INVALID_COMPONENT_ID;
    }
    return it->second[slot];
}

ComponentId SimulationEngine::resolveMemoryNodeForComponent(ComponentId component_id) const {
    auto compute_it = compute_resource_memory_.find(component_id);
    if (compute_it != compute_resource_memory_.end()) {
        return compute_it->second;
    }

    auto comp_it = component_map_.find(component_id);
    if (comp_it == component_map_.end()) {
        return INVALID_COMPONENT_ID;
    }

    Component* component = comp_it->second;
    if (component->getType() == ComponentType::MEMORY_NODE) {
        return component_id;
    }
    if (component->getType() == ComponentType::CARD) {
        return getDefaultMemoryNode(component_id);
    }

    return INVALID_COMPONENT_ID;
}

void SimulationEngine::applyMemoryRelease(ComponentId memory_node,
                                          uint64_t bits,
                                          Time time,
                                          EventId event_id,
                                          EventKind kind) {
    if (bits == 0 || memory_node == INVALID_COMPONENT_ID) {
        return;
    }

    auto it = component_map_.find(memory_node);
    if (it == component_map_.end()) {
        return;
    }

    MemoryNode* node = dynamic_cast<MemoryNode*>(it->second);
    if (node) {
        node->release(bits, time, event_id, kind);
    }
}

void SimulationEngine::applyMemoryStore(ComponentId memory_node,
                                        uint64_t bits,
                                        Time time,
                                        EventId event_id,
                                        EventKind kind) {
    if (bits == 0 || memory_node == INVALID_COMPONENT_ID) {
        return;
    }

    auto it = component_map_.find(memory_node);
    if (it == component_map_.end()) {
        return;
    }

    MemoryNode* node = dynamic_cast<MemoryNode*>(it->second);
    if (node) {
        node->allocate(bits, time, event_id, kind);
    }
}

void SimulationEngine::addEvent(Event event) {
    events_.push_back(std::move(event));
}

void SimulationEngine::addEvents(std::vector<Event> events) {
    events_.reserve(events_.size() + events.size());
    for (auto& event : events) {
        events_.push_back(std::move(event));
    }
}

Component* SimulationEngine::getComponent(ComponentId id) {
    auto it = component_map_.find(id);
    return (it != component_map_.end()) ? it->second : nullptr;
}

std::vector<ExecutionRecord> SimulationEngine::getComponentLog(ComponentId id) {
    Component* comp = getComponent(id);
    if (comp) {
        return comp->getExecutionLog();
    }
    return {};
}

void SimulationEngine::resetForNextTask() {
    // Clear events
    events_.clear();
    event_map_.clear();

    // Reset counters
    completed_events_.store(0, std::memory_order_release);
    running_.store(false, std::memory_order_release);

    // Reset all components (keeps topology intact)
    for (auto& comp : components_) {
        comp->reset();
    }

    // Reset dependency tracker
    dependency_tracker_.reset();

    // Reset active queue
    active_queue_.reset();

    // Reset barrier state
    global_safe_time_.store(0, std::memory_order_release);
    global_safe_order_.store(0, std::memory_order_release);
    barrier_count_.store(0, std::memory_order_release);
    barrier_phase_.store(0, std::memory_order_release);
}

SimulationStats SimulationEngine::run() {
    auto start_wall_time = std::chrono::high_resolution_clock::now();

    SimulationStats stats;
    stats.total_events = events_.size();

    if (events_.empty() || components_.empty()) {
        return stats;
    }

    // Initialize dependency tracker and distribute events
    dependency_tracker_.initialize(events_, component_map_, this);

    running_ = true;
    completed_events_ = 0;

    if (config_.verbose) {
        std::cout << "[MeshSim] Starting simulation with " << events_.size()
                  << " events, " << components_.size() << " components\n";
    }

    // Dispatch based on num_threads config
    // num_threads = 1: Use single-threaded (ground truth, guaranteed correct)
    // num_threads > 1: Use multi-threaded with chain analysis
    if (config_.num_threads <= 1) {
        runSingleThreaded();
    } else {
        runMultiThreaded();
    }

    auto end_wall_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
        end_wall_time - start_wall_time);

    stats.completed_events = completed_events_.load();
    stats.max_time_reached = getMaxLocalTime();
    stats.wall_clock_time_ms = static_cast<double>(duration.count());

    if (config_.verbose) {
        std::cout << "[MeshSim] Simulation complete: " << stats.completed_events
                  << "/" << stats.total_events << " events, max_time="
                  << stats.max_time_reached << ", wall_time="
                  << stats.wall_clock_time_ms << "ms\n";
    }

    return stats;
}

// Worker thread function - event-driven processing with batch optimization
void SimulationEngine::workerLoop() {
    const size_t batch_size = 16;  // Process multiple events before yielding
    size_t idle_count = 0;

    while (running_) {
        bool did_work = false;

        // Try to process a batch of events
        for (size_t batch = 0; batch < batch_size && running_; ++batch) {
            // Try non-blocking pop first
            Component* comp = active_queue_.pop();
            if (!comp) {
                break;  // No more work available
            }

            // Skip if component is busy or has no ready events
            if (comp->isBusy() || !comp->hasReadyEvents()) {
                if (comp->hasReadyEvents()) {
                    active_queue_.push(comp);
                }
                continue;
            }

            // Check max time limit
            if (comp->getLocalTime() >= config_.max_simulation_time) {
                continue;
            }

            // Try to get and process an event
            Event* event = comp->tryGetNextEvent();
            if (event) {
                did_work = true;
                idle_count = 0;

                // Execute the event on the component
                comp->executeEvent(event);

                // Notify dependency tracker that event completed
                dependency_tracker_.onEventCompleted(event, component_map_, this);

                // Increment completed counter
                completed_events_.fetch_add(1, std::memory_order_release);

                // Re-add component to queue if it has more ready events
                if (comp->hasReadyEvents()) {
                    active_queue_.push(comp);
                }
            } else {
                if (comp->hasReadyEvents()) {
                    active_queue_.push(comp);
                }
            }
        }

        // Adaptive backoff when no work available
        if (!did_work) {
            idle_count++;
            if (idle_count < 10) {
                // Spin briefly
                std::this_thread::yield();
            } else if (idle_count < 100) {
                // Short sleep
                std::this_thread::sleep_for(std::chrono::microseconds(1));
            } else {
                // Use condition variable wait
                Component* comp = active_queue_.waitPop(std::chrono::microseconds(50));
                if (comp) {
                    active_queue_.push(comp);  // Put it back for next iteration
                    idle_count = 0;
                }
            }
        }
    }
}

// Partitioned worker - each thread processes only its assigned components
void SimulationEngine::workerLoopPartitioned(size_t thread_id) {
    auto& my_components = thread_components_[thread_id];
    size_t idle_count = 0;

    while (running_) {
        bool did_work = false;

        // Process events on all assigned components
        for (Component* comp : my_components) {
            // Skip if component is busy or has no ready events
            if (comp->isBusy() || !comp->hasReadyEvents()) {
                continue;
            }

            // Check max time limit
            if (comp->getLocalTime() >= config_.max_simulation_time) {
                continue;
            }

            // Try to get and process an event
            Event* event = comp->tryGetNextEvent();
            if (event) {
                did_work = true;
                idle_count = 0;

                // Execute the event on the component
                comp->executeEvent(event);

                // Notify dependency tracker that event completed
                dependency_tracker_.onEventCompleted(event, component_map_, this);

                // Increment completed counter
                completed_events_.fetch_add(1, std::memory_order_release);
            }
        }

        // Adaptive backoff when no work available
        if (!did_work) {
            idle_count++;
            if (idle_count < 10) {
                std::this_thread::yield();
            } else if (idle_count < 100) {
                std::this_thread::sleep_for(std::chrono::microseconds(1));
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(10));
            }
        }
    }
}

// Called when an event becomes ready - adds its component to the active queue
void SimulationEngine::onEventReady(Event* event) {
    auto it = component_map_.find(event->location);
    if (it != component_map_.end() && it->second) {
        active_queue_.push(it->second);
    }
}

void SimulationEngine::processComponent(Component* component) {
    // This method is no longer used - processing is done inline in run()
    (void)component;
}

bool SimulationEngine::isSimulationComplete() {
    // Fast path: check completed count
    if (completed_events_.load(std::memory_order_acquire) >= events_.size()) {
        return true;
    }

    // Check if any component has work or is busy (lock-free checks)
    for (auto& comp_ptr : components_) {
        if (comp_ptr->hasAnyEvents() || comp_ptr->isBusy()) {
            return false;
        }
    }

    return true;
}

Time SimulationEngine::getMaxLocalTime() {
    Time max_time = 0;
    for (auto& comp_ptr : components_) {
        max_time = std::max(max_time, comp_ptr->getLocalTime());
    }
    return max_time;
}

// Helper function to create directory recursively
static bool createDirectories(const std::string& path) {
    size_t pos = 0;
    std::string current_path;

    while ((pos = path.find('/', pos + 1)) != std::string::npos) {
        current_path = path.substr(0, pos);
        if (!current_path.empty()) {
            mkdir(current_path.c_str(), 0755);
        }
    }
    // Create the final directory
    return mkdir(path.c_str(), 0755) == 0 || errno == EEXIST;
}

void SimulationEngine::exportResults() {
    // Write per-run files directly to output_dir (no timestamp subdir).
    // Previous run's files are overwritten - keep output_dir per-run if
    // you want history.
    const std::string& output_path = config_.output_dir;

    if (!createDirectories(output_path)) {
        std::cerr << "Failed to create output directory: " << output_path << "\n";
        return;
    }

    exportEventTrace(output_path + "/event_trace.csv");
    exportComponentLogs(output_path + "/component_logs.csv");
    exportCapacityUsage(output_path + "/capacity_usage.csv");

    if (config_.verbose) {
        std::cout << "[MeshSim] Results exported to: " << output_path << "\n";
    }
}

void SimulationEngine::exportEventTrace(const std::string& filepath) {
    std::ofstream file(filepath);
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << filepath << "\n";
        return;
    }

    // CSV header
    file << "event_id,event_kind,location,start_time,execution_time,actual_start_time,actual_end_time\n";

    for (const auto& event : events_) {
        file << event.event_id << ","
             << eventKindToString(event.kind) << ","
             << event.location << ","
             << event.start_time << ","
             << event.execution_time << ","
             << event.actual_start_time << ","
             << event.actual_end_time << "\n";
    }

    file.close();
}

void SimulationEngine::exportComponentLogs(const std::string& filepath) {
    std::ofstream file(filepath);
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << filepath << "\n";
        return;
    }

    // CSV header. owner_card / slot are empty for LINK (no owning card);
    // CARD rows use owner_card = id, slot empty.
    file << "component_id,component_type,owner_card,slot,event_id,event_kind,start_time,end_time\n";

    auto emit_row = [&](ComponentId id, ComponentType type,
                        const std::string& owner, const std::string& slot,
                        EventId event_id, EventKind kind,
                        Time start, Time end) {
        file << id << ","
             << componentTypeToString(type) << ","
             << owner << ","
             << slot << ","
             << event_id << ","
             << eventKindToString(kind) << ","
             << start << ","
             << end << "\n";
    };

    for (auto& comp_ptr : components_) {
        ComponentType type = comp_ptr->getType();
        ComponentId id = comp_ptr->getId();

        std::string owner = "";
        std::string slot = "";

        if (type == ComponentType::CARD) {
            owner = std::to_string(id);
        } else if (type == ComponentType::COMPUTE_RESOURCE) {
            ComputeResource* cr = dynamic_cast<ComputeResource*>(comp_ptr.get());
            if (cr && cr->getAttachedCard() != INVALID_COMPONENT_ID) {
                owner = std::to_string(cr->getAttachedCard());
            }
            if (cr) {
                slot = std::to_string(cr->getSlot());
            }
        } else if (type == ComponentType::MEMORY_NODE) {
            MemoryNode* mn = dynamic_cast<MemoryNode*>(comp_ptr.get());
            if (mn && mn->getAttachedCard() != INVALID_COMPONENT_ID) {
                owner = std::to_string(mn->getAttachedCard());
            }
            if (mn) {
                slot = std::to_string(mn->getSlot());
            }
        }
        // LINK leaves owner and slot empty.

        if (type == ComponentType::MEMORY_NODE) {
            MemoryNode* mn = dynamic_cast<MemoryNode*>(comp_ptr.get());
            if (mn) {
                // Capacity changes are instantaneous: start == end == record.time.
                for (const auto& record : mn->getCapacityLog()) {
                    emit_row(id, type, owner, slot, record.event_id,
                             record.kind,
                             record.time, record.time);
                }
            }
            continue;  // MEMORY_NODE has no execution_log_ entries to emit.
        }

        auto log = comp_ptr->getExecutionLog();
        for (const auto& record : log) {
            emit_row(id, type, owner, slot, record.event_id,
                     record.kind,
                     record.start_time, record.end_time);
        }
    }

    file.close();
}

void SimulationEngine::exportCapacityUsage(const std::string& filepath) {
    std::ofstream file(filepath);
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << filepath << "\n";
        return;
    }

    // Collect capacity records from all MemoryNode components
    struct CapacityEntry {
        Time time;
        ComponentId memory_node_id;
        ComponentId card_id;
        EventId event_id;
        int64_t current_usage;
        int64_t peak_usage;
        uint64_t capacity;
    };
    std::vector<CapacityEntry> all_entries;

    for (auto& comp_ptr : components_) {
        if (comp_ptr->getType() != ComponentType::MEMORY_NODE) {
            continue;
        }
        MemoryNode* memory = dynamic_cast<MemoryNode*>(comp_ptr.get());
        if (!memory) continue;

        ComponentId memory_node_id = memory->getId();
        ComponentId card_id = memory->getAttachedCard();
        uint64_t capacity = memory->getCapacity();
        auto log = memory->getCapacityLog();
        for (const auto& record : log) {
            all_entries.push_back({
                record.time,
                memory_node_id,
                card_id,
                record.event_id,
                record.current_usage,
                record.peak_usage,
                capacity
            });
        }
    }

    // Sort by time, then by card_id
    std::sort(all_entries.begin(), all_entries.end(),
              [](const CapacityEntry& a, const CapacityEntry& b) {
                  if (a.time != b.time) return a.time < b.time;
                  return a.memory_node_id < b.memory_node_id;
              });

    // CSV header
    file << "time,memory_node_id,card_id,event_id,current_usage,peak_usage,available\n";

    // Output entries
    for (const auto& entry : all_entries) {
        int64_t available = static_cast<int64_t>(entry.capacity) - entry.current_usage;
        file << entry.time << ","
             << entry.memory_node_id << ","
             << entry.card_id << ","
             << entry.event_id << ","
             << formatBitsToBytes(entry.current_usage) << ","
             << formatBitsToBytes(entry.peak_usage) << ","
             << formatBitsToBytes(available, true) << "\n";
    }

    file.close();
}

// Compute minimum start_time across all ready events in all components
Time SimulationEngine::computeMinReadyTime() {
    Time min_time = std::numeric_limits<Time>::max();
    for (auto& comp_ptr : components_) {
        Time comp_min = comp_ptr->peekMinReadyTime();
        if (comp_min < min_time) {
            min_time = comp_min;
        }
    }
    return min_time;
}

// Compute minimum order across all ready events in all components
uint32_t SimulationEngine::computeMinReadyOrder() {
    uint32_t min_order = std::numeric_limits<uint32_t>::max();
    for (auto& comp_ptr : components_) {
        uint32_t comp_min = comp_ptr->peekMinReadyOrder();
        if (comp_min < min_order) {
            min_order = comp_min;
        }
    }
    return min_order;
}

// Worker loop with partitioned components
// Order is only used as tie-breaker within each component's ready queue
// No global order barrier - events execute as soon as they are ready
void SimulationEngine::workerLoopWithBarrier(size_t thread_id) {
    auto& my_components = thread_components_[thread_id];
    size_t idle_count = 0;

    while (running_) {
        bool did_work = false;

        // Process events on all assigned components
        for (Component* comp : my_components) {
            // Skip if component is busy or has no ready events
            if (comp->isBusy() || !comp->hasReadyEvents()) {
                continue;
            }

            // Check max time limit
            if (comp->getLocalTime() >= config_.max_simulation_time) {
                continue;
            }

            // Try to get and process an event
            // Order is used as tie-breaker within the component's ready queue
            Event* event = comp->tryGetNextEvent();
            if (event) {
                did_work = true;
                idle_count = 0;

                // Execute the event on the component
                comp->executeEvent(event);

                // Notify dependency tracker that event completed
                dependency_tracker_.onEventCompleted(event, component_map_, this);

                // Increment completed counter
                completed_events_.fetch_add(1, std::memory_order_release);
            }
        }

        // Adaptive backoff when no work available
        if (!did_work) {
            idle_count++;
            if (idle_count < 10) {
                std::this_thread::yield();
            } else if (idle_count < 100) {
                std::this_thread::sleep_for(std::chrono::microseconds(1));
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(10));
            }
        }
    }
}

// Main simulation loop with partitioned worker threads
// Order is only used as tie-breaker within each component's ready queue
void SimulationEngine::runWithGlobalBarrier() {
    const size_t num_threads = thread_components_.size();
    const size_t total_events = events_.size();

    // Start worker threads
    workers_.clear();
    workers_.reserve(num_threads);
    for (size_t i = 0; i < num_threads; ++i) {
        workers_.emplace_back(&SimulationEngine::workerLoopWithBarrier, this, i);
    }

    // Wait for completion
    while (running_) {
        size_t completed = completed_events_.load(std::memory_order_acquire);
        if (completed >= total_events) {
            running_ = false;
            break;
        }

        // Check if max time exceeded
        if (getMaxLocalTime() >= config_.max_simulation_time) {
            if (config_.verbose) {
                std::cout << "[MeshSim] Max simulation time reached\n";
            }
            running_ = false;
            break;
        }

        // Brief sleep to avoid busy-waiting
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }

    // Join workers
    for (auto& worker : workers_) {
        if (worker.joinable()) {
            worker.join();
        }
    }
    workers_.clear();
}

// Single-threaded simulation loop with correct event ordering
// Guarantees:
// 1. Events only execute when eligible (start_time <= local_time)
// 2. Among eligible events, priority is (order, start_time) - lower = higher priority
// 3. If no eligible events, execute the one with smallest start_time to advance time
void SimulationEngine::runSingleThreaded() {
    const size_t total_events = events_.size();

    if (config_.verbose) {
        std::cout << "[MeshSim] Running single-threaded simulation\n";
    }

    while (completed_events_.load(std::memory_order_acquire) < total_events) {
        bool any_progress = false;

        // Try to find and execute an eligible event on any component
        for (auto& comp_ptr : components_) {
            Component* comp = comp_ptr.get();

            if (!comp->hasReadyEvents()) {
                continue;
            }

            // Check max time limit
            if (comp->getLocalTime() >= config_.max_simulation_time) {
                continue;
            }

            // Get the best eligible event
            bool is_eligible;
            Event* event = comp->getBestEligibleEvent(is_eligible);

            if (event && is_eligible) {
                // Execute eligible event
                comp->executeEvent(event);

                // Notify dependency tracker that event completed
                dependency_tracker_.onEventCompleted(event, component_map_, this);

                // Increment completed counter
                completed_events_.fetch_add(1, std::memory_order_release);
                any_progress = true;
            } else if (event) {
                // Event was returned but not eligible - put it back
                // This shouldn't happen normally since getBestEligibleEvent
                // only returns non-eligible when no eligible exists
                comp->moveToReady(event);
            }
        }

        // If no eligible events found, we need to advance time
        // Find the component with smallest start_time and execute that event
        if (!any_progress) {
            Component* best_comp = nullptr;
            Time min_start_time = std::numeric_limits<Time>::max();

            // Find component with minimum start_time among all ready events
            for (auto& comp_ptr : components_) {
                Component* comp = comp_ptr.get();
                if (!comp->hasReadyEvents()) continue;

                Time comp_min = comp->getMinReadyStartTime();
                if (comp_min < min_start_time) {
                    min_start_time = comp_min;
                    best_comp = comp;
                }
            }

            if (best_comp) {
                // Get and execute the event with smallest start_time
                bool is_eligible;
                Event* event = best_comp->getBestEligibleEvent(is_eligible);

                if (event) {
                    // Execute to advance time (actual_start will be max(start_time, local_time))
                    best_comp->executeEvent(event);
                    dependency_tracker_.onEventCompleted(event, component_map_, this);
                    completed_events_.fetch_add(1, std::memory_order_release);
                }
            } else {
                // No more events to process
                break;
            }
        }

        // Check if max time exceeded
        if (getMaxLocalTime() >= config_.max_simulation_time) {
            if (config_.verbose) {
                std::cout << "[MeshSim] Max simulation time reached\n";
            }
            break;
        }
    }
}

// Multi-threaded simulation - barrier-synchronized passes
// Mirrors single-threaded logic: each pass, every component processes one eligible event.
// Spin barrier ensures all threads synchronize between passes.
// Guarantees deterministic results matching single-threaded mode.
void SimulationEngine::runMultiThreaded() {
    const size_t total_events = events_.size();
    const size_t num_threads = config_.num_threads;

    if (config_.verbose) {
        std::cout << "[MeshSim] Running multi-threaded simulation with " << num_threads << " threads (barrier-sync)\n";
    }

    // Partition components among threads (round-robin)
    thread_components_.resize(num_threads);
    for (auto& tc : thread_components_) tc.clear();
    for (size_t i = 0; i < components_.size(); ++i) {
        thread_components_[i % num_threads].push_back(components_[i].get());
    }

    running_.store(true, std::memory_order_release);

    // Spin barrier using atomics — simpler and deadlock-free
    std::atomic<size_t> pass_counter{0};      // Main increments to start a pass
    std::atomic<size_t> workers_done{0};      // Workers increment when done with a pass
    phase1_progress_.store(0, std::memory_order_release);

    // Start persistent worker threads
    workers_.clear();
    workers_.reserve(num_threads);
    for (size_t i = 0; i < num_threads; ++i) {
        workers_.emplace_back([this, i, &pass_counter, &workers_done] {
            auto& my_components = thread_components_[i];
            size_t my_pass = 0;

            while (running_.load(std::memory_order_acquire)) {
                // Spin-wait for main to start the next pass
                while (pass_counter.load(std::memory_order_acquire) <= my_pass) {
                    if (!running_.load(std::memory_order_acquire)) return;
                    std::this_thread::yield();
                }
                my_pass++;

                // Process one eligible event per component
                for (Component* comp : my_components) {
                    if (!comp->hasReadyEvents()) continue;
                    if (comp->getLocalTime() >= config_.max_simulation_time) continue;

                    bool is_eligible;
                    Event* event = comp->getBestEligibleEvent(is_eligible);
                    if (event && is_eligible) {
                        comp->executeEvent(event);
                        dependency_tracker_.onEventCompleted(event, component_map_, this);
                        completed_events_.fetch_add(1, std::memory_order_release);
                        phase1_progress_.fetch_add(1, std::memory_order_release);
                    } else if (event) {
                        comp->moveToReady(event);
                    }
                }

                // Signal done
                workers_done.fetch_add(1, std::memory_order_release);
            }
        });
    }

    // Main thread orchestrates passes
    size_t pass = 0;
    while (true) {
        size_t completed = completed_events_.load(std::memory_order_acquire);
        if (completed >= total_events) break;
        if (getMaxLocalTime() >= config_.max_simulation_time) {
            if (config_.verbose) {
                std::cout << "[MeshSim] Max simulation time reached\n";
            }
            break;
        }

        // Reset progress counter
        phase1_progress_.store(0, std::memory_order_release);
        workers_done.store(0, std::memory_order_release);

        // Signal workers to start
        pass++;
        pass_counter.store(pass, std::memory_order_release);

        // Wait for all workers to finish
        while (workers_done.load(std::memory_order_acquire) < num_threads) {
            std::this_thread::yield();
        }

        // Check if any progress was made
        if (phase1_progress_.load(std::memory_order_acquire) == 0) {
            // No eligible events — advance time on component with smallest start_time
            Component* best_comp = nullptr;
            Time min_start_time = std::numeric_limits<Time>::max();

            for (auto& comp_ptr : components_) {
                Component* comp = comp_ptr.get();
                if (!comp->hasReadyEvents()) continue;
                Time comp_min = comp->getMinReadyStartTime();
                if (comp_min < min_start_time) {
                    min_start_time = comp_min;
                    best_comp = comp;
                }
            }

            if (best_comp) {
                bool is_eligible;
                Event* event = best_comp->getBestEligibleEvent(is_eligible);
                if (event) {
                    best_comp->executeEvent(event);
                    dependency_tracker_.onEventCompleted(event, component_map_, this);
                    completed_events_.fetch_add(1, std::memory_order_release);
                }
            } else {
                break; // No more events to process
            }
        }
    }

    // Stop workers
    running_.store(false, std::memory_order_release);
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
    workers_.clear();

    if (config_.verbose) {
        std::cout << "[MeshSim] Multi-threaded simulation complete.\n";
    }
}

// Worker thread - uses ActiveComponentQueue for event-driven processing
// Only processes eligible events (start_time <= local_time)
// Time advancement is handled by main thread to ensure global correctness
// Uses hybrid backoff: spin -> yield -> short wait -> block
void SimulationEngine::poolWorkerLoop(size_t thread_id) {
    (void)thread_id;  // Not used in queue-based approach
    size_t idle_count = 0;

    while (running_.load(std::memory_order_acquire)) {
        // Pop component from shared queue (non-blocking)
        Component* comp = active_queue_.pop();

        if (!comp) {
            // Hybrid backoff strategy
            idle_count++;
            if (idle_count < 4) {
                // Phase 1: Spin (immediate response)
                continue;
            } else if (idle_count < 12) {
                // Phase 2: Yield (give up CPU slice)
                std::this_thread::yield();
                continue;
            } else if (idle_count < 20) {
                // Phase 3: Short wait (100us)
                comp = active_queue_.waitPop(std::chrono::microseconds(100));
            } else {
                // Phase 4: Block indefinitely until work or stop
                comp = active_queue_.waitPop(std::chrono::milliseconds(10));
            }
            if (!comp) continue;
        }

        idle_count = 0;  // Reset on successful pop

        // Skip if component is busy or has no ready events
        if (comp->isBusy() || !comp->hasReadyEvents()) {
            continue;
        }

        // Check max time limit
        if (comp->getLocalTime() >= config_.max_simulation_time) {
            continue;
        }

        // Only get eligible events (start_time <= local_time)
        Event* event = comp->tryGetEligibleEvent();
        if (event) {
            comp->executeEvent(event);
            dependency_tracker_.onEventCompleted(event, component_map_, this);
            completed_events_.fetch_add(1, std::memory_order_release);

            // Re-add component if it still has eligible events
            if (comp->hasReadyEvents()) {
                active_queue_.push(comp);
            }
        }
        // If no eligible event, don't re-add - main thread will handle time advancement
    }
}

} // namespace meshsim
