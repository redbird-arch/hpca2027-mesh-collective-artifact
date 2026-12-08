#pragma once

#include "../core/types.hpp"
#include "../event/event.hpp"
#include "../component/component.hpp"
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <queue>
#include <mutex>
#include <functional>
#include <stdexcept>

namespace meshsim {

// Forward declaration
class SimulationEngine;

// Chain analysis for multi-threaded execution
// Pre-computes dependency chains to detect potential deadlocks
class ChainAnalyzer {
public:
    // Build dependency chain analysis for all events
    void analyze(std::vector<Event>& events) {
        // Build event map for quick lookup
        std::unordered_map<EventId, Event*> event_map;
        for (auto& event : events) {
            event_map[event.event_id] = &event;
        }

        // For each event, compute its full dependency chain (transitive closure)
        // and identify which ancestors are on the same component
        for (auto& event : events) {
            std::unordered_set<EventId> visited;
            std::vector<EventId> same_comp_ancestors;

            // BFS to find all ancestors
            std::queue<EventId> queue;
            for (EventId dep_id : event.dependent_set) {
                queue.push(dep_id);
            }

            while (!queue.empty()) {
                EventId current_id = queue.front();
                queue.pop();

                if (visited.count(current_id)) continue;
                visited.insert(current_id);

                auto it = event_map.find(current_id);
                if (it == event_map.end()) continue;

                Event* ancestor = it->second;

                // Check if ancestor is on the same component
                if (ancestor->location == event.location) {
                    same_comp_ancestors.push_back(current_id);
                }

                // Add ancestor's dependencies to queue
                for (EventId dep_id : ancestor->dependent_set) {
                    if (!visited.count(dep_id)) {
                        queue.push(dep_id);
                    }
                }
            }

            // Store results
            dependency_chain_[event.event_id] = std::move(visited);
            same_component_ancestors_[event.event_id] = std::move(same_comp_ancestors);
        }

        analyzed_ = true;
    }

    // Check if waiting for a pending event would cause deadlock
    // Deadlock occurs if any ancestor in the chain is on the same component and is ready
    bool wouldDeadlock(Event* pending_event,
                       const std::unordered_map<EventId, Event*>& event_map) const {
        if (!analyzed_) return false;

        auto it = same_component_ancestors_.find(pending_event->event_id);
        if (it == same_component_ancestors_.end()) return false;

        for (EventId ancestor_id : it->second) {
            auto evt_it = event_map.find(ancestor_id);
            if (evt_it != event_map.end()) {
                Event* ancestor = evt_it->second;
                // If ancestor is ready (remaining_deps <= 0), waiting would deadlock
                if (ancestor->isReady()) {
                    return true;
                }
            }
        }
        return false;
    }

    // Get the ready ancestor that's blocking (for breaking deadlock)
    Event* getBlockingAncestor(Event* pending_event,
                               const std::unordered_map<EventId, Event*>& event_map) const {
        if (!analyzed_) return nullptr;

        auto it = same_component_ancestors_.find(pending_event->event_id);
        if (it == same_component_ancestors_.end()) return nullptr;

        for (EventId ancestor_id : it->second) {
            auto evt_it = event_map.find(ancestor_id);
            if (evt_it != event_map.end()) {
                Event* ancestor = evt_it->second;
                if (ancestor->isReady()) {
                    return ancestor;
                }
            }
        }
        return nullptr;
    }

    // Get full dependency chain for an event
    const std::unordered_set<EventId>& getDependencyChain(EventId id) const {
        static std::unordered_set<EventId> empty;
        auto it = dependency_chain_.find(id);
        return (it != dependency_chain_.end()) ? it->second : empty;
    }

    // Get same-component ancestors for an event
    const std::vector<EventId>& getSameComponentAncestors(EventId id) const {
        static std::vector<EventId> empty;
        auto it = same_component_ancestors_.find(id);
        return (it != same_component_ancestors_.end()) ? it->second : empty;
    }

    bool isAnalyzed() const { return analyzed_; }

private:
    // Full transitive dependency chain for each event
    std::unordered_map<EventId, std::unordered_set<EventId>> dependency_chain_;

    // Ancestors that are on the same component (potential deadlock sources)
    std::unordered_map<EventId, std::vector<EventId>> same_component_ancestors_;

    bool analyzed_ = false;
};

class DependencyTracker {
public:
    using ReadyCallback = std::function<void(Event*)>;

    DependencyTracker() = default;

    // Register all events and build dependency graph
    // This is called once before simulation starts, so locking is fine here
    void initialize(std::vector<Event>& events,
                    std::unordered_map<ComponentId, Component*>& components,
                    SimulationEngine* engine = nullptr) {
        engine_ = engine;

        // Build event lookup map (only used during initialization)
        std::unordered_map<EventId, Event*> event_map;
        for (auto& event : events) {
            event_map[event.event_id] = &event;
        }

        // Pre-resolve issue_set to issue_ptrs for lock-free dependency resolution
        for (auto& event : events) {
            event.issue_ptrs.clear();
            event.issue_ptrs.reserve(event.issue_set.size());
            for (EventId issued_id : event.issue_set) {
                auto it = event_map.find(issued_id);
                if (it != event_map.end()) {
                    event.issue_ptrs.push_back(it->second);
                }
            }
        }

        // Store component map pointer for lock-free access
        components_ = &components;

        // Initialize dependency counters and distribute events to components
        for (auto& event : events) {
            event.remaining_deps.store(static_cast<int>(event.dependent_set.size()));

            auto comp_it = components.find(event.location);
            if (comp_it == components.end() || comp_it->second == nullptr) {
                throw std::runtime_error("Event " + std::to_string(event.event_id) +
                                         " targets unknown component " +
                                         std::to_string(event.location));
            }
            Component* comp = comp_it->second;
            if (event.isReady()) {
                // No dependencies, directly ready
                comp->moveToReady(&event);
            } else {
                // Has dependencies, add to pending
                comp->addPendingEvent(&event);
            }
        }
    }

    // Called when an event completes - propagates to dependent events
    // LOCK-FREE: Uses pre-resolved pointers and atomic operations
    void onEventCompleted(Event* completed_event,
                          std::unordered_map<ComponentId, Component*>& components,
                          SimulationEngine* engine = nullptr);

    // Get event by ID - only used for debugging, not in hot path
    Event* getEvent(EventId id, const std::vector<Event>& events) {
        for (const auto& event : events) {
            if (event.event_id == id) {
                return const_cast<Event*>(&event);
            }
        }
        return nullptr;
    }

    // Reset tracker state for next task
    void reset() {
        components_ = nullptr;
        engine_ = nullptr;
    }

private:
    std::unordered_map<ComponentId, Component*>* components_ = nullptr;
    SimulationEngine* engine_ = nullptr;
};

} // namespace meshsim
