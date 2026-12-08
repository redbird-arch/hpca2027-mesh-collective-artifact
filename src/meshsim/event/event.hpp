#pragma once

#include "../core/types.hpp"
#include <vector>
#include <atomic>

namespace meshsim {

struct Event {
    EventId event_id;
    std::atomic<Time> start_time{0};  // Earliest possible start time (atomic for lock-free updates)
    Time execution_time;       // Duration of the event
    ComponentId location;      // Target component
    EventKind kind = EventKind::COMPUTE;

    std::vector<EventId> dependent_set;  // Events that must complete before this runs
    std::vector<EventId> issue_set;      // Events to release upon completion
    std::vector<Event*> issue_ptrs;      // Pre-resolved pointers for lock-free dependency resolution

    // Priority for tie-breaking (lower order = higher priority)
    uint32_t order = 0;

    // Timing components for latency hiding (used by CommunicationEvent)
    Time latency = 0;           // Latency component (ns)
    Time transfer_time = 0;     // Transfer time component (ns)

    // Bypass support: events with same bypass_id share latency phase
    // 0 = no bypass (default), non-zero = bypass group ID
    uint64_t bypass_id = 0;

    // Memory tracking for memory-node capacity management
    // For compute events: both default to the memory node attached to location
    // For communication events: released defaults to the source card's memory node,
    // stored defaults to the destination card's memory node.
    uint64_t released_data_bits = 0;  // Memory to free
    uint64_t stored_data_bits = 0;    // Memory to allocate
    ComponentId src_card = INVALID_COMPONENT_ID;  // Source card (for communication)
    ComponentId dst_card = INVALID_COMPONENT_ID;  // Destination card (for communication)
    ComponentId release_memory_node = INVALID_COMPONENT_ID;
    ComponentId store_memory_node = INVALID_COMPONENT_ID;

    // Debug/tracking fields for multi-hop communications
    // These help trace which high-level operation (P2P, multicast, alltoall) each event belongs to
    size_t comm_src_node = SIZE_MAX;   // Source node index (physical mesh index)
    size_t comm_dst_node = SIZE_MAX;   // Destination node index (physical mesh index)
    std::string comm_tag = "";         // Task tag: "P2P", "Multicast", "AllToAll_XY_Row", etc.

    // Runtime state
    std::atomic<int> remaining_deps{0};  // Counter for unsatisfied dependencies
    uint64_t ready_order = 0;            // Order in which event became ready (FIFO tie-breaker)

    // Recorded during simulation
    Time actual_start_time = 0;
    Time actual_end_time = 0;

    // Default constructor
    Event() : event_id(INVALID_EVENT_ID), start_time(0), execution_time(0),
              location(INVALID_COMPONENT_ID) {}

    // Virtual destructor for polymorphism (enables dynamic_cast)
    virtual ~Event() = default;

    // Full constructor
    Event(EventId id, Time start, Time exec_time, ComponentId loc,
          std::vector<EventId> deps = {}, std::vector<EventId> issues = {})
        : event_id(id), execution_time(exec_time),
          location(loc), dependent_set(std::move(deps)), issue_set(std::move(issues)) {
        start_time.store(start, std::memory_order_relaxed);
        remaining_deps.store(static_cast<int>(dependent_set.size()));
    }

    // Copy constructor (needed due to atomic)
    Event(const Event& other)
        : event_id(other.event_id),
          execution_time(other.execution_time), location(other.location), kind(other.kind),
          dependent_set(other.dependent_set), issue_set(other.issue_set),
          issue_ptrs(other.issue_ptrs),
          order(other.order), latency(other.latency), transfer_time(other.transfer_time),
          bypass_id(other.bypass_id),
          released_data_bits(other.released_data_bits), stored_data_bits(other.stored_data_bits),
          src_card(other.src_card), dst_card(other.dst_card),
          release_memory_node(other.release_memory_node), store_memory_node(other.store_memory_node),
          comm_src_node(other.comm_src_node), comm_dst_node(other.comm_dst_node),
          comm_tag(other.comm_tag),
          actual_start_time(other.actual_start_time), actual_end_time(other.actual_end_time) {
        start_time.store(other.start_time.load(std::memory_order_relaxed), std::memory_order_relaxed);
        remaining_deps.store(other.remaining_deps.load(std::memory_order_relaxed), std::memory_order_relaxed);
    }

    // Move constructor
    Event(Event&& other) noexcept
        : event_id(other.event_id),
          execution_time(other.execution_time), location(other.location), kind(other.kind),
          dependent_set(std::move(other.dependent_set)), issue_set(std::move(other.issue_set)),
          issue_ptrs(std::move(other.issue_ptrs)),
          order(other.order), latency(other.latency), transfer_time(other.transfer_time),
          bypass_id(other.bypass_id),
          released_data_bits(other.released_data_bits), stored_data_bits(other.stored_data_bits),
          src_card(other.src_card), dst_card(other.dst_card),
          release_memory_node(other.release_memory_node), store_memory_node(other.store_memory_node),
          comm_src_node(other.comm_src_node), comm_dst_node(other.comm_dst_node),
          comm_tag(std::move(other.comm_tag)),
          actual_start_time(other.actual_start_time), actual_end_time(other.actual_end_time) {
        start_time.store(other.start_time.load(std::memory_order_relaxed), std::memory_order_relaxed);
        remaining_deps.store(other.remaining_deps.load(std::memory_order_relaxed), std::memory_order_relaxed);
    }

    // Copy assignment
    Event& operator=(const Event& other) {
        if (this != &other) {
            event_id = other.event_id;
            start_time.store(other.start_time.load(std::memory_order_relaxed), std::memory_order_relaxed);
            execution_time = other.execution_time;
            location = other.location;
            kind = other.kind;
            dependent_set = other.dependent_set;
            issue_set = other.issue_set;
            issue_ptrs = other.issue_ptrs;
            order = other.order;
            latency = other.latency;
            transfer_time = other.transfer_time;
            bypass_id = other.bypass_id;
            released_data_bits = other.released_data_bits;
            stored_data_bits = other.stored_data_bits;
            src_card = other.src_card;
            dst_card = other.dst_card;
            release_memory_node = other.release_memory_node;
            store_memory_node = other.store_memory_node;
            comm_src_node = other.comm_src_node;
            comm_dst_node = other.comm_dst_node;
            comm_tag = other.comm_tag;
            remaining_deps.store(other.remaining_deps.load(std::memory_order_relaxed), std::memory_order_relaxed);
            actual_start_time = other.actual_start_time;
            actual_end_time = other.actual_end_time;
        }
        return *this;
    }

    // Move assignment
    Event& operator=(Event&& other) noexcept {
        if (this != &other) {
            event_id = other.event_id;
            start_time.store(other.start_time.load(std::memory_order_relaxed), std::memory_order_relaxed);
            execution_time = other.execution_time;
            location = other.location;
            kind = other.kind;
            dependent_set = std::move(other.dependent_set);
            issue_set = std::move(other.issue_set);
            issue_ptrs = std::move(other.issue_ptrs);
            order = other.order;
            latency = other.latency;
            transfer_time = other.transfer_time;
            bypass_id = other.bypass_id;
            released_data_bits = other.released_data_bits;
            stored_data_bits = other.stored_data_bits;
            src_card = other.src_card;
            dst_card = other.dst_card;
            release_memory_node = other.release_memory_node;
            store_memory_node = other.store_memory_node;
            comm_src_node = other.comm_src_node;
            comm_dst_node = other.comm_dst_node;
            comm_tag = std::move(other.comm_tag);
            remaining_deps.store(other.remaining_deps.load(std::memory_order_relaxed), std::memory_order_relaxed);
            actual_start_time = other.actual_start_time;
            actual_end_time = other.actual_end_time;
        }
        return *this;
    }

    // ==================== Builder Methods ====================

    // Set event ID
    Event& setId(EventId id) {
        event_id = id;
        return *this;
    }

    // Set location (target component)
    Event& setLocation(ComponentId loc) {
        location = loc;
        return *this;
    }

    Event& setKind(EventKind event_kind) {
        kind = event_kind;
        return *this;
    }

    // Set start time
    Event& setStartTime(Time time) {
        start_time.store(time, std::memory_order_relaxed);
        return *this;
    }

    // Get start time (for reading)
    Time getStartTime() const {
        return start_time.load(std::memory_order_acquire);
    }

    // Set execution time
    Event& setExecutionTime(Time time) {
        execution_time = time;
        return *this;
    }

    // Set order (priority for tie-breaking, lower = higher priority)
    Event& setOrder(uint32_t ord) {
        order = ord;
        return *this;
    }

    // Set bypass ID (0 = disabled, non-zero = bypass group)
    Event& setBypassId(uint64_t id) {
        bypass_id = id;
        return *this;
    }

    Event& setReleaseMemoryNode(ComponentId id) {
        release_memory_node = id;
        return *this;
    }

    Event& setStoreMemoryNode(ComponentId id) {
        store_memory_node = id;
        return *this;
    }

    // Check if this event has bypass enabled
    bool hasBypass() const {
        return bypass_id != 0;
    }

    // Get bypass ID
    uint64_t getBypassId() const {
        return bypass_id;
    }

    // Set communication debug info (source node, destination node, task tag)
    // Used to trace which high-level operation each link-level event belongs to
    Event& setCommInfo(size_t src_node, size_t dst_node, const std::string& tag = "") {
        comm_src_node = src_node;
        comm_dst_node = dst_node;
        comm_tag = tag;
        return *this;
    }

    // Set only the task tag (for events where src/dst are implicit)
    Event& setCommTag(const std::string& tag) {
        comm_tag = tag;
        return *this;
    }

    // Get communication source node
    size_t getCommSrcNode() const { return comm_src_node; }

    // Get communication destination node
    size_t getCommDstNode() const { return comm_dst_node; }

    // Get communication task tag
    const std::string& getCommTag() const { return comm_tag; }

    // Check if communication info is set
    bool hasCommInfo() const { return comm_src_node != SIZE_MAX || comm_dst_node != SIZE_MAX; }

    // Add a dependency (event that must complete before this one)
    Event& addDependency(EventId dep_id) {
        dependent_set.push_back(dep_id);
        remaining_deps.fetch_add(1);
        return *this;
    }

    // Add multiple dependencies
    Event& addDependencies(const std::vector<EventId>& deps) {
        for (EventId dep_id : deps) {
            addDependency(dep_id);
        }
        return *this;
    }

    // Add an event to issue upon completion
    Event& addIssue(EventId issue_id) {
        issue_set.push_back(issue_id);
        return *this;
    }

    // Add multiple events to issue upon completion
    Event& addIssues(const std::vector<EventId>& issues) {
        for (EventId issue_id : issues) {
            issue_set.push_back(issue_id);
        }
        return *this;
    }

    // Clear all dependencies
    Event& clearDependencies() {
        dependent_set.clear();
        remaining_deps.store(0);
        return *this;
    }

    // Clear all issues
    Event& clearIssues() {
        issue_set.clear();
        return *this;
    }

    // ==================== Query Methods ====================

    // Check if all dependencies are satisfied
    bool isReady() const {
        return remaining_deps.load() <= 0;
    }

    // Get number of dependencies
    size_t getDependencyCount() const {
        return dependent_set.size();
    }

    // Get number of issues
    size_t getIssueCount() const {
        return issue_set.size();
    }

    // Check if event has a specific dependency
    bool hasDependency(EventId dep_id) const {
        for (EventId id : dependent_set) {
            if (id == dep_id) return true;
        }
        return false;
    }

    // Get actual duration (after simulation)
    Time getActualDuration() const {
        return actual_end_time - actual_start_time;
    }

    // ==================== Internal Methods ====================

    // Decrement dependency counter, returns true if now ready
    bool satisfyDependency() {
        return remaining_deps.fetch_sub(1) == 1;
    }

    // Update start time atomically (used when dependency completes and propagates its end time)
    // Uses compare-and-swap loop for lock-free max update
    void updateStartTime(Time new_time) {
        Time current = start_time.load(std::memory_order_relaxed);
        while (new_time > current) {
            if (start_time.compare_exchange_weak(current, new_time,
                    std::memory_order_release, std::memory_order_relaxed)) {
                break;
            }
            // current is updated by compare_exchange_weak on failure
        }
    }

    // Reset runtime state (for re-running simulation)
    void resetRuntimeState() {
        remaining_deps.store(static_cast<int>(dependent_set.size()));
        start_time.store(0, std::memory_order_relaxed);
        actual_start_time = 0;
        actual_end_time = 0;
    }
};

} // namespace meshsim
