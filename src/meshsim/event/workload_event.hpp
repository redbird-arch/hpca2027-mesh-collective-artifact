#pragma once

#include "event.hpp"
#include "../core/config_parser.hpp"
#include <cmath>
#include <stdexcept>

namespace meshsim {

// Generic compute event - runs on a COMPUTE_RESOURCE.
// The workload has already been lowered to duration (cycles/ns), so MeshSim does
// not know whether it came from tensor, vector, or another frontend operation.
class GenericComputeEvent : public Event {
public:
    uint64_t cycles = 0;

    GenericComputeEvent() : Event() {
        kind = EventKind::COMPUTE;
    }

    GenericComputeEvent& setCycles(uint64_t duration_cycles) {
        cycles = duration_cycles;
        execution_time = duration_cycles;
        return *this;
    }

    GenericComputeEvent& setId(EventId id) {
        event_id = id;
        return *this;
    }

    GenericComputeEvent& setLocation(ComponentId loc) {
        location = loc;
        return *this;
    }

    GenericComputeEvent& setStartTime(Time time) {
        start_time = time;
        return *this;
    }

    GenericComputeEvent& addDependency(EventId dep_id) {
        dependent_set.push_back(dep_id);
        remaining_deps.fetch_add(1);
        return *this;
    }

    GenericComputeEvent& setOrder(uint32_t ord) {
        order = ord;
        return *this;
    }

    GenericComputeEvent& setMemoryDelta(uint64_t released, uint64_t stored) {
        released_data_bits = released;
        stored_data_bits = stored;
        return *this;
    }

    GenericComputeEvent& setReleaseMemoryNode(ComponentId id) {
        release_memory_node = id;
        return *this;
    }

    GenericComputeEvent& setStoreMemoryNode(ComponentId id) {
        store_memory_node = id;
        return *this;
    }
};

// Communication Event - runs on Links
// Execution time = latency + workload (bits) / bandwidth (Gbps)
// Since 1 Gbps = 10^9 bits/s = 1 bit/ns
// Time (ns) = latency_ns + workload_bits / bandwidth_Gbps
//
// Latency hiding: When latency_hidden is enabled, the latency of the next event
// can overlap with the transfer time of the current event on the same link.
// The latency and transfer_time fields are inherited from Event base class.
//
// Memory tracking:
//   released_data_bits - memory freed on source card
//   stored_data_bits - memory allocated on destination card
//   src_card - source card ID (where data is released)
//   dst_card - destination card ID (where data is stored)
class CommunicationEvent : public Event {
public:
    uint64_t workload = 0;      // Number of bits to transfer
    // Memory tracking fields (released_data_bits, stored_data_bits, src_card, dst_card) inherited from Event

    CommunicationEvent() : Event() {
        kind = EventKind::COMMUNICATION;
    }

    // Calculate execution time based on workload and config
    // Bandwidth is in Gbps (10^9 bits/s = 1 bit/ns)
    // time_ns = latency_ns + ceil(workload_bits / bandwidth_Gbps)
    // Using ceiling division: ceil(a/b) = (a + b - 1) / b
    Time calculateExecutionTime(const SimulationConfig& config) const {
        if (config.link_bandwidth <= 0) {
            throw std::invalid_argument("Link bandwidth must be positive");
        }

        // Bandwidth may be fractional in Gbps, so preserve the configured
        // double instead of truncating it to an integer number of bits/ns.
        const uint64_t latency_ns =
            static_cast<uint64_t>(config.link_latency);
        const uint64_t transfer_time_ns = static_cast<uint64_t>(
            std::ceil(static_cast<double>(workload) /
                      config.link_bandwidth));
        return latency_ns + transfer_time_ns;
    }

    // Calculate and store latency and transfer_time separately
    void calculateTimingComponents(const SimulationConfig& config) {
        if (config.link_bandwidth <= 0) {
            throw std::invalid_argument("Link bandwidth must be positive");
        }
        latency = static_cast<Time>(config.link_latency);
        transfer_time = static_cast<Time>(
            std::ceil(static_cast<double>(workload) /
                      config.link_bandwidth));
    }

    // Builder methods
    CommunicationEvent& setWorkload(uint64_t bits) {
        workload = bits;
        return *this;
    }

    // Convenience: set workload and auto-calculate execution time and timing components
    CommunicationEvent& setWorkload(uint64_t bits, const SimulationConfig& config) {
        workload = bits;
        calculateTimingComponents(config);
        execution_time = latency + transfer_time;
        return *this;
    }

    // Chain from base Event builder methods
    CommunicationEvent& setId(EventId id) {
        event_id = id;
        return *this;
    }

    CommunicationEvent& setLocation(ComponentId loc) {
        location = loc;
        return *this;
    }

    CommunicationEvent& setStartTime(Time time) {
        start_time = time;
        return *this;
    }

    CommunicationEvent& addDependency(EventId dep_id) {
        dependent_set.push_back(dep_id);
        remaining_deps.fetch_add(1);
        return *this;
    }

    CommunicationEvent& addDependencies(const std::vector<EventId>& deps) {
        for (EventId dep_id : deps) {
            addDependency(dep_id);
        }
        return *this;
    }

    CommunicationEvent& addIssue(EventId issue_id) {
        issue_set.push_back(issue_id);
        return *this;
    }

    CommunicationEvent& addIssues(const std::vector<EventId>& issues) {
        for (EventId issue_id : issues) {
            issue_set.push_back(issue_id);
        }
        return *this;
    }

    CommunicationEvent& setOrder(uint32_t ord) {
        order = ord;
        return *this;
    }

    CommunicationEvent& setBypassId(uint64_t id) {
        bypass_id = id;
        return *this;
    }

    // Memory tracking builder methods
    CommunicationEvent& setReleasedDataBits(uint64_t bits) {
        released_data_bits = bits;
        return *this;
    }

    CommunicationEvent& setStoredDataBits(uint64_t bits) {
        stored_data_bits = bits;
        return *this;
    }

    CommunicationEvent& setMemoryDelta(uint64_t released, uint64_t stored) {
        released_data_bits = released;
        stored_data_bits = stored;
        return *this;
    }

    CommunicationEvent& setSrcCard(ComponentId id) {
        src_card = id;
        return *this;
    }

    CommunicationEvent& setDstCard(ComponentId id) {
        dst_card = id;
        return *this;
    }

    CommunicationEvent& setEndpoints(ComponentId src, ComponentId dst) {
        src_card = src;
        dst_card = dst;
        return *this;
    }
};

// Helper functions for workload conversion

// Convert bytes to bits
inline uint64_t bytesToBits(uint64_t bytes) {
    return bytes * 8;
}

// Convert KB to bits
inline uint64_t kbToBits(uint64_t kb) {
    return kb * 8 * 1024;
}

// Convert MB to bits
inline uint64_t mbToBits(uint64_t mb) {
    return mb * 8 * 1024 * 1024;
}

// Convert GB to bits
inline uint64_t gbToBits(uint64_t gb) {
    return gb * 8ULL * 1024 * 1024 * 1024;
}

// Convert FLOPS to ops (same unit, just for clarity)
inline uint64_t flops(uint64_t ops) {
    return ops;
}

// Convert KFLOPS to ops
inline uint64_t kflops(uint64_t kops) {
    return kops * 1000;
}

// Convert MFLOPS to ops
inline uint64_t mflops(uint64_t mops) {
    return mops * 1000000;
}

// Convert GFLOPS to ops
inline uint64_t gflops(uint64_t gops) {
    return gops * 1000000000ULL;
}

// Convert TFLOPS to ops
inline uint64_t tflops(uint64_t tops) {
    return tops * 1000000000000ULL;
}

} // namespace meshsim
