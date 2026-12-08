#pragma once

#include "../event/event.hpp"
#include "../event/workload_event.hpp"
#include "../topology/mesh2d.hpp"
#include "../core/config_parser.hpp"
#include <vector>
#include <memory>
#include <fstream>
#include <sstream>
#include <iomanip>

namespace meshsim {

// Base class for communication/computation tasks
// Tasks generate events that represent collective operations or patterns
class Task {
public:
    Task(std::shared_ptr<Mesh2DTopology> mesh, const SimulationConfig& config)
        : mesh_(mesh), config_(config) {}

    virtual ~Task() = default;

    // Generate events for this task
    // start_event_id: the starting event ID for generated events
    // Returns: vector of events representing this task
    virtual std::vector<Event> generateEvents(EventId start_event_id) = 0;

    // Get the number of events this task will generate
    virtual size_t getEventCount() const = 0;

    // Get task name for debugging/logging
    virtual std::string getName() const = 0;

    // Export events to trace file format
    // filepath: output file path (e.g., "output/task.trace")
    // events: vector of events to export
    // config: simulation config (used to reverse-calculate workload from timing)
    // task_name: optional task name for header comment
    // Returns: true if successful
    static bool exportToTrace(const std::string& filepath,
                              const std::vector<Event>& events,
                              const SimulationConfig& config,
                              const std::string& task_name = "") {
        std::ofstream file(filepath);
        if (!file.is_open()) {
            return false;
        }

        // Write header
        file << "# MeshSim Trace File\n";
        if (!task_name.empty()) {
            file << "# Task: " << task_name << "\n";
        }
        file << "# Generated events: " << events.size() << "\n";
        file << "#\n";
        file << "# Format:\n";
        file << "# Compute: <type=3> <id> <loc> <start> <cycles> <deps> [order] [released] [stored]\n";
        file << "# Communication: <type> <id> <loc> <start> <workload> <deps> [order] [bypass] [released] [stored]\n";
        file << "#\n";
        file << "# Memory tracking: src_card/dst_card are auto-populated from link endpoints\n";
        file << "\n";

        // Write events
        for (const Event& e : events) {
            int type = (e.kind == EventKind::COMMUNICATION || e.transfer_time > 0) ? 2 : 3;

            // Reverse-calculate workload from timing using config
            uint64_t workload = 0;
            if (type == 2) {
                // Communication: workload_bits = transfer_time * bandwidth
                // bandwidth is in Gbps = bits/ns
                workload = static_cast<uint64_t>(e.transfer_time * config.link_bandwidth);
            } else {
                workload = e.execution_time;
            }

            // Format dependencies
            std::string deps_str = "-";
            if (!e.dependent_set.empty()) {
                std::ostringstream oss;
                bool first = true;
                for (EventId dep : e.dependent_set) {
                    if (!first) oss << ",";
                    oss << dep;
                    first = false;
                }
                deps_str = oss.str();
            }

            // Write event line
            if (type == 3) {
                // Generic compute event
                file << type << " "
                     << e.event_id << " "
                     << e.location << " "
                     << e.start_time.load() << " "
                     << workload << " "
                     << deps_str << " "
                     << e.order;

                // Add memory fields if non-zero
                if (e.released_data_bits > 0 || e.stored_data_bits > 0) {
                    file << " " << e.released_data_bits << " " << e.stored_data_bits;
                }
                file << "\n";
            } else {
                // Communication event
                file << type << " "
                     << e.event_id << " "
                     << e.location << " "
                     << e.start_time.load() << " "
                     << workload << " "
                     << deps_str << " "
                     << e.order << " "
                     << e.bypass_id;

                // Add memory fields if non-zero
                if (e.released_data_bits > 0 || e.stored_data_bits > 0) {
                    file << " " << e.released_data_bits << " " << e.stored_data_bits;
                }
                file << "\n";
            }
        }

        file.close();
        return true;
    }

protected:
    std::shared_ptr<Mesh2DTopology> mesh_;
    const SimulationConfig& config_;

    // Helper: Create a chain of communication events along a path
    // Returns the last event ID used
    EventId createPathEvents(std::vector<Event>& events,
                             const std::vector<ComponentId>& path,
                             EventId start_id,
                             EventId dependency,
                             uint64_t data_bits) {
        EventId current_id = start_id;
        EventId prev_dep = dependency;

        for (size_t i = 0; i < path.size(); ++i) {
            CommunicationEvent comm;
            comm.setId(current_id)
                .setLocation(path[i])
                .setStartTime(0)
                .setWorkload(data_bits, config_);

            if (prev_dep != static_cast<EventId>(-1)) {
                comm.addDependency(prev_dep);
            }

            // Set up issue to next event in path
            if (i + 1 < path.size()) {
                comm.addIssue(current_id + 1);
            }

            events.push_back(comm);
            prev_dep = current_id;
            current_id++;
        }

        return current_id - 1;  // Return last event ID
    }
};

} // namespace meshsim
