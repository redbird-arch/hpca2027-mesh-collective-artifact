#pragma once

#include "event.hpp"
#include "workload_event.hpp"
#include "../component/component_factory.hpp"
#include "../core/config_parser.hpp"
#include <vector>

namespace meshsim {

// Event generator - creates events for the simulation
class EventGenerator {
public:
    EventGenerator(const ComponentFactory::ComponentIds& component_ids,
                   const SimulationConfig& config)
        : component_ids_(component_ids), config_(config) {}

    // Generate events for the simulation
    // Override this method to implement custom event generation logic
    virtual std::vector<Event> generateEvents() {
        return createDemoEvents();
    }

    virtual ~EventGenerator() = default;

protected:
    const ComponentFactory::ComponentIds& component_ids_;
    const SimulationConfig& config_;

    // Convert ops -> cycles given a power value (TOPS). Ceiling division so
    // tiny workloads still take at least 1 cycle.
    static uint64_t opsToCycles(uint64_t ops, double power_tops) {
        uint64_t ops_per_ns = static_cast<uint64_t>(power_tops * 1e3);
        if (ops_per_ns == 0) ops_per_ns = 1;
        return (ops + ops_per_ns - 1) / ops_per_ns;
    }

    // Demo event generation - can be used as reference
    std::vector<Event> createDemoEvents() {
        std::vector<Event> events;

        if (component_ids_.cards.size() < 2 ||
            component_ids_.links.size() < 2 ||
            component_ids_.compute_resources.size() < 2) {
            return events;
        }

        ComponentId compute0 = component_ids_.compute_resources[0];
        ComponentId compute1 = component_ids_.compute_resources[1];
        ComponentId link0 = component_ids_.links[0];
        ComponentId link1 = component_ids_.links[1];

        // Event dependency chain 1: E0 -> E1 -> E2 -> E3
        // Card0 computes -> Link0 transfers -> Card1 computes -> Link1 transfers back

        // Event 0: Card0 tensor compute, 1 GFLOP -> cycles via tensor_power.
        GenericComputeEvent e0;
        e0.setId(0)
          .setLocation(compute0)
          .setStartTime(0)
          .setCycles(opsToCycles(gflops(1), config_.tensor_power));
        e0.issue_set.push_back(1);
        events.push_back(e0);

        // Event 1: Link0 transfer 1 MB (depends on event 0)
        CommunicationEvent e1;
        e1.setId(1)
          .setLocation(link0)
          .setStartTime(0)
          .setWorkload(mbToBits(1), config_)
          .addDependency(0)
          .addIssue(2);
        events.push_back(e1);

        // Event 2: Card1 tensor compute, 2 GFLOP (depends on event 1)
        GenericComputeEvent e2;
        e2.setId(2)
          .setLocation(compute1)
          .setStartTime(0)
          .setCycles(opsToCycles(gflops(2), config_.tensor_power))
          .addDependency(1);
        e2.issue_set.push_back(3);
        events.push_back(e2);

        // Event 3: Link1 transfer 512 KB back (depends on event 2)
        CommunicationEvent e3;
        e3.setId(3)
          .setLocation(link1)
          .setStartTime(0)
          .setWorkload(kbToBits(512), config_)
          .addDependency(2);
        events.push_back(e3);

        // Event dependency chain 2: E4 -> E5
        // Card0 vector compute -> Card1 vector compute

        // Event 4: Card0 vector compute, 500 MFLOP (no deps, starts at time 50)
        GenericComputeEvent e4;
        e4.setId(4)
          .setLocation(compute0)
          .setStartTime(50)
          .setCycles(opsToCycles(mflops(500), config_.vector_power));
        e4.issue_set.push_back(5);
        events.push_back(e4);

        // Event 5: Card1 vector compute, 800 MFLOP (depends on event 4)
        GenericComputeEvent e5;
        e5.setId(5)
          .setLocation(compute1)
          .setStartTime(0)
          .setCycles(opsToCycles(mflops(800), config_.vector_power))
          .addDependency(4);
        events.push_back(e5);

        return events;
    }
};

} // namespace meshsim
