#pragma once

#include "../engine/simulation_engine.hpp"
#include "../topology/mesh2d.hpp"
#include <vector>
#include <memory>
#include <iostream>
#include <utility>

namespace meshsim {

// Component factory - creates and registers components with the engine
class ComponentFactory {
public:
    explicit ComponentFactory(SimulationEngine& engine) : engine_(engine) {}

    // Create components based on config, returns component IDs
    struct ComponentIds {
        std::vector<ComponentId> cards;
        std::vector<ComponentId> links;
        std::vector<ComponentId> compute_resources;
        std::vector<ComponentId> memory_nodes;

        // Optional mesh topology (set when topology = "mesh2d")
        std::shared_ptr<Mesh2DTopology> mesh2d;

        // Mesh dimensions (valid when mesh2d is set)
        size_t mesh_rows = 0;
        size_t mesh_cols = 0;
    };

    ComponentIds createComponents(const SimulationConfig& config) {
        ComponentIds ids;

        if (config.topology == "mesh2d") {
            // Create 2D mesh topology
            auto mesh = std::make_shared<Mesh2DTopology>(engine_, config.mesh_rows, config.mesh_cols);

            if (config.verbose) {
                mesh->printInfo();
            }

            ids.cards = mesh->getAllCards();
            ids.links = mesh->getAllLinks();
            ids.compute_resources = mesh->getAllComputeResources();
            ids.memory_nodes = mesh->getAllMemoryNodes();
            ids.mesh2d = mesh;
            ids.mesh_rows = config.mesh_rows;
            ids.mesh_cols = config.mesh_cols;
        } else {
            // Default: create flat lists of components
            for (size_t i = 0; i < config.num_cards; ++i) {
                ids.cards.push_back(engine_.createCard());
            }

            for (size_t i = 0; i < config.num_links; ++i) {
                ids.links.push_back(engine_.createLink());
            }

            auto local_ids = engine_.createDefaultLocalResourcesForCards(ids.cards);
            ids.compute_resources = std::move(local_ids.compute_resources);
            ids.memory_nodes = std::move(local_ids.memory_nodes);
        }

        return ids;
    }

private:
    SimulationEngine& engine_;
};

} // namespace meshsim
