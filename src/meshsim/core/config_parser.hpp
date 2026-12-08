#pragma once

#include "types.hpp"
#include <string>
#include <fstream>
#include <unordered_map>
#include <utility>
#include <vector>
#include <iostream>

namespace meshsim {

// Unified configuration from .cfg file
struct SimulationConfig {
    // Simulation settings
    size_t num_threads = 8;
    Time max_simulation_time = TIME_MAX;
    bool verbose = false;
    std::string output_dir = "./output";

    // Topology configuration
    std::string topology = "default";  // "default", "mesh2d", etc.
    size_t mesh_rows = 2;              // For mesh2d topology
    size_t mesh_cols = 2;              // For mesh2d topology

    // Component configuration (used when topology = "default")
    size_t num_cards = 2;
    size_t num_links = 2;
    size_t compute_resources_per_card = 1;
    size_t memory_nodes_per_card = 1;

    // Card computation parameters (all cards share same config)
    // Power in TOPS (Tera Operations Per Second), 1 TOP = 10^12 ops/s
    double tensor_power = 256.0;   // Tensor computation power (TOPS)
    double vector_power = 8.0;     // Vector computation power (TOPS)
    double card_capacity_gb = 64.0; // Default memory-node capacity (GB)

    // Link communication parameters (all links share same config)
    // Latency in nanoseconds, bandwidth in Gbps
    double link_latency = 1.0;     // Link latency (ns)
    double link_bandwidth = 1024.0; // Link bandwidth (Gbps)
    bool latency_hidden = false;   // If true, latency can overlap with previous transfer

    // Parse from file
    static SimulationConfig fromFile(const std::string& filepath) {
        SimulationConfig config;
        std::ifstream file(filepath);

        if (!file.is_open()) {
            std::cerr << "[ConfigParser] Warning: Cannot open config file: " << filepath
                      << ", using defaults\n";
            return config;
        }

        std::unordered_map<std::string, std::string> values;
        std::string line;

        while (std::getline(file, line)) {
            // Skip empty lines and comments
            line = trim(line);
            if (line.empty() || line[0] == '#') {
                continue;
            }

            // Parse key = value
            size_t pos = line.find('=');
            if (pos != std::string::npos) {
                std::string key = trim(line.substr(0, pos));
                std::string value = trim(line.substr(pos + 1));
                values[key] = value;
            }
        }

        file.close();

        // Apply parsed values
        if (values.count("num_threads")) {
            config.num_threads = std::stoull(values["num_threads"]);
        }
        if (values.count("max_simulation_time")) {
            std::string val = values["max_simulation_time"];
            if (val == "inf" || val == "INF" || val == "Inf") {
                config.max_simulation_time = TIME_MAX;
            } else {
                config.max_simulation_time = std::stoull(val);
            }
        }
        if (values.count("verbose")) {
            config.verbose = (values["verbose"] == "true" || values["verbose"] == "1");
        }
        if (values.count("output_dir")) {
            config.output_dir = values["output_dir"];
        }
        if (values.count("num_cards")) {
            config.num_cards = std::stoull(values["num_cards"]);
        }
        if (values.count("num_links")) {
            config.num_links = std::stoull(values["num_links"]);
        }
        if (values.count("compute_resources_per_card")) {
            config.compute_resources_per_card = std::stoull(values["compute_resources_per_card"]);
        }
        if (values.count("memory_nodes_per_card")) {
            config.memory_nodes_per_card = std::stoull(values["memory_nodes_per_card"]);
        }

        // Topology configuration
        if (values.count("topology")) {
            config.topology = values["topology"];
        }
        if (values.count("mesh_rows")) {
            config.mesh_rows = std::stoull(values["mesh_rows"]);
        }
        if (values.count("mesh_cols")) {
            config.mesh_cols = std::stoull(values["mesh_cols"]);
        }

        // For mesh2d topology, compute num_cards and num_links automatically
        if (config.topology == "mesh2d") {
            config.num_cards = config.mesh_rows * config.mesh_cols;
            // Each pair of neighbors has 2 links (bidirectional)
            // Horizontal edges: mesh_rows * (mesh_cols - 1)
            // Vertical edges: (mesh_rows - 1) * mesh_cols
            config.num_links = 2 * (config.mesh_rows * (config.mesh_cols - 1) +
                                    (config.mesh_rows - 1) * config.mesh_cols);
        }

        // Card computation parameters
        if (values.count("tensor_power")) {
            config.tensor_power = std::stod(values["tensor_power"]);
        }
        if (values.count("vector_power")) {
            config.vector_power = std::stod(values["vector_power"]);
        }
        if (values.count("card_capacity_gb")) {
            config.card_capacity_gb = std::stod(values["card_capacity_gb"]);
        }

        // Link communication parameters
        if (values.count("link_latency")) {
            config.link_latency = std::stod(values["link_latency"]);
        }
        if (values.count("link_bandwidth")) {
            config.link_bandwidth = std::stod(values["link_bandwidth"]);
        }
        if (values.count("latency_hidden")) {
            config.latency_hidden = (values["latency_hidden"] == "true" || values["latency_hidden"] == "1");
        }

        return config;
    }

    // Apply command-line overrides (key-value pairs)
    void applyOverrides(const std::vector<std::pair<std::string, std::string>>& overrides) {
        for (const auto& [key, value] : overrides) {
            if (key == "num_threads") {
                num_threads = std::stoull(value);
            } else if (key == "max_simulation_time") {
                if (value == "inf" || value == "INF" || value == "Inf") {
                    max_simulation_time = TIME_MAX;
                } else {
                    max_simulation_time = std::stoull(value);
                }
            } else if (key == "verbose") {
                verbose = (value == "true" || value == "1" || value == "True");
            } else if (key == "output_dir") {
                output_dir = value;
            } else if (key == "num_cards") {
                num_cards = std::stoull(value);
            } else if (key == "num_links") {
                num_links = std::stoull(value);
            } else if (key == "compute_resources_per_card") {
                compute_resources_per_card = std::stoull(value);
            } else if (key == "memory_nodes_per_card") {
                memory_nodes_per_card = std::stoull(value);
            } else if (key == "topology") {
                topology = value;
            } else if (key == "mesh_rows") {
                mesh_rows = std::stoull(value);
            } else if (key == "mesh_cols") {
                mesh_cols = std::stoull(value);
            } else if (key == "tensor_power") {
                tensor_power = std::stod(value);
            } else if (key == "vector_power") {
                vector_power = std::stod(value);
            } else if (key == "card_capacity_gb") {
                card_capacity_gb = std::stod(value);
            } else if (key == "link_latency") {
                link_latency = std::stod(value);
            } else if (key == "link_bandwidth") {
                link_bandwidth = std::stod(value);
            } else if (key == "latency_hidden") {
                latency_hidden = (value == "true" || value == "1" || value == "True");
            } else {
                std::cerr << "[ConfigParser] Warning: Unknown config key: " << key << "\n";
            }
        }

        // Recompute mesh2d derived values if topology is mesh2d
        if (topology == "mesh2d") {
            num_cards = mesh_rows * mesh_cols;
            num_links = 2 * (mesh_rows * (mesh_cols - 1) + (mesh_rows - 1) * mesh_cols);
        }
    }

private:
    static std::string trim(const std::string& str) {
        size_t start = str.find_first_not_of(" \t\r\n");
        if (start == std::string::npos) return "";
        size_t end = str.find_last_not_of(" \t\r\n");
        return str.substr(start, end - start + 1);
    }
};

} // namespace meshsim
