#pragma once

#include "../task.hpp"
#include <vector>
#include <unordered_set>
#include <stdexcept>
#include <cmath>

namespace meshsim {

// AllToAll communication task
// Each card sends different data to every other card
// For N cards, this generates N*(N-1) point-to-point communications
// Each communication is routed using XY routing through the mesh
//
// Supports regional all-to-all by specifying a node list and node_shape.
// node_shape defines the logical mesh shape (rows, cols) of the participating nodes.
// If no node list is provided, performs all-to-all on the entire mesh.
//
// Optimized mode (use_optimized=true):
//   Splits data into two halves and runs XY and YX patterns in parallel:
//   - XY half (ceil size): Row all-to-all first, then Column all-to-all
//   - YX half (floor size): Column all-to-all first, then Row all-to-all
//   This utilizes all links simultaneously for better performance.
class AllToAllTask : public Task {
public:
    // Constructor for whole-mesh all-to-all
    // mesh: the mesh topology
    // config: simulation configuration
    // data_size_bits: size of data each card sends to each other card
    // use_optimized: if true, use XY+YX decomposition algorithm
    AllToAllTask(std::shared_ptr<Mesh2DTopology> mesh,
                 const SimulationConfig& config,
                 uint64_t data_size_bits,
                 bool use_optimized = false)
        : Task(mesh, config), data_size_bits_(data_size_bits), use_optimized_(use_optimized) {
        // Default: use all nodes in the mesh with mesh's shape
        size_t num_cards = mesh_->getNumCards();
        node_list_.reserve(num_cards);
        for (size_t i = 0; i < num_cards; ++i) {
            node_list_.push_back(i);
        }
        // Use physical mesh shape as logical shape
        node_rows_ = mesh_->getRows();
        node_cols_ = mesh_->getCols();
    }

    // Constructor for regional all-to-all with specified node list and logical shape
    // mesh: the mesh topology
    // config: simulation configuration
    // data_size_bits: size of data each card sends to each other card
    // node_list: list of node indices (physical mesh indices) participating in the all-to-all
    // node_shape: logical mesh shape {rows, cols} of the node_list
    //             node_list[i] maps to logical position (i / cols, i % cols)
    // use_optimized: if true, use XY+YX decomposition algorithm
    AllToAllTask(std::shared_ptr<Mesh2DTopology> mesh,
                 const SimulationConfig& config,
                 uint64_t data_size_bits,
                 const std::vector<size_t>& node_list,
                 std::pair<size_t, size_t> node_shape,
                 bool use_optimized = false)
        : Task(mesh, config), data_size_bits_(data_size_bits),
          node_list_(node_list), node_rows_(node_shape.first), node_cols_(node_shape.second),
          use_optimized_(use_optimized) {
        if (node_rows_ * node_cols_ != node_list_.size()) {
            throw std::invalid_argument("node_shape (" + std::to_string(node_rows_) + "x" +
                                        std::to_string(node_cols_) + ") does not match node_list size (" +
                                        std::to_string(node_list_.size()) + ")");
        }
    }

    std::string getName() const override {
        return use_optimized_ ? "AllToAll(Optimized)" : "AllToAll";
    }

    // Get the node list participating in this all-to-all
    const std::vector<size_t>& getNodeList() const {
        return node_list_;
    }

    // Get number of participating nodes
    size_t getNodeCount() const {
        return node_list_.size();
    }

    // Get logical mesh shape
    std::pair<size_t, size_t> getNodeShape() const {
        return {node_rows_, node_cols_};
    }

    // Check if using optimized algorithm
    bool isOptimized() const {
        return use_optimized_;
    }

    // Calculate total number of events
    size_t getEventCount() const override {
        if (!use_optimized_) {
            // Original: direct point-to-point
            size_t total_events = 0;
            for (size_t src : node_list_) {
                for (size_t dst : node_list_) {
                    if (src != dst) {
                        total_events += mesh_->getManhattanDistanceByIdx(src, dst);
                    }
                }
            }
            return total_events;
        } else {
            // Optimized: XY + YX decomposition
            // XY: row all-to-all (cols-1 per node * rows) + col all-to-all (rows-1 per node * cols)
            // YX: same structure
            // Each row all-to-all: for each pair in row, physical hops
            // Each col all-to-all: for each pair in col, physical hops
            size_t total = 0;

            // Row all-to-all events (for both XY and YX)
            for (size_t row = 0; row < node_rows_; ++row) {
                for (size_t src_col = 0; src_col < node_cols_; ++src_col) {
                    for (size_t dst_col = 0; dst_col < node_cols_; ++dst_col) {
                        if (src_col != dst_col) {
                            size_t src_phys = node_list_[row * node_cols_ + src_col];
                            size_t dst_phys = node_list_[row * node_cols_ + dst_col];
                            total += mesh_->getManhattanDistanceByIdx(src_phys, dst_phys);
                        }
                    }
                }
            }

            // Column all-to-all events (for both XY and YX)
            for (size_t col = 0; col < node_cols_; ++col) {
                for (size_t src_row = 0; src_row < node_rows_; ++src_row) {
                    for (size_t dst_row = 0; dst_row < node_rows_; ++dst_row) {
                        if (src_row != dst_row) {
                            size_t src_phys = node_list_[src_row * node_cols_ + col];
                            size_t dst_phys = node_list_[dst_row * node_cols_ + col];
                            total += mesh_->getManhattanDistanceByIdx(src_phys, dst_phys);
                        }
                    }
                }
            }

            // Both XY and YX have same event count, multiply by 2
            return total * 2;
        }
    }

    // Generate all events for the all-to-all communication
    std::vector<Event> generateEvents(EventId start_event_id) override {
        if (use_optimized_) {
            return generateEventsOptimized(start_event_id);
        } else {
            return generateEventsBasic(start_event_id);
        }
    }

    // Get the first event ID for a specific src-dst communication (logical indices)
    // Call after generateEvents()
    EventId getFirstEventId(size_t src_logical, size_t dst_logical) const {
        auto it = first_events_.find({src_logical, dst_logical});
        if (it != first_events_.end()) {
            return it->second;
        }
        return static_cast<EventId>(-1);
    }

    // Get the last event ID for a specific src-dst communication (logical indices)
    // Call after generateEvents()
    EventId getLastEventId(size_t src_logical, size_t dst_logical) const {
        auto it = last_events_.find({src_logical, dst_logical});
        if (it != last_events_.end()) {
            return it->second;
        }
        return static_cast<EventId>(-1);
    }

    // Get all first event IDs (for adding dependencies from computation)
    const std::map<std::pair<size_t, size_t>, EventId>& getFirstEvents() const {
        return first_events_;
    }

    // Get all last event IDs (for adding dependencies to computation)
    const std::map<std::pair<size_t, size_t>, EventId>& getLastEvents() const {
        return last_events_;
    }

    // Convert logical index to physical index
    size_t logicalToPhysical(size_t logical_idx) const {
        if (logical_idx >= node_list_.size()) {
            return static_cast<size_t>(-1);
        }
        return node_list_[logical_idx];
    }

    // Convert logical (row, col) to physical index
    size_t logicalToPhysical(size_t logical_row, size_t logical_col) const {
        if (logical_row >= node_rows_ || logical_col >= node_cols_) {
            return static_cast<size_t>(-1);
        }
        return node_list_[logical_row * node_cols_ + logical_col];
    }

protected:
    // Routing function. Dispatches through the mesh's route(): plain XY DOR
    // when fault-free, fault-tolerant Wild-First (sandwich) routing when the
    // mesh has failed links. WFR detours can be longer than the Manhattan
    // distance, so order computations below clamp the subtraction.
    virtual std::vector<ComponentId> route(size_t src_idx, size_t dst_idx) const {
        return mesh_->route(src_idx, dst_idx);
    }

    // Basic all-to-all: direct point-to-point with XY routing
    std::vector<Event> generateEventsBasic(EventId start_event_id) {
        std::vector<Event> events;

        // Clear previous state
        first_events_.clear();
        last_events_.clear();

        // Reserve space for efficiency
        events.reserve(getEventCount());

        // Find max physical distance for order calculation
        size_t max_distance = 0;
        for (size_t src : node_list_) {
            for (size_t dst : node_list_) {
                if (src != dst) {
                    size_t dist = mesh_->getManhattanDistanceByIdx(src, dst);
                    if (dist > max_distance) {
                        max_distance = dist;
                    }
                }
            }
        }

        EventId current_id = start_event_id;

        // For each source node in the node list (using logical index)
        for (size_t src_logical = 0; src_logical < node_list_.size(); ++src_logical) {
            size_t src_physical = node_list_[src_logical];

            // Send to each destination node in the node list
            for (size_t dst_logical = 0; dst_logical < node_list_.size(); ++dst_logical) {
                if (src_logical == dst_logical) {
                    continue;  // Skip self
                }

                size_t dst_physical = node_list_[dst_logical];

                // Use routing to get path from src to dst (physical indices)
                auto path = route(src_physical, dst_physical);

                if (path.empty()) {
                    continue;
                }

                // Calculate order: longer physical paths get lower order (higher priority)
                uint32_t path_order = static_cast<uint32_t>(
                    max_distance > path.size() ? max_distance - path.size() : 0);

                // Create communication events along the path
                EventId first_event_of_path = current_id;

                for (size_t hop = 0; hop < path.size(); ++hop) {
                    CommunicationEvent comm;
                    comm.setId(current_id)
                        .setLocation(path[hop])
                        .setStartTime(0)
                        .setOrder(path_order)
                        .setWorkload(data_size_bits_, config_)
                        .setCommInfo(src_physical, dst_physical, "AllToAll");

                    if (hop > 0) {
                        comm.addDependency(current_id - 1);
                    }
                    if (hop + 1 < path.size()) {
                        comm.addIssue(current_id + 1);
                    }

                    events.push_back(comm);
                    current_id++;
                }

                first_events_[{src_logical, dst_logical}] = first_event_of_path;
                last_events_[{src_logical, dst_logical}] = current_id - 1;
            }
        }

        return events;
    }

    // Optimized all-to-all: XY + YX decomposition
    // XY half (ceil): Row all-to-all -> Column all-to-all
    // YX half (floor): Column all-to-all -> Row all-to-all
    std::vector<Event> generateEventsOptimized(EventId start_event_id) {
        std::vector<Event> events;

        // Clear previous state
        first_events_.clear();
        last_events_.clear();

        events.reserve(getEventCount());

        // Split data size: XY gets ceil, YX gets floor
        uint64_t xy_data_bits = (data_size_bits_ + 1) / 2;  // ceil
        uint64_t yx_data_bits = data_size_bits_ / 2;        // floor

        EventId current_id = start_event_id;

        // Track last events of each phase for dependencies
        // xy_row_last[row][src_col][dst_col] = last event ID of row all-to-all
        // yx_col_last[col][src_row][dst_row] = last event ID of col all-to-all
        std::map<std::tuple<size_t, size_t, size_t>, EventId> xy_row_last;
        std::map<std::tuple<size_t, size_t, size_t>, EventId> yx_col_last;

        // Find max distances for order calculation
        size_t max_row_dist = 0;
        size_t max_col_dist = 0;
        for (size_t row = 0; row < node_rows_; ++row) {
            for (size_t c1 = 0; c1 < node_cols_; ++c1) {
                for (size_t c2 = 0; c2 < node_cols_; ++c2) {
                    if (c1 != c2) {
                        size_t src = node_list_[row * node_cols_ + c1];
                        size_t dst = node_list_[row * node_cols_ + c2];
                        size_t dist = mesh_->getManhattanDistanceByIdx(src, dst);
                        if (dist > max_row_dist) max_row_dist = dist;
                    }
                }
            }
        }
        for (size_t col = 0; col < node_cols_; ++col) {
            for (size_t r1 = 0; r1 < node_rows_; ++r1) {
                for (size_t r2 = 0; r2 < node_rows_; ++r2) {
                    if (r1 != r2) {
                        size_t src = node_list_[r1 * node_cols_ + col];
                        size_t dst = node_list_[r2 * node_cols_ + col];
                        size_t dist = mesh_->getManhattanDistanceByIdx(src, dst);
                        if (dist > max_col_dist) max_col_dist = dist;
                    }
                }
            }
        }

        // ============ XY Half: Row all-to-all first, then Column all-to-all ============

        // XY Phase 1: Row all-to-all (horizontal communication)
        for (size_t row = 0; row < node_rows_; ++row) {
            for (size_t src_col = 0; src_col < node_cols_; ++src_col) {
                for (size_t dst_col = 0; dst_col < node_cols_; ++dst_col) {
                    if (src_col == dst_col) continue;

                    size_t src_phys = node_list_[row * node_cols_ + src_col];
                    size_t dst_phys = node_list_[row * node_cols_ + dst_col];
                    auto path = route(src_phys, dst_phys);

                    if (path.empty()) continue;

                    uint32_t path_order = static_cast<uint32_t>(
                        max_row_dist > path.size() ? max_row_dist - path.size() : 0);

                    for (size_t hop = 0; hop < path.size(); ++hop) {
                        CommunicationEvent comm;
                        comm.setId(current_id)
                            .setLocation(path[hop])
                            .setStartTime(0)
                            .setOrder(path_order)
                            .setWorkload(xy_data_bits * node_rows_, config_)
                            .setCommInfo(src_phys, dst_phys, "AllToAll_XY_Row");

                        // Add dependency on previous hop in path
                        if (hop > 0) {
                            comm.addDependency(current_id - 1);
                        }

                        if (hop + 1 < path.size()) {
                            comm.addIssue(current_id + 1);
                        }

                        events.push_back(comm);
                        current_id++;
                    }

                    xy_row_last[{row, src_col, dst_col}] = current_id - 1;
                }
            }
        }

        // XY Phase 2: Column all-to-all (vertical communication)
        // Each node in column sends to other nodes in same column
        // Dependency: must wait for row phase to complete (data arrived from row neighbors)
        for (size_t col = 0; col < node_cols_; ++col) {
            for (size_t src_row = 0; src_row < node_rows_; ++src_row) {
                for (size_t dst_row = 0; dst_row < node_rows_; ++dst_row) {
                    if (src_row == dst_row) continue;

                    size_t src_phys = node_list_[src_row * node_cols_ + col];
                    size_t dst_phys = node_list_[dst_row * node_cols_ + col];
                    auto path = route(src_phys, dst_phys);

                    if (path.empty()) continue;

                    uint32_t path_order = static_cast<uint32_t>(
                        max_col_dist > path.size() ? max_col_dist - path.size() : 0);

                    for (size_t hop = 0; hop < path.size(); ++hop) {
                        CommunicationEvent comm;
                        comm.setId(current_id)
                            .setLocation(path[hop])
                            .setStartTime(0)
                            .setOrder(path_order+node_rows_+1)
                            .setWorkload(xy_data_bits * node_cols_, config_)
                            .setCommInfo(src_phys, dst_phys, "AllToAll_XY_Col");

                        if (hop > 0) {
                            comm.addDependency(current_id - 1);
                        } else {
                            // First hop depends on row phase completion
                            // Node (src_row, col) needs data from all nodes in its row
                            for (size_t other_col = 0; other_col < node_cols_; ++other_col) {
                                if (other_col != col) {
                                    auto it = xy_row_last.find({src_row, other_col, col});
                                    if (it != xy_row_last.end()) {
                                        comm.addDependency(it->second);
                                        events[it->second - start_event_id].addIssue(current_id);
                                    }
                                }
                            }
                        }

                        if (hop + 1 < path.size()) {
                            comm.addIssue(current_id + 1);
                        }

                        events.push_back(comm);
                        current_id++;
                    }
                }
            }
        }

        // ============ YX Half: Column all-to-all first, then Row all-to-all ============

        // YX Phase 1: Column all-to-all (vertical communication)
        for (size_t col = 0; col < node_cols_; ++col) {
            for (size_t src_row = 0; src_row < node_rows_; ++src_row) {
                for (size_t dst_row = 0; dst_row < node_rows_; ++dst_row) {
                    if (src_row == dst_row) continue;

                    size_t src_phys = node_list_[src_row * node_cols_ + col];
                    size_t dst_phys = node_list_[dst_row * node_cols_ + col];
                    auto path = route(src_phys, dst_phys);

                    if (path.empty()) continue;

                    uint32_t path_order = static_cast<uint32_t>(
                        max_col_dist > path.size() ? max_col_dist - path.size() : 0);

                    for (size_t hop = 0; hop < path.size(); ++hop) {
                        CommunicationEvent comm;
                        comm.setId(current_id)
                            .setLocation(path[hop])
                            .setStartTime(0)
                            .setOrder(path_order)
                            .setWorkload(yx_data_bits * node_cols_, config_)
                            .setCommInfo(src_phys, dst_phys, "AllToAll_YX_Col");

                        if (hop > 0) {
                            comm.addDependency(current_id - 1);
                        }

                        if (hop + 1 < path.size()) {
                            comm.addIssue(current_id + 1);
                        }

                        events.push_back(comm);
                        current_id++;
                    }

                    yx_col_last[{col, src_row, dst_row}] = current_id - 1;
                }
            }
        }

        // YX Phase 2: Row all-to-all (horizontal communication)
        for (size_t row = 0; row < node_rows_; ++row) {
            for (size_t src_col = 0; src_col < node_cols_; ++src_col) {
                for (size_t dst_col = 0; dst_col < node_cols_; ++dst_col) {
                    if (src_col == dst_col) continue;

                    size_t src_phys = node_list_[row * node_cols_ + src_col];
                    size_t dst_phys = node_list_[row * node_cols_ + dst_col];
                    auto path = route(src_phys, dst_phys);

                    if (path.empty()) continue;

                    uint32_t path_order = static_cast<uint32_t>(
                        max_row_dist > path.size() ? max_row_dist - path.size() : 0);

                    for (size_t hop = 0; hop < path.size(); ++hop) {
                        CommunicationEvent comm;
                        comm.setId(current_id)
                            .setLocation(path[hop])
                            .setStartTime(0)
                            .setOrder(path_order+node_cols_+1)
                            .setWorkload(yx_data_bits * node_rows_, config_)
                            .setCommInfo(src_phys, dst_phys, "AllToAll_YX_Row");

                        if (hop > 0) {
                            comm.addDependency(current_id - 1);
                        } else {
                            // First hop depends on column phase completion
                            for (size_t other_row = 0; other_row < node_rows_; ++other_row) {
                                if (other_row != row) {
                                    auto it = yx_col_last.find({src_col, other_row, row});
                                    if (it != yx_col_last.end()) {
                                        comm.addDependency(it->second);
                                        events[it->second - start_event_id].addIssue(current_id);
                                    }
                                }
                            }
                        }

                        if (hop + 1 < path.size()) {
                            comm.addIssue(current_id + 1);
                        }

                        events.push_back(comm);
                        current_id++;
                    }
                }
            }
        }

        return events;
    }

private:
    uint64_t data_size_bits_;
    std::vector<size_t> node_list_;  // Physical node indices participating in all-to-all
    size_t node_rows_;               // Logical mesh rows
    size_t node_cols_;               // Logical mesh cols
    bool use_optimized_;             // Use XY+YX decomposition algorithm

    // Maps (src_logical, dst_logical) -> first/last event ID for that communication
    std::map<std::pair<size_t, size_t>, EventId> first_events_;
    std::map<std::pair<size_t, size_t>, EventId> last_events_;
};

} // namespace meshsim
