#pragma once

#include "../task.hpp"
#include <vector>
#include <map>
#include <set>
#include <iostream>
#include <stdexcept>

namespace meshsim {

// AllGather: Each node broadcasts its data to all other nodes using broadcast trees.
// Optimized mode uses XY+YX parallel decomposition for better link utilization.
class AllGatherTask : public Task {
public:
    // Whole-mesh all-gather
    AllGatherTask(std::shared_ptr<Mesh2DTopology> mesh, const SimulationConfig& config,
                  uint64_t data_size_bits, bool use_optimized = false)
        : Task(mesh, config), data_size_bits_(data_size_bits), use_optimized_(use_optimized) {
        size_t n = mesh_->getNumCards();
        node_list_.reserve(n);
        for (size_t i = 0; i < n; ++i) node_list_.push_back(i);
        node_rows_ = mesh_->getRows();
        node_cols_ = mesh_->getCols();
    }

    // Regional all-gather with specified nodes and logical shape
    AllGatherTask(std::shared_ptr<Mesh2DTopology> mesh, const SimulationConfig& config,
                  uint64_t data_size_bits, const std::vector<size_t>& node_list,
                  std::pair<size_t, size_t> node_shape, bool use_optimized = false)
        : Task(mesh, config), data_size_bits_(data_size_bits), node_list_(node_list),
          node_rows_(node_shape.first), node_cols_(node_shape.second), use_optimized_(use_optimized) {
        if (node_rows_ * node_cols_ != node_list_.size())
            throw std::invalid_argument("node_shape does not match node_list size");
    }

    std::string getName() const override { return use_optimized_ ? "AllGather(Optimized)" : "AllGather"; }
    bool isOptimized() const { return use_optimized_; }
    const std::vector<size_t>& getNodeList() const { return node_list_; }
    size_t getNodeCount() const { return node_list_.size(); }
    std::pair<size_t, size_t> getNodeShape() const { return {node_rows_, node_cols_}; }

    size_t getEventCount() const override {
        size_t total = 0;
        if (!use_optimized_) {
            for (size_t i = 0; i < node_list_.size(); ++i)
                total += buildBroadcastTree(i).size();
        } else {
            // Pipelined XY+YX: for each source, row broadcast + column broadcasts from all row receivers
            // XY path: each source does row broadcast + col broadcast, plus each row receiver does col broadcast
            // YX path: each source does col broadcast + row broadcast, plus each col receiver does row broadcast
            for (size_t sr = 0; sr < node_rows_; ++sr) {
                for (size_t sc = 0; sc < node_cols_; ++sc) {
                    // XY: row broadcast + col broadcast from source + col broadcasts from row receivers
                    total += buildRowBroadcastTree(sr, sc).size();
                    total += buildColBroadcastTree(sc, sr).size();
                    for (size_t rc = 0; rc < node_cols_; ++rc) {
                        if (rc != sc) total += buildColBroadcastTree(rc, sr).size();
                    }
                    // YX: col broadcast + row broadcast from source + row broadcasts from col receivers
                    total += buildColBroadcastTree(sc, sr).size();
                    total += buildRowBroadcastTree(sr, sc).size();
                    for (size_t rr = 0; rr < node_rows_; ++rr) {
                        if (rr != sr) total += buildRowBroadcastTree(rr, sc).size();
                    }
                }
            }
        }
        return total;
    }

    std::vector<Event> generateEvents(EventId start_id) override {
        events_.clear();
        first_events_.clear();
        last_events_.clear();
        current_id_ = start_id;
        start_id_ = start_id;

        if (use_optimized_) {
            generateOptimized();
        } else {
            generateBasic();
        }
        return std::move(events_);
    }

    EventId getFirstEventId(size_t src, size_t dst) const {
        auto it = first_events_.find({src, dst});
        return it != first_events_.end() ? it->second : static_cast<EventId>(-1);
    }

    EventId getLastEventId(size_t src, size_t dst) const {
        auto it = last_events_.find({src, dst});
        return it != last_events_.end() ? it->second : static_cast<EventId>(-1);
    }

private:
    using Pos = std::pair<size_t, size_t>;
    using Edge = std::pair<Pos, Pos>;

    uint64_t data_size_bits_;
    std::vector<size_t> node_list_;
    size_t node_rows_, node_cols_;
    bool use_optimized_;

    // Runtime state
    std::vector<Event> events_;
    EventId current_id_, start_id_;
    std::map<std::pair<size_t, size_t>, EventId> first_events_, last_events_;

    // Get next position given current position and link
    Pos getNextPos(Pos cur, ComponentId link) const {
        for (auto dir : {Direction::EAST, Direction::WEST, Direction::SOUTH, Direction::NORTH}) {
            if (mesh_->hasLink(cur.first, cur.second, dir) &&
                mesh_->getLink(cur.first, cur.second, dir) == link) {
                switch (dir) {
                    case Direction::EAST:  return {cur.first, cur.second + 1};
                    case Direction::WEST:  return {cur.first, cur.second - 1};
                    case Direction::SOUTH: return {cur.first + 1, cur.second};
                    case Direction::NORTH: return {cur.first - 1, cur.second};
                }
            }
        }
        throw std::runtime_error("Link not found");
    }

    // Build broadcast tree from source to all destinations using XY routing
    std::set<Edge> buildBroadcastTree(size_t src_logical) const {
        std::set<Edge> edges;
        size_t src_phys = node_list_[src_logical];
        auto [sr, sc] = mesh_->idxToCoord(src_phys);

        for (size_t dst = 0; dst < node_list_.size(); ++dst) {
            if (dst == src_logical) continue;
            auto path = mesh_->xyRoute(src_phys, node_list_[dst]);
            Pos cur = {sr, sc};
            for (auto link : path) {
                Pos next = getNextPos(cur, link);
                edges.insert({cur, next});
                cur = next;
            }
        }
        return edges;
    }

    // Build row broadcast tree (horizontal)
    std::set<Edge> buildRowBroadcastTree(size_t row, size_t src_col) const {
        std::set<Edge> edges;
        size_t src_phys = node_list_[row * node_cols_ + src_col];
        auto [sr, sc] = mesh_->idxToCoord(src_phys);

        for (size_t c = 0; c < node_cols_; ++c) {
            if (c == src_col) continue;
            auto path = mesh_->xyRoute(src_phys, node_list_[row * node_cols_ + c]);
            Pos cur = {sr, sc};
            for (auto link : path) {
                Pos next = getNextPos(cur, link);
                edges.insert({cur, next});
                cur = next;
            }
        }
        return edges;
    }

    // Build column broadcast tree (vertical)
    std::set<Edge> buildColBroadcastTree(size_t col, size_t src_row) const {
        std::set<Edge> edges;
        size_t src_phys = node_list_[src_row * node_cols_ + col];
        auto [sr, sc] = mesh_->idxToCoord(src_phys);

        for (size_t r = 0; r < node_rows_; ++r) {
            if (r == src_row) continue;
            auto path = mesh_->xyRoute(src_phys, node_list_[r * node_cols_ + col]);
            Pos cur = {sr, sc};
            for (auto link : path) {
                Pos next = getNextPos(cur, link);
                edges.insert({cur, next});
                cur = next;
            }
        }
        return edges;
    }

    // Generate events from a broadcast tree using BFS
    // Returns map of edge -> event_id for dependency tracking
    std::map<Edge, EventId> generateTreeEvents(const std::set<Edge>& tree, Pos src,
                                                uint64_t data_bits, uint32_t order_base,
                                                const std::vector<EventId>& initial_deps = {},
                                                const std::string& tag = "AllGather") {
        if (tree.empty()) return {};

        std::map<Edge, EventId> edge_to_event;
        std::map<Pos, std::vector<Pos>> adj;
        for (const auto& e : tree) adj[e.first].push_back(e.second);

        // BFS traversal
        std::vector<std::pair<Pos, uint32_t>> queue = {{src, 0}};
        std::map<Pos, uint32_t> depth = {{src, 0}};

        for (size_t i = 0; i < queue.size(); ++i) {
            auto [cur, cur_depth] = queue[i];
            auto it = adj.find(cur);
            if (it == adj.end()) continue;

            for (const Pos& next : it->second) {
                ComponentId link = mesh_->getLink(cur.first, cur.second, next.first, next.second);
                uint32_t edge_depth = cur_depth + 1;

                // Order based on hop distance from source (closer = lower order = higher priority)
                uint32_t event_order = order_base + edge_depth - 1;

                // Convert positions to indices for debug info
                size_t cur_idx = mesh_->coordToIdx(cur.first, cur.second);
                size_t next_idx = mesh_->coordToIdx(next.first, next.second);

                CommunicationEvent comm;
                comm.setId(current_id_)
                    .setLocation(link)
                    .setStartTime(0)
                    .setOrder(event_order)
                    .setWorkload(data_bits, config_)
                    .setCommInfo(cur_idx, next_idx, tag);

                // Find parent dependency
                bool has_parent = false;
                for (const auto& e : tree) {
                    if (e.second == cur) {
                        auto pit = edge_to_event.find(e);
                        if (pit != edge_to_event.end()) {
                            comm.addDependency(pit->second);
                            events_[pit->second - start_id_].addIssue(current_id_);
                            has_parent = true;
                            break;
                        }
                    }
                }

                // First hop uses initial dependencies
                if (!has_parent) {
                    for (EventId dep : initial_deps) {
                        comm.addDependency(dep);
                        events_[dep - start_id_].addIssue(current_id_);
                    }
                }

                events_.push_back(comm);
                edge_to_event[{cur, next}] = current_id_++;

                if (depth.find(next) == depth.end()) {
                    depth[next] = edge_depth;
                    queue.push_back({next, edge_depth});
                }
            }
        }
        return edge_to_event;
    }

    // Find event ID for edge ending at destination
    EventId findLastEvent(const std::map<Edge, EventId>& edge_map, const std::set<Edge>& tree, Pos dst) {
        for (const auto& e : tree) {
            if (e.second == dst) {
                auto it = edge_map.find(e);
                if (it != edge_map.end()) return it->second;
            }
        }
        return static_cast<EventId>(-1);
    }

    void generateBasic() {
        events_.reserve(getEventCount());

        for (size_t src = 0; src < node_list_.size(); ++src) {
            auto tree = buildBroadcastTree(src);
            if (tree.empty()) continue;

            size_t src_phys = node_list_[src];
            auto [sr, sc] = mesh_->idxToCoord(src_phys);
            Pos src_pos = {sr, sc};

            auto edge_map = generateTreeEvents(tree, src_pos, data_size_bits_, 0);

            // Record first/last events
            for (size_t dst = 0; dst < node_list_.size(); ++dst) {
                if (dst == src) continue;
                auto [dr, dc] = mesh_->idxToCoord(node_list_[dst]);
                last_events_[{src, dst}] = findLastEvent(edge_map, tree, {dr, dc});

                auto path = mesh_->xyRoute(src_phys, node_list_[dst]);
                if (!path.empty()) {
                    Pos first_next = getNextPos(src_pos, path[0]);
                    auto it = edge_map.find({src_pos, first_next});
                    if (it != edge_map.end()) first_events_[{src, dst}] = it->second;
                }
            }
        }
    }

    void generateOptimized() {
        events_.reserve(getEventCount());

        // Split data between XY and YX paths
        // uint64_t xy_bits = (data_size_bits_ + 1) / 2;  // ceil
        // uint64_t yx_bits = data_size_bits_ / 2;        // floor
        uint64_t denom = 2 * (node_cols_ - 1) * (node_rows_ - 1);
        uint64_t xy_bits = (data_size_bits_ * (node_cols_ * node_rows_ - 2 * node_rows_ + 1) + denom - 1) / denom;
        uint64_t yx_bits = (data_size_bits_ * (node_cols_ * node_rows_ - 2 * node_cols_ + 1) + denom - 1) / denom;

        std::cout << "AllGather Optimized (Pipelined): data_size=" << data_size_bits_
                  << " bits, XY=" << xy_bits << " bits, YX=" << yx_bits << " bits\n";

        // XY path: Row broadcast -> immediate Column broadcast (pipelined)
        // For each source node, broadcast to row, then each receiver immediately broadcasts to column
        generatePipelinedXY(xy_bits);

        // YX path: Column broadcast -> immediate Row broadcast (pipelined)
        generatePipelinedYX(yx_bits);
    }

    // XY pipelined: each source broadcasts to row, each receiver immediately broadcasts down its column
    // No separate column broadcast from source - it's handled by the pipelined receivers
    void generatePipelinedXY(uint64_t data_bits) {
        for (size_t src_row = 0; src_row < node_rows_; ++src_row) {
            for (size_t src_col = 0; src_col < node_cols_; ++src_col) {
                size_t src_phys = node_list_[src_row * node_cols_ + src_col];
                auto [sr, sc] = mesh_->idxToCoord(src_phys);
                Pos src_pos = {sr, sc};

                // Row broadcast from source
                auto row_tree = buildRowBroadcastTree(src_row, src_col);
                auto row_edge_map = generateTreeEvents(row_tree, src_pos, data_bits, 0, {}, "AllGather_XY_Row");

                // Source also broadcasts down its own column (no dependency)
                auto src_col_tree = buildColBroadcastTree(src_col, src_row);
                generateTreeEvents(src_col_tree, src_pos, data_bits, node_rows_+1, {}, "AllGather_XY_Col");

                // Each node that received row data immediately broadcasts down its column
                for (size_t recv_col = 0; recv_col < node_cols_; ++recv_col) {
                    if (recv_col == src_col) continue;

                    size_t recv_phys = node_list_[src_row * node_cols_ + recv_col];
                    auto [rr, rc] = mesh_->idxToCoord(recv_phys);
                    Pos recv_pos = {rr, rc};

                    EventId row_recv_event = findLastEvent(row_edge_map, row_tree, recv_pos);
                    if (row_recv_event == static_cast<EventId>(-1)) continue;

                    auto col_tree = buildColBroadcastTree(recv_col, src_row);
                    if (!col_tree.empty()) {
                        generateTreeEvents(col_tree, recv_pos, data_bits, node_rows_+1, {row_recv_event}, "AllGather_XY_Col");
                    }
                }
            }
        }
    }

    // YX pipelined: each source broadcasts to column, each receiver immediately broadcasts across its row
    void generatePipelinedYX(uint64_t data_bits) {
        for (size_t src_row = 0; src_row < node_rows_; ++src_row) {
            for (size_t src_col = 0; src_col < node_cols_; ++src_col) {
                size_t src_phys = node_list_[src_row * node_cols_ + src_col];
                auto [sr, sc] = mesh_->idxToCoord(src_phys);
                Pos src_pos = {sr, sc};

                // Column broadcast from source
                auto col_tree = buildColBroadcastTree(src_col, src_row);
                auto col_edge_map = generateTreeEvents(col_tree, src_pos, data_bits, 0, {}, "AllGather_YX_Col");

                // Source also broadcasts across its own row (no dependency)
                auto src_row_tree = buildRowBroadcastTree(src_row, src_col);
                generateTreeEvents(src_row_tree, src_pos, data_bits, node_cols_+1, {}, "AllGather_YX_Row");

                // Each node that received column data immediately broadcasts across its row
                for (size_t recv_row = 0; recv_row < node_rows_; ++recv_row) {
                    if (recv_row == src_row) continue;

                    size_t recv_phys = node_list_[recv_row * node_cols_ + src_col];
                    auto [rr, rc] = mesh_->idxToCoord(recv_phys);
                    Pos recv_pos = {rr, rc};

                    EventId col_recv_event = findLastEvent(col_edge_map, col_tree, recv_pos);
                    if (col_recv_event == static_cast<EventId>(-1)) continue;

                    auto row_tree = buildRowBroadcastTree(recv_row, src_col);
                    if (!row_tree.empty()) {
                        generateTreeEvents(row_tree, recv_pos, data_bits, node_cols_+1, {col_recv_event}, "AllGather_YX_Row");
                    }
                }
            }
        }
    }
};

} // namespace meshsim
