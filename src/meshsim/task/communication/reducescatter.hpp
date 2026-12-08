#pragma once

#include "../task.hpp"
#include <vector>
#include <map>
#include <set>
#include <iostream>
#include <stdexcept>

namespace meshsim {

// ReduceScatter: Each node receives a part of data from all other nodes.
// This is the reverse of AllGather - we generate AllGather paths and reverse them.
// Optimized mode uses reversed XY+YX parallel decomposition.
class ReduceScatterTask : public Task {
public:
    // Whole-mesh reduce-scatter
    ReduceScatterTask(std::shared_ptr<Mesh2DTopology> mesh, const SimulationConfig& config,
                      uint64_t data_size_bits, bool use_optimized = false)
        : Task(mesh, config), data_size_bits_(data_size_bits), use_optimized_(use_optimized) {
        size_t n = mesh_->getNumCards();
        node_list_.reserve(n);
        for (size_t i = 0; i < n; ++i) node_list_.push_back(i);
        node_rows_ = mesh_->getRows();
        node_cols_ = mesh_->getCols();
    }

    // Regional reduce-scatter with specified nodes and logical shape
    ReduceScatterTask(std::shared_ptr<Mesh2DTopology> mesh, const SimulationConfig& config,
                      uint64_t data_size_bits, const std::vector<size_t>& node_list,
                      std::pair<size_t, size_t> node_shape, bool use_optimized = false)
        : Task(mesh, config), data_size_bits_(data_size_bits), node_list_(node_list),
          node_rows_(node_shape.first), node_cols_(node_shape.second), use_optimized_(use_optimized) {
        if (node_rows_ * node_cols_ != node_list_.size())
            throw std::invalid_argument("node_shape does not match node_list size");
    }

    std::string getName() const override { return use_optimized_ ? "ReduceScatter(Optimized)" : "ReduceScatter"; }
    bool isOptimized() const { return use_optimized_; }
    const std::vector<size_t>& getNodeList() const { return node_list_; }
    size_t getNodeCount() const { return node_list_.size(); }
    std::pair<size_t, size_t> getNodeShape() const { return {node_rows_, node_cols_}; }

    size_t getEventCount() const override {
        // Same as AllGather - reversed paths have same number of edges
        size_t total = 0;
        if (!use_optimized_) {
            for (size_t i = 0; i < node_list_.size(); ++i)
                total += buildBroadcastTree(i).size();
        } else {
            // Mirror AllGather's structure exactly (same event count)
            // For each destination (dr, dc):
            // Reversed XY: row gather + col gather from dst + col gathers from row senders
            // Reversed YX: col gather + row gather from dst + row gathers from col senders
            for (size_t dr = 0; dr < node_rows_; ++dr) {
                for (size_t dc = 0; dc < node_cols_; ++dc) {
                    // Reversed XY: row gather + col gather from dst + col gathers from row senders
                    total += buildRowBroadcastTree(dr, dc).size();  // row gather (reversed)
                    total += buildColBroadcastTree(dc, dr).size();  // dst's col gather
                    for (size_t sc = 0; sc < node_cols_; ++sc) {
                        if (sc != dc) total += buildColBroadcastTree(sc, dr).size();
                    }
                    // Reversed YX: col gather + row gather from dst + row gathers from col senders
                    total += buildColBroadcastTree(dc, dr).size();  // col gather (reversed)
                    total += buildRowBroadcastTree(dr, dc).size();  // dst's row gather
                    for (size_t sr = 0; sr < node_rows_; ++sr) {
                        if (sr != dr) total += buildRowBroadcastTree(sr, dc).size();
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

    // (src, dst) means: src sends its chunk destined for dst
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
    // (Same as AllGather - we'll reverse this for gather)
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

    // Reverse all edges in a tree
    std::set<Edge> reverseTree(const std::set<Edge>& tree) const {
        std::set<Edge> reversed;
        for (const auto& e : tree) {
            reversed.insert({e.second, e.first});
        }
        return reversed;
    }

    // Compute depth from root for each node in a gather tree
    // In gather tree, root is the destination (where all edges converge)
    std::map<Pos, uint32_t> computeDepthFromRoot(const std::set<Edge>& gather_tree, Pos root) const {
        std::map<Pos, uint32_t> depth;
        depth[root] = 0;

        // Build reverse adjacency: for each node, find nodes that send TO it
        std::map<Pos, std::vector<Pos>> senders;
        for (const auto& e : gather_tree) {
            senders[e.second].push_back(e.first);
        }

        // BFS from root going backward (toward leaves)
        std::vector<Pos> queue = {root};
        for (size_t i = 0; i < queue.size(); ++i) {
            Pos cur = queue[i];
            auto it = senders.find(cur);
            if (it == senders.end()) continue;

            for (const Pos& sender : it->second) {
                if (depth.find(sender) == depth.end()) {
                    depth[sender] = depth[cur] + 1;
                    queue.push_back(sender);
                }
            }
        }
        return depth;
    }

    // Generate events for a gather tree (leaves send first, converging to root)
    // Returns map of edge -> event_id for dependency tracking
    // global_max_depth: if 0, compute from tree; otherwise use provided value for consistent ordering
    std::map<Edge, EventId> generateGatherTreeEvents(const std::set<Edge>& gather_tree, Pos root,
                                                      uint64_t data_bits, uint32_t order_base,
                                                      const std::vector<EventId>& final_deps = {},
                                                      const std::string& tag = "ReduceScatter",
                                                      uint32_t global_max_depth = 0) {
        if (gather_tree.empty()) return {};

        std::map<Edge, EventId> edge_to_event;

        // Compute depth from root for ordering
        auto depth = computeDepthFromRoot(gather_tree, root);

        // Use provided global_max_depth, or compute from tree if not provided
        uint32_t max_depth = global_max_depth;
        if (max_depth == 0) {
            for (const auto& [pos, d] : depth) {
                max_depth = std::max(max_depth, d);
            }
        }

        // Build adjacency: for each node, find nodes that send TO it (children in gather tree)
        std::map<Pos, std::vector<Pos>> children;
        for (const auto& e : gather_tree) {
            children[e.second].push_back(e.first);
        }

        // Process edges in order: farther from root (higher depth) first
        // Sort edges by sender depth (descending)
        std::vector<Edge> sorted_edges(gather_tree.begin(), gather_tree.end());
        std::sort(sorted_edges.begin(), sorted_edges.end(),
                  [&depth](const Edge& a, const Edge& b) {
                      return depth[a.first] > depth[b.first];
                  });

        for (const auto& edge : sorted_edges) {
            Pos sender = edge.first;
            Pos receiver = edge.second;

            // Order: leaf nodes (farthest from destination) execute first
            // sender_depth = distance from sender to destination
            // max_depth - sender_depth: leaves get order 0, destination-adjacent get max order
            uint32_t sender_depth = depth[sender];
            uint32_t event_order = order_base + (max_depth - sender_depth);

            // Get link from sender to receiver
            ComponentId link = mesh_->getLink(sender.first, sender.second, receiver.first, receiver.second);

            // Convert positions to indices for debug info
            size_t sender_idx = mesh_->coordToIdx(sender.first, sender.second);
            size_t receiver_idx = mesh_->coordToIdx(receiver.first, receiver.second);

            CommunicationEvent comm;
            comm.setId(current_id_)
                .setLocation(link)
                .setStartTime(0)
                .setOrder(event_order)
                .setWorkload(data_bits, config_)
                .setCommInfo(sender_idx, receiver_idx, tag);

            // Dependencies: all edges that send TO the sender must complete first
            auto it = children.find(sender);
            if (it != children.end()) {
                for (const Pos& child : it->second) {
                    auto eit = edge_to_event.find({child, sender});
                    if (eit != edge_to_event.end()) {
                        comm.addDependency(eit->second);
                        events_[eit->second - start_id_].addIssue(current_id_);
                    }
                }
            }

            // If this is the final edge to root and we have final_deps, add them
            if (receiver == root && !final_deps.empty()) {
                // This is handled by the caller for pipelined mode
            }

            events_.push_back(comm);
            edge_to_event[edge] = current_id_++;
        }

        return edge_to_event;
    }

    // Find event ID for edge starting from source (first hop in gather)
    EventId findFirstEvent(const std::map<Edge, EventId>& edge_map, const std::set<Edge>& tree, Pos src) {
        // Find edge that starts from src (leaf node)
        for (const auto& e : tree) {
            if (e.first == src) {
                auto it = edge_map.find(e);
                if (it != edge_map.end()) return it->second;
            }
        }
        return static_cast<EventId>(-1);
    }

    // Find event ID for edge ending at destination (last hop in gather)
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

        for (size_t dst = 0; dst < node_list_.size(); ++dst) {
            // Build AllGather broadcast tree FROM dst, then reverse it
            auto broadcast_tree = buildBroadcastTree(dst);
            auto gather_tree = reverseTree(broadcast_tree);
            if (gather_tree.empty()) continue;

            size_t dst_phys = node_list_[dst];
            auto [dr, dc] = mesh_->idxToCoord(dst_phys);
            Pos dst_pos = {dr, dc};

            // Use global max_depth for consistent ordering across all destinations
            uint32_t global_max_depth = static_cast<uint32_t>((node_rows_ - 1) + (node_cols_ - 1));
            auto edge_map = generateGatherTreeEvents(gather_tree, dst_pos, data_size_bits_, 0, {}, "ReduceScatter", global_max_depth);

            // Record first/last events for each (src, dst) pair
            for (size_t src = 0; src < node_list_.size(); ++src) {
                if (src == dst) continue;
                auto [sr, sc] = mesh_->idxToCoord(node_list_[src]);
                Pos src_pos = {sr, sc};

                // First event: edge starting from src
                first_events_[{src, dst}] = findFirstEvent(edge_map, gather_tree, src_pos);

                // Last event: edge ending at dst
                last_events_[{src, dst}] = findLastEvent(edge_map, gather_tree, dst_pos);
            }
        }
    }

    void generateOptimized() {
        events_.reserve(getEventCount());

        // Same data split as AllGather
        uint64_t denom = 2 * (node_cols_ - 1) * (node_rows_ - 1);
        uint64_t xy_bits = (data_size_bits_ * (node_cols_ * node_rows_ - 2 * node_rows_ + 1) + denom - 1) / denom;
        uint64_t yx_bits = (data_size_bits_ * (node_cols_ * node_rows_ - 2 * node_cols_ + 1) + denom - 1) / denom;

        std::cout << "ReduceScatter Optimized (Pipelined): data_size=" << data_size_bits_
                  << " bits, XY=" << xy_bits << " bits, YX=" << yx_bits << " bits\n";

        // Iterate over SOURCES (like AllGather) to match link usage pattern exactly
        // AllGather XY: source broadcasts to row, then receivers broadcast to columns
        // ReduceScatter reversed XY: columns gather to row nodes, then row gathers to destination
        // The key is to iterate over sources so the same links get the same number of events
        generateReversedXY(xy_bits);
        generateReversedYX(yx_bits);
    }

    // Reversed XY: iterate over DESTINATIONS (reverse of AllGather which iterates over sources)
    // AllGather XY for source S: S broadcasts to row, then row receivers broadcast to columns
    // ReduceScatter reversed XY for destination D: columns gather to row, then row gathers to D
    //
    // Data flow for destination D at (dst_row, dst_col):
    // - Column gathers: each column gathers data to (dst_row, col) for all cols
    // - Row gather: (dst_row, *) gathers to (dst_row, dst_col)
    // - Dependency: row gather depends on column gathers completing at each sender position
    void generateReversedXY(uint64_t data_bits) {
        for (size_t dst_row = 0; dst_row < node_rows_; ++dst_row) {
            for (size_t dst_col = 0; dst_col < node_cols_; ++dst_col) {
                size_t dst_phys = node_list_[dst_row * node_cols_ + dst_col];
                auto [dr, dc] = mesh_->idxToCoord(dst_phys);
                Pos dst_pos = {dr, dc};

                // Store column gather last events for row gather dependencies
                std::map<size_t, EventId> col_gather_last_events;

                // Phase 1: Column gathers (order 0-2) - each column gathers to (dst_row, col)
                // Destination's own column gather
                auto dst_col_broadcast = buildColBroadcastTree(dst_col, dst_row);
                auto dst_col_gather = reverseTree(dst_col_broadcast);
                auto dst_col_edge_map = generateGatherTreeEvents(dst_col_gather, dst_pos, data_bits, 0, {}, "RS_XY_Col", static_cast<uint32_t>(node_rows_ - 1));
                col_gather_last_events[dst_col] = findLastEvent(dst_col_edge_map, dst_col_gather, dst_pos);

                // Each other column gathers to (dst_row, col)
                for (size_t col = 0; col < node_cols_; ++col) {
                    if (col == dst_col) continue;

                    size_t recv_phys = node_list_[dst_row * node_cols_ + col];
                    auto [rr, rc] = mesh_->idxToCoord(recv_phys);
                    Pos recv_pos = {rr, rc};

                    auto col_broadcast = buildColBroadcastTree(col, dst_row);
                    auto col_gather = reverseTree(col_broadcast);
                    if (!col_gather.empty()) {
                        auto col_edge_map = generateGatherTreeEvents(col_gather, recv_pos, data_bits, 0, {}, "RS_XY_Col", static_cast<uint32_t>(node_rows_ - 1));
                        col_gather_last_events[col] = findLastEvent(col_edge_map, col_gather, recv_pos);
                    }
                }

                // Phase 2: Row gather TO destination (order 5-7)
                // Row gather depends on column gathers at each sender position
                auto row_broadcast = buildRowBroadcastTree(dst_row, dst_col);
                auto row_gather = reverseTree(row_broadcast);
                if (!row_gather.empty()) {
                    generateRowGatherWithColDeps(row_gather, dst_pos, data_bits, static_cast<uint32_t>(node_cols_ + 1),
                        col_gather_last_events, "RS_XY_Row", static_cast<uint32_t>(node_cols_ - 1));
                }
            }
        }
    }

    // Reversed YX: iterate over DESTINATIONS (reverse of AllGather which iterates over sources)
    // AllGather YX for source S: S broadcasts to column, then column receivers broadcast to rows
    // ReduceScatter reversed YX for destination D: rows gather to column, then column gathers to D
    void generateReversedYX(uint64_t data_bits) {
        for (size_t dst_row = 0; dst_row < node_rows_; ++dst_row) {
            for (size_t dst_col = 0; dst_col < node_cols_; ++dst_col) {
                size_t dst_phys = node_list_[dst_row * node_cols_ + dst_col];
                auto [dr, dc] = mesh_->idxToCoord(dst_phys);
                Pos dst_pos = {dr, dc};

                // Store row gather last events for column gather dependencies
                std::map<size_t, EventId> row_gather_last_events;

                // Phase 1: Row gathers (order 0-2) - each row gathers to (row, dst_col)
                // Destination's own row gather
                auto dst_row_broadcast = buildRowBroadcastTree(dst_row, dst_col);
                auto dst_row_gather = reverseTree(dst_row_broadcast);
                auto dst_row_edge_map = generateGatherTreeEvents(dst_row_gather, dst_pos, data_bits, 0, {}, "RS_YX_Row", static_cast<uint32_t>(node_cols_ - 1));
                row_gather_last_events[dst_row] = findLastEvent(dst_row_edge_map, dst_row_gather, dst_pos);

                // Each other row gathers to (row, dst_col)
                for (size_t row = 0; row < node_rows_; ++row) {
                    if (row == dst_row) continue;

                    size_t recv_phys = node_list_[row * node_cols_ + dst_col];
                    auto [rr, rc] = mesh_->idxToCoord(recv_phys);
                    Pos recv_pos = {rr, rc};

                    auto row_broadcast = buildRowBroadcastTree(row, dst_col);
                    auto row_gather = reverseTree(row_broadcast);
                    if (!row_gather.empty()) {
                        auto row_edge_map = generateGatherTreeEvents(row_gather, recv_pos, data_bits, 0, {}, "RS_YX_Row", static_cast<uint32_t>(node_cols_ - 1));
                        row_gather_last_events[row] = findLastEvent(row_edge_map, row_gather, recv_pos);
                    }
                }

                // Phase 2: Column gather TO destination (order 5-7)
                // Column gather depends on row gathers at each sender position
                auto col_broadcast = buildColBroadcastTree(dst_col, dst_row);
                auto col_gather = reverseTree(col_broadcast);
                if (!col_gather.empty()) {
                    generateColGatherWithRowDeps(col_gather, dst_pos, data_bits, static_cast<uint32_t>(node_rows_ + 1),
                        row_gather_last_events, "RS_YX_Col", static_cast<uint32_t>(node_rows_ - 1));
                }
            }
        }
    }

    // Generate row gather events where each sender depends on its column gather
    std::map<Edge, EventId> generateRowGatherWithColDeps(const std::set<Edge>& gather_tree, Pos root,
                                                          uint64_t data_bits, uint32_t order_base,
                                                          const std::map<size_t, EventId>& col_gather_last,
                                                          const std::string& tag, uint32_t global_max_depth = 0) {
        if (gather_tree.empty()) return {};

        std::map<Edge, EventId> edge_to_event;
        auto depth = computeDepthFromRoot(gather_tree, root);

        uint32_t max_depth = global_max_depth;
        if (max_depth == 0) {
            for (const auto& [pos, d] : depth) max_depth = std::max(max_depth, d);
        }

        std::map<Pos, std::vector<Pos>> children;
        for (const auto& e : gather_tree) children[e.second].push_back(e.first);

        // Find leaf nodes
        std::set<Pos> leaf_nodes;
        for (const auto& e : gather_tree) {
            if (children.find(e.first) == children.end()) leaf_nodes.insert(e.first);
        }

        std::vector<Edge> sorted_edges(gather_tree.begin(), gather_tree.end());
        std::sort(sorted_edges.begin(), sorted_edges.end(),
                  [&depth](const Edge& a, const Edge& b) { return depth[a.first] > depth[b.first]; });

        for (const auto& edge : sorted_edges) {
            Pos sender = edge.first;
            Pos receiver = edge.second;

            uint32_t sender_depth = depth[sender];
            uint32_t event_order = order_base + (max_depth - sender_depth);

            ComponentId link = mesh_->getLink(sender.first, sender.second, receiver.first, receiver.second);
            size_t sender_idx = mesh_->coordToIdx(sender.first, sender.second);
            size_t receiver_idx = mesh_->coordToIdx(receiver.first, receiver.second);

            CommunicationEvent comm;
            comm.setId(current_id_)
                .setLocation(link)
                .setStartTime(0)
                .setOrder(event_order)
                .setWorkload(data_bits, config_)
                .setCommInfo(sender_idx, receiver_idx, tag);

            // Dependencies from children in gather tree
            auto it = children.find(sender);
            if (it != children.end()) {
                for (const Pos& child : it->second) {
                    auto eit = edge_to_event.find({child, sender});
                    if (eit != edge_to_event.end()) {
                        comm.addDependency(eit->second);
                        events_[eit->second - start_id_].addIssue(current_id_);
                    }
                }
            }

            // If sender is a leaf node, add dependency on column gather at sender's column
            if (leaf_nodes.count(sender) > 0) {
                size_t sender_col = sender.second;
                auto col_it = col_gather_last.find(sender_col);
                if (col_it != col_gather_last.end() && col_it->second != static_cast<EventId>(-1)) {
                    comm.addDependency(col_it->second);
                    events_[col_it->second - start_id_].addIssue(current_id_);
                }
            }

            events_.push_back(comm);
            edge_to_event[edge] = current_id_++;
        }

        return edge_to_event;
    }

    // Generate column gather events where each sender depends on its row gather
    std::map<Edge, EventId> generateColGatherWithRowDeps(const std::set<Edge>& gather_tree, Pos root,
                                                          uint64_t data_bits, uint32_t order_base,
                                                          const std::map<size_t, EventId>& row_gather_last,
                                                          const std::string& tag, uint32_t global_max_depth = 0) {
        if (gather_tree.empty()) return {};

        std::map<Edge, EventId> edge_to_event;
        auto depth = computeDepthFromRoot(gather_tree, root);

        uint32_t max_depth = global_max_depth;
        if (max_depth == 0) {
            for (const auto& [pos, d] : depth) max_depth = std::max(max_depth, d);
        }

        std::map<Pos, std::vector<Pos>> children;
        for (const auto& e : gather_tree) children[e.second].push_back(e.first);

        // Find leaf nodes
        std::set<Pos> leaf_nodes;
        for (const auto& e : gather_tree) {
            if (children.find(e.first) == children.end()) leaf_nodes.insert(e.first);
        }

        std::vector<Edge> sorted_edges(gather_tree.begin(), gather_tree.end());
        std::sort(sorted_edges.begin(), sorted_edges.end(),
                  [&depth](const Edge& a, const Edge& b) { return depth[a.first] > depth[b.first]; });

        for (const auto& edge : sorted_edges) {
            Pos sender = edge.first;
            Pos receiver = edge.second;

            uint32_t sender_depth = depth[sender];
            uint32_t event_order = order_base + (max_depth - sender_depth);

            ComponentId link = mesh_->getLink(sender.first, sender.second, receiver.first, receiver.second);
            size_t sender_idx = mesh_->coordToIdx(sender.first, sender.second);
            size_t receiver_idx = mesh_->coordToIdx(receiver.first, receiver.second);

            CommunicationEvent comm;
            comm.setId(current_id_)
                .setLocation(link)
                .setStartTime(0)
                .setOrder(event_order)
                .setWorkload(data_bits, config_)
                .setCommInfo(sender_idx, receiver_idx, tag);

            // Dependencies from children in gather tree
            auto it = children.find(sender);
            if (it != children.end()) {
                for (const Pos& child : it->second) {
                    auto eit = edge_to_event.find({child, sender});
                    if (eit != edge_to_event.end()) {
                        comm.addDependency(eit->second);
                        events_[eit->second - start_id_].addIssue(current_id_);
                    }
                }
            }

            // If sender is a leaf node, add dependency on row gather at sender's row
            if (leaf_nodes.count(sender) > 0) {
                size_t sender_row = sender.first;
                auto row_it = row_gather_last.find(sender_row);
                if (row_it != row_gather_last.end() && row_it->second != static_cast<EventId>(-1)) {
                    comm.addDependency(row_it->second);
                    events_[row_it->second - start_id_].addIssue(current_id_);
                }
            }

            events_.push_back(comm);
            edge_to_event[edge] = current_id_++;
        }

        return edge_to_event;
    }

    // Generate gather tree events with an initial dependency for the first hop
    std::map<Edge, EventId> generateGatherTreeEventsWithInitialDep(const std::set<Edge>& gather_tree, Pos root,
                                                                     uint64_t data_bits, uint32_t order_base,
                                                                     EventId initial_dep, const std::string& tag,
                                                                     uint32_t global_max_depth = 0) {
        if (gather_tree.empty()) return {};

        std::map<Edge, EventId> edge_to_event;
        auto depth = computeDepthFromRoot(gather_tree, root);

        uint32_t max_depth = global_max_depth;
        if (max_depth == 0) {
            for (const auto& [pos, d] : depth) max_depth = std::max(max_depth, d);
        }

        std::map<Pos, std::vector<Pos>> children;
        for (const auto& e : gather_tree) children[e.second].push_back(e.first);

        // Find leaf nodes
        std::set<Pos> leaf_nodes;
        for (const auto& e : gather_tree) {
            if (children.find(e.first) == children.end()) leaf_nodes.insert(e.first);
        }

        std::vector<Edge> sorted_edges(gather_tree.begin(), gather_tree.end());
        std::sort(sorted_edges.begin(), sorted_edges.end(),
                  [&depth](const Edge& a, const Edge& b) { return depth[a.first] > depth[b.first]; });

        for (const auto& edge : sorted_edges) {
            Pos sender = edge.first;
            Pos receiver = edge.second;

            uint32_t sender_depth = depth[sender];
            uint32_t event_order = order_base + (max_depth - sender_depth);

            ComponentId link = mesh_->getLink(sender.first, sender.second, receiver.first, receiver.second);
            size_t sender_idx = mesh_->coordToIdx(sender.first, sender.second);
            size_t receiver_idx = mesh_->coordToIdx(receiver.first, receiver.second);

            CommunicationEvent comm;
            comm.setId(current_id_)
                .setLocation(link)
                .setStartTime(0)
                .setOrder(event_order)
                .setWorkload(data_bits, config_)
                .setCommInfo(sender_idx, receiver_idx, tag);

            // Dependencies from children in gather tree
            auto it = children.find(sender);
            if (it != children.end()) {
                for (const Pos& child : it->second) {
                    auto eit = edge_to_event.find({child, sender});
                    if (eit != edge_to_event.end()) {
                        comm.addDependency(eit->second);
                        events_[eit->second - start_id_].addIssue(current_id_);
                    }
                }
            }

            // If sender is a leaf node, add initial dependency
            if (leaf_nodes.count(sender) > 0 && initial_dep != static_cast<EventId>(-1)) {
                comm.addDependency(initial_dep);
                events_[initial_dep - start_id_].addIssue(current_id_);
            }

            events_.push_back(comm);
            edge_to_event[edge] = current_id_++;
        }

        return edge_to_event;
    }

    // Generate gather tree events where leaf nodes have additional dependencies
    std::map<Edge, EventId> generateGatherTreeEventsWithDeps(const std::set<Edge>& gather_tree, Pos root,
                                                              uint64_t data_bits, uint32_t order_base,
                                                              const std::vector<EventId>& leaf_deps,
                                                              const std::string& tag,
                                                              uint32_t global_max_depth = 0) {
        if (gather_tree.empty()) return {};

        std::map<Edge, EventId> edge_to_event;

        // Compute depth from root for ordering
        auto depth = computeDepthFromRoot(gather_tree, root);

        // Use provided global_max_depth, or compute from tree if not provided
        uint32_t max_depth = global_max_depth;
        if (max_depth == 0) {
            for (const auto& [pos, d] : depth) {
                max_depth = std::max(max_depth, d);
            }
        }

        // Build adjacency: for each node, find nodes that send TO it
        std::map<Pos, std::vector<Pos>> children;
        for (const auto& e : gather_tree) {
            children[e.second].push_back(e.first);
        }

        // Find leaf nodes (nodes with no children sending to them)
        std::set<Pos> leaf_nodes;
        for (const auto& e : gather_tree) {
            if (children.find(e.first) == children.end()) {
                leaf_nodes.insert(e.first);
            }
        }

        // Process edges in order: farther from root first
        std::vector<Edge> sorted_edges(gather_tree.begin(), gather_tree.end());
        std::sort(sorted_edges.begin(), sorted_edges.end(),
                  [&depth](const Edge& a, const Edge& b) {
                      return depth[a.first] > depth[b.first];
                  });

        for (const auto& edge : sorted_edges) {
            Pos sender = edge.first;
            Pos receiver = edge.second;

            // Order: leaf nodes (farthest from destination) execute first
            uint32_t sender_depth = depth[sender];
            uint32_t event_order = order_base + (max_depth - sender_depth);

            ComponentId link = mesh_->getLink(sender.first, sender.second, receiver.first, receiver.second);

            size_t sender_idx = mesh_->coordToIdx(sender.first, sender.second);
            size_t receiver_idx = mesh_->coordToIdx(receiver.first, receiver.second);

            CommunicationEvent comm;
            comm.setId(current_id_)
                .setLocation(link)
                .setStartTime(0)
                .setOrder(event_order)
                .setWorkload(data_bits, config_)
                .setCommInfo(sender_idx, receiver_idx, tag);

            // Dependencies from children in gather tree
            auto it = children.find(sender);
            if (it != children.end()) {
                for (const Pos& child : it->second) {
                    auto eit = edge_to_event.find({child, sender});
                    if (eit != edge_to_event.end()) {
                        comm.addDependency(eit->second);
                        events_[eit->second - start_id_].addIssue(current_id_);
                    }
                }
            }

            // If sender is a leaf node, add leaf_deps
            if (leaf_nodes.count(sender) > 0) {
                for (EventId dep : leaf_deps) {
                    if (dep != static_cast<EventId>(-1)) {
                        comm.addDependency(dep);
                        events_[dep - start_id_].addIssue(current_id_);
                    }
                }
            }

            events_.push_back(comm);
            edge_to_event[edge] = current_id_++;
        }

        return edge_to_event;
    }
};

} // namespace meshsim
