#pragma once

#include "../task.hpp"
#include <vector>
#include <map>
#include <set>
#include <stdexcept>

namespace meshsim {

// Multicast communication task
// One source node broadcasts data to multiple destination nodes
// Uses a broadcast tree approach with bypass optimization:
// - Paths are merged so each link carries data only once
// - Events share the same bypass_id, enabling parallel transfer after latency
//
// Example: Node (0,0) multicasting to (0,2), (1,0), (1,2) in a 2x3 mesh:
//   (0,0) --EAST--> (0,1) --EAST--> (0,2)
//     |
//   SOUTH
//     v
//   (1,0) --EAST--> (1,1) --EAST--> (1,2)
//
// With bypass optimization, after the first link's latency completes,
// all downstream links can begin their latency phase in parallel.
class MulticastTask : public Task {
public:
    // Constructor
    // mesh: the mesh topology
    // config: simulation configuration
    // src_idx: source node index (physical mesh index)
    // dst_list: list of destination node indices (physical mesh indices)
    // data_size_bits: size of data to broadcast
    // use_bypass_optimization: if true, set bypass_id for parallel transfer
    MulticastTask(std::shared_ptr<Mesh2DTopology> mesh,
                  const SimulationConfig& config,
                  size_t src_idx,
                  const std::vector<size_t>& dst_list,
                  uint64_t data_size_bits,
                  bool use_bypass_optimization = true)
        : Task(mesh, config),
          src_idx_(src_idx),
          dst_list_(dst_list),
          data_size_bits_(data_size_bits),
          use_bypass_optimization_(use_bypass_optimization) {
        // Remove source from destination list if present
        dst_list_.erase(
            std::remove(dst_list_.begin(), dst_list_.end(), src_idx_),
            dst_list_.end());
    }

    std::string getName() const override {
        return use_bypass_optimization_ ? "Multicast(Optimized)" : "Multicast";
    }

    size_t getSourceIdx() const { return src_idx_; }
    const std::vector<size_t>& getDestinations() const { return dst_list_; }
    size_t getDestinationCount() const { return dst_list_.size(); }

    // Calculate total number of events (edges in broadcast tree)
    size_t getEventCount() const override {
        auto tree = buildBroadcastTree();
        return tree.size();
    }

    std::vector<Event> generateEvents(EventId start_event_id) override {
        std::vector<Event> events;
        first_events_.clear();
        last_events_.clear();

        auto tree = buildBroadcastTree();
        if (tree.empty()) return events;

        events.reserve(tree.size());
        EventId current_id = start_event_id;

        // Bypass ID for this broadcast (use start_event_id + 1 to ensure non-zero)
        uint64_t bypass_id = use_bypass_optimization_ ? (start_event_id + 1) : 0;

        // Map: (from_pos, to_pos) -> EventId
        std::map<std::pair<Position, Position>, EventId> edge_to_event;

        // Get source position
        auto [src_row, src_col] = mesh_->idxToCoord(src_idx_);
        Position src_pos = {src_row, src_col};

        // Build adjacency list for BFS traversal
        std::map<Position, std::vector<Position>> adj;
        for (const auto& edge : tree) {
            adj[edge.first].push_back(edge.second);
        }

        // BFS to process edges in correct order (parent before children)
        std::vector<std::pair<Position, uint32_t>> queue;  // (position, depth)
        std::map<Position, uint32_t> depth_map;
        queue.push_back({src_pos, 0});
        depth_map[src_pos] = 0;

        size_t queue_idx = 0;
        while (queue_idx < queue.size()) {
            auto [cur, cur_depth] = queue[queue_idx++];

            auto it = adj.find(cur);
            if (it != adj.end()) {
                for (const Position& next : it->second) {
                    ComponentId link = mesh_->getLink(cur.first, cur.second,
                                                      next.first, next.second);

                    uint32_t edge_depth = cur_depth + 1;

                    // Convert positions to indices for debug info
                    size_t cur_idx = mesh_->coordToIdx(cur.first, cur.second);
                    size_t next_idx = mesh_->coordToIdx(next.first, next.second);

                    CommunicationEvent comm;
                    comm.setId(current_id)
                        .setLocation(link)
                        .setStartTime(0)
                        .setOrder(edge_depth - 1)
                        .setWorkload(data_size_bits_, config_)
                        .setBypassId(bypass_id)
                        .setCommInfo(cur_idx, next_idx, "Multicast");

                    // Find parent edge and add dependency
                    for (const auto& edge : tree) {
                        if (edge.second == cur) {
                            auto parent_it = edge_to_event.find(edge);
                            if (parent_it != edge_to_event.end()) {
                                comm.addDependency(parent_it->second);
                                events[parent_it->second - start_event_id].addIssue(current_id);
                                break;
                            }
                        }
                    }

                    events.push_back(comm);
                    edge_to_event[{cur, next}] = current_id;
                    current_id++;

                    if (depth_map.find(next) == depth_map.end()) {
                        depth_map[next] = edge_depth;
                        queue.push_back({next, edge_depth});
                    }
                }
            }
        }

        // Record first/last events for each destination
        for (size_t dst_idx : dst_list_) {
            auto [dst_row, dst_col] = mesh_->idxToCoord(dst_idx);
            Position dst_pos = {dst_row, dst_col};

            // Find the edge that ends at dst_pos (last event)
            for (const auto& edge : tree) {
                if (edge.second == dst_pos) {
                    auto it = edge_to_event.find(edge);
                    if (it != edge_to_event.end()) {
                        last_events_[dst_idx] = it->second;
                    }
                    break;
                }
            }

            // Find first event on path to this destination
            auto path = mesh_->xyRoute(src_idx_, dst_idx);
            if (!path.empty()) {
                Position first_next = getNextPosition(src_pos, path[0]);
                auto it = edge_to_event.find({src_pos, first_next});
                if (it != edge_to_event.end()) {
                    first_events_[dst_idx] = it->second;
                }
            }
        }

        return events;
    }

    // Get first event ID for a specific destination
    EventId getFirstEventId(size_t dst_idx) const {
        auto it = first_events_.find(dst_idx);
        return (it != first_events_.end()) ? it->second : static_cast<EventId>(-1);
    }

    // Get last event ID for a specific destination
    EventId getLastEventId(size_t dst_idx) const {
        auto it = last_events_.find(dst_idx);
        return (it != last_events_.end()) ? it->second : static_cast<EventId>(-1);
    }

    const std::map<size_t, EventId>& getFirstEvents() const { return first_events_; }
    const std::map<size_t, EventId>& getLastEvents() const { return last_events_; }

private:
    using Position = std::pair<size_t, size_t>;
    using Edge = std::pair<Position, Position>;

    size_t src_idx_;
    std::vector<size_t> dst_list_;
    uint64_t data_size_bits_;
    bool use_bypass_optimization_;

    std::map<size_t, EventId> first_events_;  // dst_idx -> first event ID
    std::map<size_t, EventId> last_events_;   // dst_idx -> last event ID

    // Build broadcast tree using XY routing paths
    std::set<Edge> buildBroadcastTree() const {
        std::set<Edge> tree_edges;

        auto [src_row, src_col] = mesh_->idxToCoord(src_idx_);

        for (size_t dst_idx : dst_list_) {
            auto path = mesh_->xyRoute(src_idx_, dst_idx);
            if (path.empty()) continue;

            Position cur = {src_row, src_col};
            for (ComponentId link : path) {
                Position next = getNextPosition(cur, link);
                tree_edges.insert({cur, next});
                cur = next;
            }
        }

        return tree_edges;
    }

    // Given current position and link ID, determine next position
    Position getNextPosition(Position cur, ComponentId link) const {
        if (mesh_->hasLink(cur.first, cur.second, Direction::EAST) &&
            mesh_->getLink(cur.first, cur.second, Direction::EAST) == link) {
            return {cur.first, cur.second + 1};
        }
        if (mesh_->hasLink(cur.first, cur.second, Direction::WEST) &&
            mesh_->getLink(cur.first, cur.second, Direction::WEST) == link) {
            return {cur.first, cur.second - 1};
        }
        if (mesh_->hasLink(cur.first, cur.second, Direction::SOUTH) &&
            mesh_->getLink(cur.first, cur.second, Direction::SOUTH) == link) {
            return {cur.first + 1, cur.second};
        }
        if (mesh_->hasLink(cur.first, cur.second, Direction::NORTH) &&
            mesh_->getLink(cur.first, cur.second, Direction::NORTH) == link) {
            return {cur.first - 1, cur.second};
        }
        throw std::runtime_error("Link not found from position");
    }
};

} // namespace meshsim
