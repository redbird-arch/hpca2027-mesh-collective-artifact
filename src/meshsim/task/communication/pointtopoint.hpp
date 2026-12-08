#pragma once

#include "../task.hpp"
#include <vector>
#include <map>
#include <stdexcept>

namespace meshsim {

// PointToPoint communication task
// Single source sends data to single destination using XY routing
// Creates a chain of communication events along the path
//
// Example: Node (0,0) sending to (2,3) in a 4x4 mesh:
//   (0,0) --EAST--> (0,1) --EAST--> (0,2) --EAST--> (0,3)
//                                                     |
//                                                   SOUTH
//                                                     v
//                                                   (1,3)
//                                                     |
//                                                   SOUTH
//                                                     v
//                                                   (2,3)
//
// Total hops = |dst_col - src_col| + |dst_row - src_row| = 3 + 2 = 5
class PointToPointTask : public Task {
public:
    // Constructor with physical indices
    // mesh: the mesh topology
    // config: simulation configuration
    // src_idx: source node index (physical mesh index)
    // dst_idx: destination node index (physical mesh index)
    // data_size_bits: size of data to transfer
    PointToPointTask(std::shared_ptr<Mesh2DTopology> mesh,
                     const SimulationConfig& config,
                     size_t src_idx,
                     size_t dst_idx,
                     uint64_t data_size_bits)
        : Task(mesh, config),
          src_idx_(src_idx),
          dst_idx_(dst_idx),
          data_size_bits_(data_size_bits) {
        if (src_idx_ == dst_idx_) {
            throw std::invalid_argument("Source and destination must be different");
        }
    }

    // Constructor with coordinates
    PointToPointTask(std::shared_ptr<Mesh2DTopology> mesh,
                     const SimulationConfig& config,
                     size_t src_row, size_t src_col,
                     size_t dst_row, size_t dst_col,
                     uint64_t data_size_bits)
        : Task(mesh, config),
          data_size_bits_(data_size_bits) {
        src_idx_ = mesh_->coordToIdx(src_row, src_col);
        dst_idx_ = mesh_->coordToIdx(dst_row, dst_col);
        if (src_idx_ == dst_idx_) {
            throw std::invalid_argument("Source and destination must be different");
        }
    }

    std::string getName() const override {
        return "PointToPoint";
    }

    size_t getSourceIdx() const { return src_idx_; }
    size_t getDestinationIdx() const { return dst_idx_; }

    std::pair<size_t, size_t> getSourceCoord() const {
        return mesh_->idxToCoord(src_idx_);
    }

    std::pair<size_t, size_t> getDestinationCoord() const {
        return mesh_->idxToCoord(dst_idx_);
    }

    size_t getHopCount() const {
        return mesh_->getManhattanDistanceByIdx(src_idx_, dst_idx_);
    }

    // Calculate total number of events (one per hop)
    size_t getEventCount() const override {
        return getHopCount();
    }

    std::vector<Event> generateEvents(EventId start_event_id) override {
        std::vector<Event> events;

        auto path = mesh_->route(src_idx_, dst_idx_);
        if (path.empty()) return events;

        events.reserve(path.size());
        EventId current_id = start_event_id;

        for (size_t hop = 0; hop < path.size(); ++hop) {
            CommunicationEvent comm;
            comm.setId(current_id)
                .setLocation(path[hop])
                .setStartTime(0)
                .setOrder(static_cast<uint32_t>(hop))
                .setWorkload(data_size_bits_, config_)
                .setCommInfo(src_idx_, dst_idx_, "P2P");

            // Chain dependencies: each hop depends on previous
            if (hop > 0) {
                comm.addDependency(current_id - 1);
            }

            // Issue next hop
            if (hop + 1 < path.size()) {
                comm.addIssue(current_id + 1);
            }

            events.push_back(comm);
            current_id++;
        }

        first_event_id_ = start_event_id;
        last_event_id_ = current_id - 1;

        return events;
    }

    // Get first event ID (first hop)
    EventId getFirstEventId() const {
        return first_event_id_;
    }

    // Get last event ID (last hop, arrives at destination)
    EventId getLastEventId() const {
        return last_event_id_;
    }

    // Get the path (list of link IDs)
    std::vector<ComponentId> getPath() const {
        return mesh_->route(src_idx_, dst_idx_);
    }

private:
    size_t src_idx_;
    size_t dst_idx_;
    uint64_t data_size_bits_;

    EventId first_event_id_ = static_cast<EventId>(-1);
    EventId last_event_id_ = static_cast<EventId>(-1);
};

// Batch of multiple point-to-point communications
// Useful for creating multiple independent transfers that can run in parallel
class PointToPointBatchTask : public Task {
public:
    struct Transfer {
        size_t src_idx;
        size_t dst_idx;
        uint64_t data_size_bits;
    };

    // Constructor
    // mesh: the mesh topology
    // config: simulation configuration
    // transfers: list of point-to-point transfers to create
    PointToPointBatchTask(std::shared_ptr<Mesh2DTopology> mesh,
                          const SimulationConfig& config,
                          const std::vector<Transfer>& transfers)
        : Task(mesh, config), transfers_(transfers) {
        // Validate transfers
        for (const auto& t : transfers_) {
            if (t.src_idx == t.dst_idx) {
                throw std::invalid_argument("Source and destination must be different");
            }
        }
    }

    std::string getName() const override {
        return "PointToPointBatch";
    }

    size_t getTransferCount() const { return transfers_.size(); }
    const std::vector<Transfer>& getTransfers() const { return transfers_; }

    size_t getEventCount() const override {
        size_t total = 0;
        for (const auto& t : transfers_) {
            total += mesh_->getManhattanDistanceByIdx(t.src_idx, t.dst_idx);
        }
        return total;
    }

    std::vector<Event> generateEvents(EventId start_event_id) override {
        std::vector<Event> events;
        first_events_.clear();
        last_events_.clear();

        events.reserve(getEventCount());
        EventId current_id = start_event_id;

        for (size_t i = 0; i < transfers_.size(); ++i) {
            const auto& t = transfers_[i];
            auto path = mesh_->route(t.src_idx, t.dst_idx);

            if (path.empty()) continue;

            EventId first_id = current_id;

            for (size_t hop = 0; hop < path.size(); ++hop) {
                CommunicationEvent comm;
                comm.setId(current_id)
                    .setLocation(path[hop])
                    .setStartTime(0)
                    .setOrder(static_cast<uint32_t>(hop))
                    .setWorkload(t.data_size_bits, config_)
                    .setCommInfo(t.src_idx, t.dst_idx, "P2P_Batch");

                if (hop > 0) {
                    comm.addDependency(current_id - 1);
                }

                if (hop + 1 < path.size()) {
                    comm.addIssue(current_id + 1);
                }

                events.push_back(comm);
                current_id++;
            }

            first_events_[i] = first_id;
            last_events_[i] = current_id - 1;
        }

        return events;
    }

    // Get first event ID for a specific transfer (by index)
    EventId getFirstEventId(size_t transfer_idx) const {
        auto it = first_events_.find(transfer_idx);
        return (it != first_events_.end()) ? it->second : static_cast<EventId>(-1);
    }

    // Get last event ID for a specific transfer (by index)
    EventId getLastEventId(size_t transfer_idx) const {
        auto it = last_events_.find(transfer_idx);
        return (it != last_events_.end()) ? it->second : static_cast<EventId>(-1);
    }

    const std::map<size_t, EventId>& getFirstEvents() const { return first_events_; }
    const std::map<size_t, EventId>& getLastEvents() const { return last_events_; }

private:
    std::vector<Transfer> transfers_;
    std::map<size_t, EventId> first_events_;  // transfer_idx -> first event ID
    std::map<size_t, EventId> last_events_;   // transfer_idx -> last event ID
};

} // namespace meshsim
