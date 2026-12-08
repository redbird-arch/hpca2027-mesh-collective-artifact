#pragma once

#include "component.hpp"
#include <atomic>
#include <iostream>
#include <mutex>
#include <vector>

namespace meshsim {

// Record of memory capacity state at a point in simulation time.
struct MemoryCapacityRecord {
    Time time;
    EventId event_id;
    int64_t current_usage;
    int64_t peak_usage;
    EventKind kind = EventKind::COMPUTE;   // kind of the originating event
};

// Default memory-node capacity: 64 GB = 64 * 1024 * 1024 * 1024 * 8 bits.
constexpr uint64_t DEFAULT_MEMORY_NODE_CAPACITY_BITS = 64ULL * 1024 * 1024 * 1024 * 8;

// MemoryNode is a capacity/accounting resource, not a timed memory engine.
// release_bits/store_bits on compute and communication events update this
// ledger when the event completes.
class MemoryNode : public Component {
public:
    explicit MemoryNode(ComponentId id,
                        ComponentId attached_card = INVALID_COMPONENT_ID,
                        int slot = 0)
        : Component(id, ComponentType::MEMORY_NODE),
          attached_card_(attached_card),
          slot_(slot),
          capacity_bits_(DEFAULT_MEMORY_NODE_CAPACITY_BITS),
          used_bits_(0) {}

    MemoryNode(ComponentId id, ComponentId attached_card, uint64_t capacity_bits, int slot = 0)
        : Component(id, ComponentType::MEMORY_NODE),
          attached_card_(attached_card),
          slot_(slot),
          capacity_bits_(capacity_bits),
          used_bits_(0) {}

    ComponentId getAttachedCard() const { return attached_card_; }
    void setAttachedCard(ComponentId card) { attached_card_ = card; }

    int getSlot() const { return slot_; }
    void setSlot(int slot) { slot_ = slot; }

    void setCapacity(uint64_t bits) {
        capacity_bits_ = bits;
    }

    void setCapacityGB(double gb) {
        capacity_bits_ = static_cast<uint64_t>(gb * 1024 * 1024 * 1024 * 8);
    }

    uint64_t getCapacity() const {
        return capacity_bits_;
    }

    double getCapacityGB() const {
        return static_cast<double>(capacity_bits_) / (1024.0 * 1024 * 1024 * 8);
    }

    uint64_t getUsedBits() const {
        return used_bits_.load(std::memory_order_acquire);
    }

    uint64_t getAvailableBits() const {
        uint64_t used = used_bits_.load(std::memory_order_acquire);
        return (used < capacity_bits_) ? (capacity_bits_ - used) : 0;
    }

    double getUtilization() const {
        return static_cast<double>(used_bits_.load(std::memory_order_acquire)) /
               static_cast<double>(capacity_bits_);
    }

    bool allocate(uint64_t bits, Time time = 0, EventId event_id = 0,
                  EventKind kind = EventKind::COMPUTE) {
        if (bits == 0) {
            return true;
        }

        uint64_t new_used = used_bits_.fetch_add(bits, std::memory_order_acq_rel) + bits;
        bool overflow = false;
        if (new_used > capacity_bits_) {
            std::cerr << "[Warning] MemoryNode " << getId()
                      << " memory overflow at time " << time
                      << ": used=" << new_used << " bits ("
                      << (static_cast<double>(new_used) / (1024.0 * 1024 * 1024 * 8))
                      << " GB), capacity=" << capacity_bits_ << " bits ("
                      << getCapacityGB() << " GB)\n";
            overflow = true;
        }

        logCapacityChange(time, event_id, static_cast<int64_t>(new_used), kind);
        return !overflow;
    }

    void release(uint64_t bits, Time time = 0, EventId event_id = 0,
                 EventKind kind = EventKind::COMPUTE) {
        if (bits == 0) {
            return;
        }

        uint64_t current = used_bits_.load(std::memory_order_acquire);
        int64_t new_used;
        if (bits > current) {
            std::cerr << "[Warning] MemoryNode " << getId()
                      << " releasing more memory than used at time " << time
                      << ": releasing=" << bits << ", used=" << current << "\n";
            used_bits_.store(0, std::memory_order_release);
            new_used = 0;
        } else {
            used_bits_.fetch_sub(bits, std::memory_order_acq_rel);
            new_used = static_cast<int64_t>(current - bits);
        }

        logCapacityChange(time, event_id, new_used, kind);
    }

    bool updateMemory(uint64_t released_bits,
                      uint64_t stored_bits,
                      Time time = 0,
                      EventId event_id = 0,
                      EventKind kind = EventKind::COMPUTE) {
        release(released_bits, time, event_id, kind);
        return allocate(stored_bits, time, event_id, kind);
    }

    void setUsedBits(uint64_t bits) {
        used_bits_.store(bits, std::memory_order_release);
    }

    void resetMemory() {
        used_bits_.store(0, std::memory_order_release);
    }

    void reset() override {
        Component::reset();
        resetMemory();
        clearCapacityLog();
    }

    bool preAllocate(uint64_t bits) {
        return allocate(bits, 0);
    }

    std::vector<MemoryCapacityRecord> getCapacityLog() const {
        std::lock_guard<std::mutex> lock(capacity_log_mutex_);
        return capacity_log_;
    }

    void clearCapacityLog() {
        std::lock_guard<std::mutex> lock(capacity_log_mutex_);
        capacity_log_.clear();
        peak_usage_ = 0;
    }

private:
    ComponentId attached_card_;
    int slot_;
    uint64_t capacity_bits_;
    std::atomic<uint64_t> used_bits_;

    std::vector<MemoryCapacityRecord> capacity_log_;
    mutable std::mutex capacity_log_mutex_;
    int64_t peak_usage_{0};

    void logCapacityChange(Time time, EventId event_id, int64_t current_usage,
                           EventKind kind) {
        std::lock_guard<std::mutex> lock(capacity_log_mutex_);
        if (current_usage > peak_usage_) {
            peak_usage_ = current_usage;
        }
        capacity_log_.push_back({time, event_id, current_usage, peak_usage_, kind});
    }
};

} // namespace meshsim
