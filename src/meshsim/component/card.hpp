#pragma once

#include "component.hpp"
#include <iostream>
#include <atomic>
#include <vector>
#include <mutex>

namespace meshsim {

// Record of capacity state at a point in time
struct CapacityRecord {
    Time time;
    EventId event_id;
    int64_t current_usage;  // signed to handle underflow gracefully
    int64_t peak_usage;
};

// Default card capacity: 64 GB = 64 * 1024 * 1024 * 1024 * 8 bits
constexpr uint64_t DEFAULT_CARD_CAPACITY_BITS = 64ULL * 1024 * 1024 * 1024 * 8;

class Card : public Component {
public:
    explicit Card(ComponentId id)
        : Component(id, ComponentType::CARD),
          capacity_bits_(DEFAULT_CARD_CAPACITY_BITS),
          used_bits_(0) {}

    Card(ComponentId id, uint64_t capacity_bits)
        : Component(id, ComponentType::CARD),
          capacity_bits_(capacity_bits),
          used_bits_(0) {}

    // ========== Capacity Management ==========

    /**
     * Set capacity in bits
     */
    void setCapacity(uint64_t bits) {
        capacity_bits_ = bits;
    }

    /**
     * Set capacity in GB (convenience method)
     */
    void setCapacityGB(double gb) {
        capacity_bits_ = static_cast<uint64_t>(gb * 1024 * 1024 * 1024 * 8);
    }

    /**
     * Get capacity in bits
     */
    uint64_t getCapacity() const {
        return capacity_bits_;
    }

    /**
     * Get capacity in GB
     */
    double getCapacityGB() const {
        return static_cast<double>(capacity_bits_) / (1024.0 * 1024 * 1024 * 8);
    }

    // ========== Memory Usage Tracking ==========

    /**
     * Get current used memory in bits
     */
    uint64_t getUsedBits() const {
        return used_bits_.load(std::memory_order_acquire);
    }

    /**
     * Get available memory in bits
     */
    uint64_t getAvailableBits() const {
        uint64_t used = used_bits_.load(std::memory_order_acquire);
        return (used < capacity_bits_) ? (capacity_bits_ - used) : 0;
    }

    /**
     * Get memory utilization ratio (0.0 to 1.0+)
     */
    double getUtilization() const {
        return static_cast<double>(used_bits_.load(std::memory_order_acquire)) /
               static_cast<double>(capacity_bits_);
    }

    /**
     * Allocate memory (add to used_bits)
     * @param bits Amount to allocate
     * @param time Current simulation time (for overflow logging)
     * @param event_id Event that caused this allocation (for logging)
     * @return true if allocation succeeded without overflow
     */
    bool allocate(uint64_t bits, Time time = 0, EventId event_id = 0) {
        uint64_t new_used = used_bits_.fetch_add(bits, std::memory_order_acq_rel) + bits;
        bool overflow = false;
        if (new_used > capacity_bits_) {
            std::cerr << "[Warning] Card " << getId() << " memory overflow at time "
                      << time << ": used=" << new_used << " bits ("
                      << (static_cast<double>(new_used) / (1024.0 * 1024 * 1024 * 8))
                      << " GB), capacity=" << capacity_bits_ << " bits ("
                      << getCapacityGB() << " GB)\n";
            overflow = true;
        }

        // Log capacity change
        logCapacityChange(time, event_id, static_cast<int64_t>(new_used));

        return !overflow;
    }

    /**
     * Release memory (subtract from used_bits)
     * @param bits Amount to release
     * @param time Current simulation time (for logging)
     * @param event_id Event that caused this release (for logging)
     */
    void release(uint64_t bits, Time time = 0, EventId event_id = 0) {
        uint64_t current = used_bits_.load(std::memory_order_acquire);
        int64_t new_used;
        if (bits > current) {
            std::cerr << "[Warning] Card " << getId() << " releasing more memory than used at time "
                      << time << ": releasing=" << bits << ", used=" << current << "\n";
            used_bits_.store(0, std::memory_order_release);
            new_used = 0;
        } else {
            used_bits_.fetch_sub(bits, std::memory_order_acq_rel);
            new_used = static_cast<int64_t>(current - bits);
        }

        // Log capacity change
        logCapacityChange(time, event_id, new_used);
    }

    /**
     * Update memory: release old data and allocate new data
     * @param released_bits Amount to release
     * @param stored_bits Amount to allocate
     * @param time Current simulation time (for overflow logging)
     * @param event_id Event that caused this change (for logging)
     * @return true if no overflow occurred
     */
    bool updateMemory(uint64_t released_bits, uint64_t stored_bits, Time time = 0, EventId event_id = 0) {
        // First release, then allocate to avoid temporary overflow
        release(released_bits, time, event_id);
        return allocate(stored_bits, time, event_id);
    }

    /**
     * Set used memory directly (for initialization)
     */
    void setUsedBits(uint64_t bits) {
        used_bits_.store(bits, std::memory_order_release);
    }

    /**
     * Reset memory usage to zero
     */
    void resetMemory() {
        used_bits_.store(0, std::memory_order_release);
    }

    /**
     * Reset card state for next task
     */
    void reset() override {
        Component::reset();
        resetMemory();
        clearCapacityLog();
    }

    /**
     * Pre-allocate memory (for initial tensor placement)
     * @param bits Amount to pre-allocate
     * @return true if allocation succeeded without overflow
     */
    bool preAllocate(uint64_t bits) {
        return allocate(bits, 0);
    }

    // ========== Capacity Logging ==========

    /**
     * Get the capacity log
     */
    std::vector<CapacityRecord> getCapacityLog() const {
        std::lock_guard<std::mutex> lock(capacity_log_mutex_);
        return capacity_log_;
    }

    /**
     * Clear the capacity log
     */
    void clearCapacityLog() {
        std::lock_guard<std::mutex> lock(capacity_log_mutex_);
        capacity_log_.clear();
        peak_usage_ = 0;
    }

private:
    uint64_t capacity_bits_;
    std::atomic<uint64_t> used_bits_;

    // Capacity logging
    std::vector<CapacityRecord> capacity_log_;
    mutable std::mutex capacity_log_mutex_;
    int64_t peak_usage_{0};

    /**
     * Log a capacity change
     */
    void logCapacityChange(Time time, EventId event_id, int64_t current_usage) {
        std::lock_guard<std::mutex> lock(capacity_log_mutex_);
        if (current_usage > peak_usage_) {
            peak_usage_ = current_usage;
        }
        capacity_log_.push_back({time, event_id, current_usage, peak_usage_});
    }
};

} // namespace meshsim
