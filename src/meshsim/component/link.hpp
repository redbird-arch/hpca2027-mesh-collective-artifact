#pragma once

#include "component.hpp"

namespace meshsim {

class Link : public Component {
public:
    explicit Link(ComponentId id, bool latency_hidden = false)
        : Component(id, ComponentType::LINK),
          latency_hidden_(latency_hidden),
          latency_ready_time_(0),
          src_card_(INVALID_COMPONENT_ID),
          dst_card_(INVALID_COMPONENT_ID) {}

    Link(ComponentId id, ComponentId src_card, ComponentId dst_card, bool latency_hidden = false)
        : Component(id, ComponentType::LINK),
          latency_hidden_(latency_hidden),
          latency_ready_time_(0),
          src_card_(src_card),
          dst_card_(dst_card) {}

    // Override executeEvent to handle latency hiding
    void executeEvent(Event* event) override {
        if (!latency_hidden_ || event->latency == 0) {
            // Standard execution without latency hiding
            Component::executeEvent(event);
            return;
        }

        // Latency hiding execution:
        // - Latency phase can start when:
        //   1. Previous latency phase ended on this link (latency_ready_time_)
        //   2. Dependencies are satisfied (event->start_time) - for multicast across links
        //   The max of these two determines when latency can start
        // - Transfer phase can start when:
        //   1. Current latency phase is done
        //   2. Previous transfer phase is done on this link (local_time_)
        //
        // Key insight: latency_ready_time enables overlap with previous TRANSFER on same link,
        // but event->start_time must still be respected for cross-link dependencies (multicast)

        Time current_local = local_time_.load(std::memory_order_acquire);
        Time current_latency_ready = latency_ready_time_.load(std::memory_order_acquire);
        Time event_start = event->start_time.load(std::memory_order_acquire);

        // Latency phase starts at max(latency_ready_time, event->start_time)
        // - For same-link consecutive events: event_start <= latency_ready_time (latency hiding works)
        // - For multicast from another link: event_start may be > latency_ready_time (respect dependency)
        Time latency_start = std::max(current_latency_ready, event_start);
        Time latency_end = latency_start + event->latency;

        // Transfer phase starts at max(latency_end, local_time)
        // - latency_end already incorporates event_start constraint
        // - local_time ensures we wait for previous transfer on same link
        Time transfer_start = std::max(latency_end, current_local);
        Time transfer_end = transfer_start + event->transfer_time;

        // Record in event
        event->actual_start_time = latency_start;
        event->actual_end_time = transfer_end;

        // Update component state
        latency_ready_time_.store(latency_end, std::memory_order_release);
        local_time_.store(transfer_end, std::memory_order_release);

        // Record execution and release busy flag
        {
            std::lock_guard<std::mutex> lock(log_mutex_);
            execution_log_.push_back({event->event_id, latency_start, transfer_end});
        }
        busy_.store(false, std::memory_order_release);
    }

    bool isLatencyHidden() const { return latency_hidden_; }

    // Override reset to also reset latency_ready_time_
    void reset() override {
        Component::reset();
        latency_ready_time_.store(0, std::memory_order_release);
    }

    // ========== Endpoint Management ==========

    /**
     * Get source card ID (where data comes from)
     */
    ComponentId getSrcCard() const { return src_card_; }

    /**
     * Get destination card ID (where data goes to)
     */
    ComponentId getDstCard() const { return dst_card_; }

    /**
     * Set source card ID
     */
    void setSrcCard(ComponentId src) { src_card_ = src; }

    /**
     * Set destination card ID
     */
    void setDstCard(ComponentId dst) { dst_card_ = dst; }

    /**
     * Set both endpoints at once
     */
    void setEndpoints(ComponentId src, ComponentId dst) {
        src_card_ = src;
        dst_card_ = dst;
    }

    /**
     * Check if endpoints are set
     */
    bool hasEndpoints() const {
        return src_card_ != INVALID_COMPONENT_ID && dst_card_ != INVALID_COMPONENT_ID;
    }

private:
    bool latency_hidden_;
    std::atomic<Time> latency_ready_time_;
    ComponentId src_card_;
    ComponentId dst_card_;
};

} // namespace meshsim
