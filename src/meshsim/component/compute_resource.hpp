#pragma once

#include "component.hpp"

namespace meshsim {

// Generic local compute executor attached to a card position.
// Frontends decide whether a workload came from tensor, vector, or another
// operation before emitting a generic compute event for this resource.
class ComputeResource : public Component {
public:
    explicit ComputeResource(ComponentId id,
                             ComponentId attached_card = INVALID_COMPONENT_ID,
                             ComponentId memory_node = INVALID_COMPONENT_ID,
                             int slot = 0)
        : Component(id, ComponentType::COMPUTE_RESOURCE),
          attached_card_(attached_card),
          memory_node_(memory_node),
          slot_(slot) {}

    ComponentId getAttachedCard() const { return attached_card_; }
    void setAttachedCard(ComponentId card) { attached_card_ = card; }

    ComponentId getMemoryNode() const { return memory_node_; }
    void setMemoryNode(ComponentId memory_node) { memory_node_ = memory_node; }

    int getSlot() const { return slot_; }
    void setSlot(int slot) { slot_ = slot; }

private:
    ComponentId attached_card_;
    ComponentId memory_node_;
    int slot_;
};

} // namespace meshsim
