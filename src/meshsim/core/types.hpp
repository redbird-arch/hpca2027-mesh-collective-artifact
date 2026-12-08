#pragma once

#include <cstdint>
#include <string>

namespace meshsim {

// Time unit (can represent cycles, nanoseconds, etc.)
using Time = uint64_t;
using EventId = uint64_t;
using ComponentId = uint64_t;
using TensorId = uint64_t;

// Component types
enum class ComponentType {
    CARD,
    LINK,
    COMPUTE_RESOURCE,
    MEMORY_NODE
};

inline std::string componentTypeToString(ComponentType type) {
    switch (type) {
        case ComponentType::CARD: return "CARD";
        case ComponentType::LINK: return "LINK";
        case ComponentType::COMPUTE_RESOURCE: return "COMPUTE_RESOURCE";
        case ComponentType::MEMORY_NODE: return "MEMORY_NODE";
        default: return "UNKNOWN";
    }
}

enum class EventKind {
    COMPUTE,
    COMMUNICATION,
    WAIT
};

inline std::string eventKindToString(EventKind kind) {
    switch (kind) {
        case EventKind::COMPUTE: return "COMPUTE";
        case EventKind::COMMUNICATION: return "COMMUNICATION";
        case EventKind::WAIT: return "WAIT";
        default: return "UNKNOWN";
    }
}

// Constants
constexpr Time TIME_MAX = UINT64_MAX;
constexpr EventId INVALID_EVENT_ID = UINT64_MAX;
constexpr ComponentId INVALID_COMPONENT_ID = UINT64_MAX;
constexpr TensorId INVALID_TENSOR_ID = UINT64_MAX;

} // namespace meshsim
