#pragma once

#include <string>

namespace meshsim {

/**
 * MeshSim Trace File Format (.trace)
 *
 * A simple text-based format for defining simulation events.
 * Each line represents one event with space-separated fields.
 *
 * ============================================================
 * FORMAT
 * ============================================================
 *
 * Generic Compute Events (type 1):
 *   <type> <id> <location> <start_time> <cycles> <dependencies> [order] [released_bits] [stored_bits] [release_mem] [store_mem]
 *
 * Wait Events (type 2):
 *   <type> <id> <location> <start_time> <cycles> <dependencies> [order] [released_bits] [stored_bits] [release_mem] [store_mem]
 *
 * Multicast Macro Events (type 3, mesh2d only):
 *   <type> <first_id> <src_card> <start_time> <workload> <dependencies> [order] [bypass_id] [released_bits] [stored_bits] <dst1,dst2,...>
 *
 * Communication Events (type 0):
 *   <type> <id> <location> <start_time> <workload> <dependencies> [order] [bypass_id] [released_bits] [stored_bits]
 *
 * ============================================================
 * REQUIRED FIELDS (must be specified)
 * ============================================================
 *
 *   type         - Event type:
 *                    0 = CommunicationEvent
 *                    1 = generic compute duration
 *                    2 = wait duration (no compute work; same layout as type 1)
 *                    3 = multicast macro; expands to per-link communication events
 *   id           - Unique event ID (non-negative integer)
 *   location     - Component ID where event executes
 *                    - For generic compute: ComputeResource ID
 *                    - For communication: Link ID
 *                    - For multicast macro: source card ID
 *   start_time   - Earliest start time (ns)
 *   workload     - For communication and multicast: bits to transfer
 *                  For compute and wait: cycles/ns duration
 *   dependencies - Comma-separated event IDs, or "-" for none
 *
 * ============================================================
 * OPTIONAL FIELDS
 * ============================================================
 *
 * For ALL Events:
 *   order        - Scheduling priority, lower = higher priority (default: 0)
 *
 * For Compute Events (memory tracking):
 *   released_bits - Memory to free on default/explicit memory node (bits) (default: 0)
 *   stored_bits   - Memory to allocate on default/explicit memory node (bits) (default: 0)
 *   release_mem   - Optional memory node override for release
 *   store_mem     - Optional memory node override for store
 *
 * For Communication Events:
 *   bypass_id     - Bypass group ID (default: 0, disabled)
 *   released_bits - Memory to free on source memory node (bits) (default: 0)
 *   stored_bits   - Memory to allocate on destination memory node (bits) (default: 0)
 *
 * ============================================================
 * MEMORY TRACKING FOR COMMUNICATION EVENTS
 * ============================================================
 *
 * src_card and dst_card are AUTO-POPULATED from link endpoints:
 *   - Links have fixed src_card and dst_card set at creation time
 *   - When a communication event completes, memory is:
 *     - Released from link src_card's default memory node (released_bits)
 *     - Allocated on link dst_card's default memory node (stored_bits)
 *   - You do NOT need to specify src_card/dst_card in the trace!
 *
 * Example (link 16 connects card 0 -> card 1):
 *   # Transfer with memory tracking (auto-populated endpoints)
 *   0 1 16 0 8192 0 0 0 8192 8192
 *   # Result: Card 0 releases 8192 bits, Card 1 stores 8192 bits
 *
 * ============================================================
 * TOPOLOGY-SPECIFIC COMPONENT IDS
 * ============================================================
 *
 * Default topology:
 *   - Cards: 0, 1, 2, ... (num_cards - 1)
 *   - Links: num_cards, num_cards + 1, ... (num_cards + num_links - 1)
 *   - Compute resources: after links
 *   - Memory nodes: after compute resources
 *   - Example (4 cards, 4 links): Cards 0-3, Links 4-7
 *
 * Mesh2D topology (rows x cols):
 *   - Cards: 0 to (rows * cols - 1), row-major order
 *   - Links: (rows * cols) to end, bidirectional between neighbors
 *   - Compute resources: after links
 *   - Memory nodes: after compute resources
 *   - Example (4x4 mesh): Cards 0-15, Links 16-63
 *
 * ============================================================
 * EXAMPLES
 * ============================================================
 *
 *   # Generic compute on compute resource 64 for 100 cycles
 *   1 10 64 0 100 - 0 8388608 4194304
 *
 *   # Communication without memory tracking
 *   0 1 16 0 8192 0
 *
 *   # Communication with memory tracking
 *   0 2 16 0 8192 0 0 0 8192 8192
 *
 *   # Bypass (parallel transfers)
 *   0 20 16 0 8192 - 0 1 8192 8192
 *   0 21 18 0 8192 20 0 1 8192 8192
 *
 *   # Multicast macro: source card 0 to destination cards 3, 12, and 15
 *   3 30 0 0 8192 - 0 1 8192 8192 3,12,15
 *
 * ============================================================
 * NOTES
 * ============================================================
 *
 *   - Lines starting with '#' are comments
 *   - Empty lines are ignored
 *   - The parser automatically builds issue_set from dependencies
 *   - Event IDs must be unique
 *   - Events are scheduled by order first (lower = higher priority),
 *     then by start_time for tie-breaking
 *   - Memory updates happen when events complete:
 *     - Compute: attached memory node used_bits = used_bits - released + stored
 *     - Communication: link endpoint memory nodes release/store
 */

// Event type codes
enum class TraceEventType : int {
    COMMUNICATION = 0,
    COMPUTE = 1,
    WAIT = 2,
    MULTICAST = 3
};

// Convert trace event type to string
inline std::string traceEventTypeToString(TraceEventType type) {
    switch (type) {
        case TraceEventType::COMMUNICATION: return "COMM";
        case TraceEventType::COMPUTE: return "COMPUTE";
        case TraceEventType::WAIT: return "WAIT";
        case TraceEventType::MULTICAST: return "MULTICAST";
    }
    return "UNKNOWN";
}

// True for types whose payload layout matches the generic compute one
// (type 1 + type 2). Use this when you want to share parser code between
// compute and wait events; their fields are identical.
inline bool isComputationType(TraceEventType type) {
    return type == TraceEventType::COMPUTE || type == TraceEventType::WAIT;
}

// Check if event type is communication
inline bool isCommunicationType(TraceEventType type) {
    return type == TraceEventType::COMMUNICATION;
}

} // namespace meshsim
