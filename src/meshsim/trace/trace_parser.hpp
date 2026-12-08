#pragma once

#include "trace_format.hpp"
#include "../event/workload_event.hpp"
#include "../core/config_parser.hpp"
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <stdexcept>
#include <algorithm>
#include <deque>
#include <map>
#include <set>

namespace meshsim {

/**
 * TaskTrace - Represents a single task within a trace file
 */
struct TaskTrace {
    std::string name;
    std::vector<Event> events;
};

/**
 * TraceParser - Parses trace files and generates events for simulation
 *
 * Usage:
 *   TraceParser parser(config);
 *   auto events = parser.parse("input/example.trace");
 *   size_t num_cards = parser.getRequiredCards();
 *   size_t num_links = parser.getRequiredLinks();
 *
 * Multi-task usage:
 *   auto tasks = parser.parseMultiTask("input/multi.trace");
 *   for (auto& task : tasks) { ... }
 */
class TraceParser {
public:
    explicit TraceParser(const SimulationConfig& config)
        : config_(config), max_card_id_(0), max_link_id_(0) {}

    /**
     * Parse a trace file and return events
     * @param filepath Path to the trace file
     * @return Vector of events ready for simulation
     */
    std::vector<Event> parse(const std::string& filepath) {
        std::ifstream file(filepath);
        if (!file.is_open()) {
            throw std::runtime_error("Failed to open trace file: " + filepath);
        }

        events_.clear();
        event_map_.clear();
        completion_aliases_.clear();
        max_card_id_ = 0;
        max_link_id_ = 0;
        card_ids_.clear();
        link_ids_.clear();

        std::string line;
        size_t line_num = 0;

        while (std::getline(file, line)) {
            ++line_num;

            // Skip empty lines and comments
            line = trim(line);
            if (line.empty() || line[0] == '#') {
                continue;
            }

            parseLine(line, line_num);
        }

        // Build issue_set from dependencies
        buildIssueSets();

        return events_;
    }

    /**
     * Parse a trace file with multiple tasks separated by @task directives
     * @param filepath Path to the trace file
     * @param default_name Default task name if no @task directive found
     * @return Vector of TaskTrace, each containing task name and events
     */
    std::vector<TaskTrace> parseMultiTask(const std::string& filepath,
                                          const std::string& default_name = "") {
        std::ifstream file(filepath);
        if (!file.is_open()) {
            throw std::runtime_error("Failed to open trace file: " + filepath);
        }

        std::vector<TaskTrace> tasks;
        TaskTrace current_task;
        current_task.name = default_name;

        // Reset state
        events_.clear();
        event_map_.clear();
        completion_aliases_.clear();
        max_card_id_ = 0;
        max_link_id_ = 0;
        card_ids_.clear();
        link_ids_.clear();

        std::string line;
        size_t line_num = 0;

        while (std::getline(file, line)) {
            ++line_num;

            line = trim(line);
            if (line.empty() || line[0] == '#') {
                continue;
            }

            // Check for @task directive
            if (line.rfind("@task", 0) == 0) {
                // Save current task if it has events
                if (!current_task.events.empty()) {
                    buildIssueSetsForTask(current_task.events);
                    tasks.push_back(std::move(current_task));
                }

                // Start new task
                current_task = TaskTrace();
                current_task.name = trim(line.substr(5));
                if (current_task.name.empty()) {
                    current_task.name = "task" + std::to_string(tasks.size() + 1);
                }

                // Reset per-task state
                events_.clear();
                event_map_.clear();
                completion_aliases_.clear();
                continue;
            }

            // Parse event line
            parseLineToTask(line, line_num, current_task.events);
        }

        // Save final task
        if (!current_task.events.empty()) {
            buildIssueSetsForTask(current_task.events);
            tasks.push_back(std::move(current_task));
        }

        return tasks;
    }

    /**
     * Get the number of cards required (max card ID + 1)
     */
    size_t getRequiredCards() const {
        return card_ids_.empty() ? 0 : max_card_id_ + 1;
    }

    /**
     * Get the number of links required (max link ID + 1)
     */
    size_t getRequiredLinks() const {
        return link_ids_.empty() ? 0 : max_link_id_ + 1;
    }

    /**
     * Get all card IDs used in the trace
     */
    const std::unordered_set<ComponentId>& getCardIds() const {
        return card_ids_;
    }

    /**
     * Get all link IDs used in the trace
     */
    const std::unordered_set<ComponentId>& getLinkIds() const {
        return link_ids_;
    }

private:
    const SimulationConfig& config_;
    std::vector<Event> events_;
    std::unordered_map<EventId, size_t> event_map_;  // event_id -> index in events_
    std::unordered_map<EventId, std::vector<EventId>> completion_aliases_;
    size_t max_card_id_;
    size_t max_link_id_;
    std::unordered_set<ComponentId> card_ids_;
    std::unordered_set<ComponentId> link_ids_;

    // Trim whitespace from string
    static std::string trim(const std::string& str) {
        size_t start = str.find_first_not_of(" \t\r\n");
        if (start == std::string::npos) return "";
        size_t end = str.find_last_not_of(" \t\r\n");
        return str.substr(start, end - start + 1);
    }

    // Parse comma-separated IDs or "-" for none
    static std::vector<EventId> parseIdList(const std::string& str) {
        std::vector<EventId> ids;
        if (str == "-" || str.empty()) {
            return ids;
        }

        std::stringstream ss(str);
        std::string token;
        while (std::getline(ss, token, ',')) {
            token = trim(token);
            if (!token.empty()) {
                ids.push_back(static_cast<EventId>(std::stoull(token)));
            }
        }
        return ids;
    }

    std::vector<EventId> expandDependencyAliases(const std::vector<EventId>& ids) const {
        std::vector<EventId> expanded;
        for (EventId id : ids) {
            auto alias_it = completion_aliases_.find(id);
            if (alias_it == completion_aliases_.end()) {
                if (std::find(expanded.begin(), expanded.end(), id) == expanded.end()) {
                    expanded.push_back(id);
                }
                continue;
            }
            for (EventId aliased_id : alias_it->second) {
                if (std::find(expanded.begin(), expanded.end(), aliased_id) == expanded.end()) {
                    expanded.push_back(aliased_id);
                }
            }
        }
        return expanded;
    }

    // Parse a single line
    void parseLine(const std::string& line, size_t line_num) {
        std::stringstream ss(line);

        int type_int;
        EventId id;
        ComponentId location;
        Time start_time;
        uint64_t workload;
        std::string deps_str;
        uint32_t order = 0;

        // Parse required fields
        if (!(ss >> type_int >> id >> location >> start_time >> workload >> deps_str)) {
            throw std::runtime_error("Invalid trace format at line " + std::to_string(line_num) +
                                     ": expected 'type id location start_time workload dependencies'");
        }

        // Parse optional order
        ss >> order;

        // Validate event type
        if (type_int < 0 || type_int > 3) {
            throw std::runtime_error("Invalid event type at line " + std::to_string(line_num) +
                                     ": expected 0 (COMM), 1 (COMPUTE), 2 (WAIT), or 3 (MULTICAST)");
        }

        TraceEventType type = static_cast<TraceEventType>(type_int);
        std::vector<EventId> dependencies = expandDependencyAliases(parseIdList(deps_str));

        // Check for duplicate event ID
        if (event_map_.find(id) != event_map_.end()) {
            throw std::runtime_error("Duplicate event ID at line " + std::to_string(line_num) +
                                     ": " + std::to_string(id));
        }

        // Create event based on type
        if (type == TraceEventType::MULTICAST) {
            parseMulticastPayload(ss, id, location, start_time, workload,
                                  dependencies, order, line_num, events_);
        } else if (isComputationType(type)) {
            // Generic compute (type 1) and Wait (type 2) share the same field
            // layout. They differ only in the EventKind tag we attach.
            uint64_t released_bits = 0;
            uint64_t stored_bits = 0;
            ComponentId release_mem = INVALID_COMPONENT_ID;
            ComponentId store_mem = INVALID_COMPONENT_ID;
            ss >> released_bits >> stored_bits >> release_mem >> store_mem;

            GenericComputeEvent event;
            event.setId(id)
                 .setLocation(location)
                 .setStartTime(start_time)
                 .setOrder(order)
                 .setCycles(workload)
                 .setMemoryDelta(released_bits, stored_bits)
                 .setReleaseMemoryNode(release_mem)
                 .setStoreMemoryNode(store_mem);
            event.kind = (type == TraceEventType::WAIT)
                         ? EventKind::WAIT
                         : EventKind::COMPUTE;

            for (EventId dep : dependencies) {
                event.addDependency(dep);
            }

            event_map_[id] = events_.size();
            events_.push_back(event);
        } else {
            // Communication event format:
            // <type> <id> <location> <start_time> <workload> <deps> [order] [bypass_id] [released_bits] [stored_bits]
            // Note: src_card/dst_card are auto-populated from link endpoints at runtime
            uint64_t bypass_id = 0;
            uint64_t released_bits = 0;
            uint64_t stored_bits = 0;

            ss >> bypass_id >> released_bits >> stored_bits;

            CommunicationEvent event;
            event.setId(id)
                 .setLocation(location)
                 .setStartTime(start_time)
                 .setOrder(order)
                 .setWorkload(workload, config_)
                 .setBypassId(bypass_id)
                 .setMemoryDelta(released_bits, stored_bits);

            for (EventId dep : dependencies) {
                event.addDependency(dep);
            }

            // Track link ID
            link_ids_.insert(location);
            max_link_id_ = std::max(max_link_id_, static_cast<size_t>(location));

            event_map_[id] = events_.size();
            events_.push_back(event);
        }
    }

    // Parse a single line and add to task events
    void parseLineToTask(const std::string& line, size_t line_num,
                         std::vector<Event>& task_events) {
        std::stringstream ss(line);

        int type_int;
        EventId id;
        ComponentId location;
        Time start_time;
        uint64_t workload;
        std::string deps_str;
        uint32_t order = 0;

        if (!(ss >> type_int >> id >> location >> start_time >> workload >> deps_str)) {
            throw std::runtime_error("Invalid trace format at line " + std::to_string(line_num));
        }

        ss >> order;

        if (type_int < 0 || type_int > 3) {
            throw std::runtime_error("Invalid event type at line " + std::to_string(line_num) +
                                     ": expected 0 (COMM), 1 (COMPUTE), 2 (WAIT), or 3 (MULTICAST)");
        }

        TraceEventType type = static_cast<TraceEventType>(type_int);
        std::vector<EventId> dependencies = expandDependencyAliases(parseIdList(deps_str));

        // Check for duplicate event ID within this task
        if (event_map_.find(id) != event_map_.end()) {
            throw std::runtime_error("Duplicate event ID at line " + std::to_string(line_num));
        }

        if (type == TraceEventType::MULTICAST) {
            parseMulticastPayload(ss, id, location, start_time, workload,
                                  dependencies, order, line_num, task_events);
        } else if (isComputationType(type)) {
            uint64_t released_bits = 0, stored_bits = 0;
            ComponentId release_mem = INVALID_COMPONENT_ID;
            ComponentId store_mem = INVALID_COMPONENT_ID;
            ss >> released_bits >> stored_bits >> release_mem >> store_mem;

            GenericComputeEvent event;
            event.setId(id)
                 .setLocation(location)
                 .setStartTime(start_time)
                 .setOrder(order)
                 .setCycles(workload)
                 .setMemoryDelta(released_bits, stored_bits)
                 .setReleaseMemoryNode(release_mem)
                 .setStoreMemoryNode(store_mem);
            event.kind = (type == TraceEventType::WAIT)
                         ? EventKind::WAIT
                         : EventKind::COMPUTE;

            for (EventId dep : dependencies) {
                event.addDependency(dep);
            }

            event_map_[id] = task_events.size();
            task_events.push_back(event);
        } else {
            uint64_t bypass_id = 0, released_bits = 0, stored_bits = 0;
            ss >> bypass_id >> released_bits >> stored_bits;

            CommunicationEvent event;
            event.setId(id)
                 .setLocation(location)
                 .setStartTime(start_time)
                 .setOrder(order)
                 .setWorkload(workload, config_)
                 .setBypassId(bypass_id)
                 .setMemoryDelta(released_bits, stored_bits);

            for (EventId dep : dependencies) {
                event.addDependency(dep);
            }

            link_ids_.insert(location);
            max_link_id_ = std::max(max_link_id_, static_cast<size_t>(location));

            event_map_[id] = task_events.size();
            task_events.push_back(event);
        }
    }

    void parseMulticastPayload(std::stringstream& ss,
                               EventId first_id,
                               ComponentId src_card,
                               Time start_time,
                               uint64_t workload,
                               const std::vector<EventId>& dependencies,
                               uint32_t order,
                               size_t line_num,
                               std::vector<Event>& target_events) {
        uint64_t bypass_id = 0;
        uint64_t released_bits = 0;
        uint64_t stored_bits = 0;
        std::string dsts_str;
        if (!(ss >> bypass_id >> released_bits >> stored_bits >> dsts_str)) {
            throw std::runtime_error("Invalid multicast trace format at line " +
                                     std::to_string(line_num) +
                                     ": expected bypass_id released_bits stored_bits dsts");
        }

        auto dst_ids = parseIdList(dsts_str);
        if (dst_ids.empty()) {
            throw std::runtime_error("Multicast trace at line " + std::to_string(line_num) +
                                     " has no destinations");
        }
        if (config_.topology != "mesh2d") {
            throw std::runtime_error("Multicast trace macro at line " +
                                     std::to_string(line_num) +
                                     " requires topology=mesh2d");
        }

        std::vector<ComponentId> dst_cards;
        dst_cards.reserve(dst_ids.size());
        for (EventId dst : dst_ids) {
            dst_cards.push_back(static_cast<ComponentId>(dst));
        }

        auto ordered_edges = multicastTreeOrder(src_card, dst_cards, line_num);
        if (ordered_edges.empty()) {
            throw std::runtime_error("Multicast trace at line " + std::to_string(line_num) +
                                     " produced no tree edges");
        }

        for (size_t i = 0; i < ordered_edges.size(); ++i) {
            EventId event_id = first_id + i;
            if (event_map_.find(event_id) != event_map_.end()) {
                throw std::runtime_error("Duplicate event ID at line " +
                                         std::to_string(line_num) + ": " +
                                         std::to_string(event_id));
            }
        }

        std::map<ComponentId, EventId> event_delivering_card;
        std::set<ComponentId> parent_cards;
        for (const auto& edge : ordered_edges) {
            parent_cards.insert(edge.first);
        }

        std::vector<EventId> completion_ids;
        bool release_applied = false;
        for (size_t i = 0; i < ordered_edges.size(); ++i) {
            const auto& edge = ordered_edges[i];
            ComponentId edge_src = edge.first;
            ComponentId edge_dst = edge.second;
            EventId event_id = first_id + i;

            std::vector<EventId> edge_deps;
            if (edge_src == src_card) {
                edge_deps = dependencies;
            } else {
                auto parent_it = event_delivering_card.find(edge_src);
                if (parent_it == event_delivering_card.end()) {
                    throw std::runtime_error("Multicast tree ordering failed at line " +
                                             std::to_string(line_num));
                }
                edge_deps.push_back(parent_it->second);
            }

            uint64_t edge_released = 0;
            if (edge_src == src_card && !release_applied) {
                edge_released = released_bits;
                release_applied = true;
            }

            CommunicationEvent event;
            event.setId(event_id)
                 .setLocation(mesh2dLinkId(edge_src, edge_dst))
                 .setStartTime(start_time)
                 .setOrder(order)
                 .setWorkload(workload, config_)
                 .setBypassId(bypass_id)
                 .setMemoryDelta(edge_released, stored_bits);

            for (EventId dep : edge_deps) {
                event.addDependency(dep);
            }

            link_ids_.insert(event.location);
            max_link_id_ = std::max(max_link_id_, static_cast<size_t>(event.location));
            event_map_[event_id] = target_events.size();
            target_events.push_back(event);
            event_delivering_card[edge_dst] = event_id;

            if (parent_cards.find(edge_dst) == parent_cards.end()) {
                completion_ids.push_back(event_id);
            }
        }

        completion_aliases_[first_id] = completion_ids;
    }

    std::vector<std::pair<ComponentId, ComponentId>> multicastTreeOrder(
        ComponentId src,
        const std::vector<ComponentId>& dsts,
        size_t line_num) const {
        std::vector<std::pair<ComponentId, ComponentId>> edges;
        std::set<std::pair<ComponentId, ComponentId>> seen_edges;
        for (ComponentId dst : dsts) {
            if (dst == src) {
                continue;
            }
            for (const auto& edge : xyPathEdges(src, dst, line_num)) {
                if (seen_edges.insert(edge).second) {
                    edges.push_back(edge);
                }
            }
        }

        std::map<ComponentId, std::vector<ComponentId>> children;
        std::set<ComponentId> seen_child;
        for (const auto& edge : edges) {
            if (!seen_child.insert(edge.second).second) {
                throw std::runtime_error("Multicast tree at line " +
                                         std::to_string(line_num) +
                                         " has multiple parents for card " +
                                         std::to_string(edge.second));
            }
            children[edge.first].push_back(edge.second);
        }

        std::vector<std::pair<ComponentId, ComponentId>> ordered_edges;
        std::deque<ComponentId> queue;
        queue.push_back(src);
        while (!queue.empty()) {
            ComponentId parent = queue.front();
            queue.pop_front();
            auto child_it = children.find(parent);
            if (child_it == children.end()) {
                continue;
            }
            for (ComponentId child : child_it->second) {
                ordered_edges.push_back({parent, child});
                queue.push_back(child);
            }
        }

        if (ordered_edges.size() != edges.size()) {
            throw std::runtime_error("Multicast tree at line " +
                                     std::to_string(line_num) +
                                     " is disconnected or cyclic");
        }
        return ordered_edges;
    }

    std::vector<std::pair<ComponentId, ComponentId>> xyPathEdges(
        ComponentId src,
        ComponentId dst,
        size_t line_num) const {
        requireMeshCard(src, line_num);
        requireMeshCard(dst, line_num);
        std::vector<std::pair<ComponentId, ComponentId>> edges;
        if (src == dst) {
            return edges;
        }

        size_t row = static_cast<size_t>(src) / config_.mesh_cols;
        size_t col = static_cast<size_t>(src) % config_.mesh_cols;
        size_t dst_row = static_cast<size_t>(dst) / config_.mesh_cols;
        size_t dst_col = static_cast<size_t>(dst) % config_.mesh_cols;

        while (col != dst_col) {
            size_t next_col = dst_col > col ? col + 1 : col - 1;
            ComponentId cur = static_cast<ComponentId>(row * config_.mesh_cols + col);
            ComponentId next = static_cast<ComponentId>(row * config_.mesh_cols + next_col);
            edges.push_back({cur, next});
            col = next_col;
        }

        while (row != dst_row) {
            size_t next_row = dst_row > row ? row + 1 : row - 1;
            ComponentId cur = static_cast<ComponentId>(row * config_.mesh_cols + col);
            ComponentId next = static_cast<ComponentId>(next_row * config_.mesh_cols + col);
            edges.push_back({cur, next});
            row = next_row;
        }

        return edges;
    }

    void requireMeshCard(ComponentId card, size_t line_num) const {
        if (card >= config_.mesh_rows * config_.mesh_cols) {
            throw std::runtime_error("Invalid mesh card " + std::to_string(card) +
                                     " at line " + std::to_string(line_num));
        }
    }

    ComponentId mesh2dLinkId(ComponentId src, ComponentId dst) const {
        ComponentId link_id = static_cast<ComponentId>(config_.num_cards);
        for (size_t row = 0; row < config_.mesh_rows; ++row) {
            for (size_t col = 0; col < config_.mesh_cols; ++col) {
                ComponentId here = static_cast<ComponentId>(row * config_.mesh_cols + col);
                if (col + 1 < config_.mesh_cols) {
                    ComponentId east = static_cast<ComponentId>(row * config_.mesh_cols + col + 1);
                    if (here == src && east == dst) {
                        return link_id;
                    }
                    ++link_id;
                    if (east == src && here == dst) {
                        return link_id;
                    }
                    ++link_id;
                }
                if (row + 1 < config_.mesh_rows) {
                    ComponentId south = static_cast<ComponentId>((row + 1) * config_.mesh_cols + col);
                    if (here == src && south == dst) {
                        return link_id;
                    }
                    ++link_id;
                    if (south == src && here == dst) {
                        return link_id;
                    }
                    ++link_id;
                }
            }
        }
        throw std::runtime_error("No mesh2d link for edge " + std::to_string(src) +
                                 " -> " + std::to_string(dst));
    }

    // Build issue_set for task events
    void buildIssueSetsForTask(std::vector<Event>& task_events) {
        // Build local event map for this task
        std::unordered_map<EventId, size_t> local_map;
        for (size_t i = 0; i < task_events.size(); ++i) {
            local_map[task_events[i].event_id] = i;
        }

        for (Event& event : task_events) {
            for (EventId dep_id : event.dependent_set) {
                auto it = local_map.find(dep_id);
                if (it == local_map.end()) {
                    throw std::runtime_error("Unknown dependency ID: " + std::to_string(dep_id) +
                                             " in event " + std::to_string(event.event_id));
                }
                task_events[it->second].addIssue(event.event_id);
            }
        }
    }

    // Build issue_set for each event based on dependencies
    void buildIssueSets() {
        for (Event& event : events_) {
            for (EventId dep_id : event.dependent_set) {
                auto it = event_map_.find(dep_id);
                if (it == event_map_.end()) {
                    throw std::runtime_error("Unknown dependency ID: " + std::to_string(dep_id) +
                                             " in event " + std::to_string(event.event_id));
                }
                events_[it->second].addIssue(event.event_id);
            }
        }
    }
};

} // namespace meshsim
