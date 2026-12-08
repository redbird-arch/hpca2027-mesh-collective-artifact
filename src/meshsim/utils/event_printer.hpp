#pragma once

#include "../event/event.hpp"
#include "../topology/mesh2d.hpp"
#include <vector>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <unordered_set>

namespace meshsim {

// Utility class for printing detailed event information
class EventPrinter {
public:
    // Print event summary to console
    static void printSummary(const std::vector<Event>& events, std::ostream& out = std::cout) {
        out << "=== Event Summary ===\n";
        out << "Total events: " << events.size() << "\n";

        size_t with_deps = 0;
        size_t with_issues = 0;
        size_t total_deps = 0;
        size_t total_issues = 0;

        for (const auto& event : events) {
            if (!event.dependent_set.empty()) {
                with_deps++;
                total_deps += event.dependent_set.size();
            }
            if (!event.issue_set.empty()) {
                with_issues++;
                total_issues += event.issue_set.size();
            }
        }

        out << "Events with dependencies: " << with_deps << "\n";
        out << "Events with issues: " << with_issues << "\n";
        out << "Total dependency edges: " << total_deps << "\n";
        out << "Total issue edges: " << total_issues << "\n\n";
    }

    // Print detailed event information to console
    static void printDetailed(const std::vector<Event>& events, std::ostream& out = std::cout) {
        out << "=== Detailed Event Information ===\n";
        out << std::setw(6) << "ID"
            << std::setw(8) << "Loc"
            << std::setw(8) << "Order"
            << std::setw(12) << "StartTime"
            << std::setw(12) << "ExecTime"
            << std::setw(12) << "ActStart"
            << std::setw(12) << "ActEnd"
            << "  Dependencies -> Issues\n";
        out << std::string(88, '-') << "\n";

        for (const auto& event : events) {
            out << std::setw(6) << event.event_id
                << std::setw(8) << event.location
                << std::setw(8) << event.order
                << std::setw(12) << event.getStartTime()
                << std::setw(12) << event.execution_time
                << std::setw(12) << event.actual_start_time
                << std::setw(12) << event.actual_end_time
                << "  ";

            // Print dependencies
            out << "[";
            for (size_t i = 0; i < event.dependent_set.size(); ++i) {
                out << event.dependent_set[i];
                if (i < event.dependent_set.size() - 1) out << ",";
            }
            out << "] -> [";

            // Print issues
            for (size_t i = 0; i < event.issue_set.size(); ++i) {
                out << event.issue_set[i];
                if (i < event.issue_set.size() - 1) out << ",";
            }
            out << "]\n";
        }
        out << "\n";
    }

    // Export detailed event information to CSV file
    static void exportToCSV(const std::vector<Event>& events, const std::string& filepath) {
        std::ofstream file(filepath);
        if (!file.is_open()) {
            std::cerr << "Failed to open file: " << filepath << "\n";
            return;
        }

        // CSV header
        file << "event_id,event_kind,location,order,start_time,execution_time,actual_start_time,actual_end_time,"
             << "latency,transfer_time,num_dependencies,dependencies,num_issues,issues\n";

        for (const auto& event : events) {
            file << event.event_id << ","
                 << eventKindToString(event.kind) << ","
                 << event.location << ","
                 << event.order << ","
                 << event.getStartTime() << ","
                 << event.execution_time << ","
                 << event.actual_start_time << ","
                 << event.actual_end_time << ","
                 << event.latency << ","
                 << event.transfer_time << ","
                 << event.dependent_set.size() << ",\"";

            // Dependencies as quoted string
            for (size_t i = 0; i < event.dependent_set.size(); ++i) {
                file << event.dependent_set[i];
                if (i < event.dependent_set.size() - 1) file << ";";
            }
            file << "\"," << event.issue_set.size() << ",\"";

            // Issues as quoted string
            for (size_t i = 0; i < event.issue_set.size(); ++i) {
                file << event.issue_set[i];
                if (i < event.issue_set.size() - 1) file << ";";
            }
            file << "\"\n";
        }

        file.close();
        std::cout << "Event details exported to: " << filepath << "\n";
    }

    // Export dependency graph in DOT format (for visualization with Graphviz)
    static void exportToDOT(const std::vector<Event>& events, const std::string& filepath) {
        std::ofstream file(filepath);
        if (!file.is_open()) {
            std::cerr << "Failed to open file: " << filepath << "\n";
            return;
        }

        file << "digraph EventDependencies {\n";
        file << "    rankdir=LR;\n";
        file << "    node [shape=box];\n\n";

        // Define nodes with labels
        for (const auto& event : events) {
            file << "    E" << event.event_id
                 << " [label=\"E" << event.event_id
                 << "\\nLoc:" << event.location
                 << "\\nTime:" << event.execution_time << "\"];\n";
        }
        file << "\n";

        // Define edges (dependencies)
        for (const auto& event : events) {
            for (EventId dep : event.dependent_set) {
                file << "    E" << dep << " -> E" << event.event_id << ";\n";
            }
        }

        file << "}\n";
        file.close();
        std::cout << "Dependency graph exported to: " << filepath << "\n";
        std::cout << "  Visualize with: dot -Tpng " << filepath << " -o graph.png\n";
    }

    // Print event information with mesh topology context
    static void printWithTopology(const std::vector<Event>& events,
                                   std::shared_ptr<Mesh2DTopology> mesh,
                                   std::ostream& out = std::cout) {
        out << "=== Events with Topology Context ===\n";
        out << std::setw(6) << "ID"
            << std::setw(8) << "Loc"
            << std::setw(12) << "LocType"
            << std::setw(12) << "ExecTime"
            << std::setw(12) << "ActStart"
            << std::setw(12) << "ActEnd"
            << "  Deps -> Issues\n";
        out << std::string(90, '-') << "\n";

        auto all_cards = mesh->getAllCards();
        auto all_links = mesh->getAllLinks();

        for (const auto& event : events) {
            out << std::setw(6) << event.event_id
                << std::setw(8) << event.location;

            // Determine if location is card or link
            bool is_card = false;
            for (ComponentId card : all_cards) {
                if (card == event.location) {
                    is_card = true;
                    break;
                }
            }
            out << std::setw(12) << (is_card ? "Card" : "Link");

            out << std::setw(12) << event.execution_time
                << std::setw(12) << event.actual_start_time
                << std::setw(12) << event.actual_end_time
                << "  [";

            for (size_t i = 0; i < event.dependent_set.size(); ++i) {
                out << event.dependent_set[i];
                if (i < event.dependent_set.size() - 1) out << ",";
            }
            out << "] -> [";

            for (size_t i = 0; i < event.issue_set.size(); ++i) {
                out << event.issue_set[i];
                if (i < event.issue_set.size() - 1) out << ",";
            }
            out << "]\n";
        }
        out << "\n";
    }

    // Export all event information to a comprehensive text file
    static void exportDetailedReport(const std::vector<Event>& events,
                                      const std::string& filepath,
                                      const std::string& task_name = "") {
        std::ofstream file(filepath);
        if (!file.is_open()) {
            std::cerr << "Failed to open file: " << filepath << "\n";
            return;
        }

        file << "========================================\n";
        file << "       MeshSim Event Detailed Report\n";
        file << "========================================\n\n";

        if (!task_name.empty()) {
            file << "Task: " << task_name << "\n\n";
        }

        // Summary
        file << "--- Summary ---\n";
        file << "Total events: " << events.size() << "\n";

        size_t with_deps = 0, with_issues = 0;
        size_t total_deps = 0, total_issues = 0;
        Time min_start = UINT64_MAX, max_end = 0;

        for (const auto& event : events) {
            if (!event.dependent_set.empty()) {
                with_deps++;
                total_deps += event.dependent_set.size();
            }
            if (!event.issue_set.empty()) {
                with_issues++;
                total_issues += event.issue_set.size();
            }
            if (event.actual_start_time < min_start) min_start = event.actual_start_time;
            if (event.actual_end_time > max_end) max_end = event.actual_end_time;
        }

        file << "Events with dependencies: " << with_deps << "\n";
        file << "Events with issues: " << with_issues << "\n";
        file << "Total dependency edges: " << total_deps << "\n";
        file << "Total issue edges: " << total_issues << "\n";
        file << "Simulation time range: " << min_start << " - " << max_end << " ns\n";
        file << "Total simulation time: " << (max_end - min_start) << " ns\n\n";

        // Detailed event list
        file << "--- Event Details ---\n\n";

        for (const auto& event : events) {
            file << "Event " << event.event_id << ":\n";
            file << "  Location: " << event.location << "\n";
            file << "  Order: " << event.order << "\n";
            file << "  Start Time (scheduled): " << event.getStartTime() << " ns\n";
            file << "  Execution Time: " << event.execution_time << " ns\n";
            file << "  Actual Start: " << event.actual_start_time << " ns\n";
            file << "  Actual End: " << event.actual_end_time << " ns\n";

            if (event.latency > 0 || event.transfer_time > 0) {
                file << "  Latency: " << event.latency << " ns\n";
                file << "  Transfer Time: " << event.transfer_time << " ns\n";
            }

            // Communication debug info
            if (event.hasCommInfo() || !event.comm_tag.empty()) {
                file << "  Communication Info:\n";
                if (event.comm_src_node != SIZE_MAX) {
                    file << "    Source Node: " << event.comm_src_node << "\n";
                }
                if (event.comm_dst_node != SIZE_MAX) {
                    file << "    Destination Node: " << event.comm_dst_node << "\n";
                }
                if (!event.comm_tag.empty()) {
                    file << "    Task Tag: " << event.comm_tag << "\n";
                }
            }

            file << "  Dependencies (" << event.dependent_set.size() << "): ";
            if (event.dependent_set.empty()) {
                file << "none";
            } else {
                for (size_t i = 0; i < event.dependent_set.size(); ++i) {
                    file << event.dependent_set[i];
                    if (i < event.dependent_set.size() - 1) file << ", ";
                }
            }
            file << "\n";

            file << "  Issues (" << event.issue_set.size() << "): ";
            if (event.issue_set.empty()) {
                file << "none";
            } else {
                for (size_t i = 0; i < event.issue_set.size(); ++i) {
                    file << event.issue_set[i];
                    if (i < event.issue_set.size() - 1) file << ", ";
                }
            }
            file << "\n\n";
        }

        file.close();
        std::cout << "Detailed report exported to: " << filepath << "\n";
    }

    // Export all event information with mesh topology to a comprehensive text file
    static void exportDetailedReport(const std::vector<Event>& events,
                                      const std::string& filepath,
                                      std::shared_ptr<Mesh2DTopology> mesh,
                                      const std::string& task_name = "") {
        std::ofstream file(filepath);
        if (!file.is_open()) {
            std::cerr << "Failed to open file: " << filepath << "\n";
            return;
        }

        file << "========================================\n";
        file << "       MeshSim Event Detailed Report\n";
        file << "========================================\n\n";

        if (!task_name.empty()) {
            file << "Task: " << task_name << "\n\n";
        }

        // Mesh Topology Section
        if (mesh) {
            file << "--- Mesh Topology ---\n";
            file << "Dimensions: " << mesh->getRows() << " x " << mesh->getCols() << "\n";
            file << "Total cards: " << mesh->getNumCards() << "\n";
            file << "Total links: " << mesh->getNumLinks() << "\n\n";

            // Print card layout
            file << "Card Layout (Card IDs):\n";
            for (size_t r = 0; r < mesh->getRows(); ++r) {
                file << "  ";
                for (size_t c = 0; c < mesh->getCols(); ++c) {
                    file << std::setw(4) << mesh->getCard(r, c);
                }
                file << "\n";
            }
            file << "\n";

            // Print horizontal links
            file << "Horizontal Links (EAST direction):\n";
            for (size_t r = 0; r < mesh->getRows(); ++r) {
                file << "  ";
                for (size_t c = 0; c < mesh->getCols() - 1; ++c) {
                    if (mesh->hasLink(r, c, Direction::EAST)) {
                        file << std::setw(4) << mesh->getLink(r, c, Direction::EAST);
                    } else {
                        file << "   -";
                    }
                }
                file << "\n";
            }
            file << "\n";

            // Print vertical links
            file << "Vertical Links (SOUTH direction):\n";
            for (size_t r = 0; r < mesh->getRows() - 1; ++r) {
                file << "  ";
                for (size_t c = 0; c < mesh->getCols(); ++c) {
                    if (mesh->hasLink(r, c, Direction::SOUTH)) {
                        file << std::setw(4) << mesh->getLink(r, c, Direction::SOUTH);
                    } else {
                        file << "   -";
                    }
                }
                file << "\n";
            }
            file << "\n";

            // Print ASCII topology diagram
            file << "Topology Diagram:\n";
            for (size_t r = 0; r < mesh->getRows(); ++r) {
                // Print cards and horizontal links
                file << "  ";
                for (size_t c = 0; c < mesh->getCols(); ++c) {
                    file << "[" << std::setw(2) << mesh->getCard(r, c) << "]";
                    if (c < mesh->getCols() - 1 && mesh->hasLink(r, c, Direction::EAST)) {
                        file << "--" << std::setw(2) << mesh->getLink(r, c, Direction::EAST) << "--";
                    }
                }
                file << "\n";

                // Print vertical links
                if (r < mesh->getRows() - 1) {
                    file << "  ";
                    for (size_t c = 0; c < mesh->getCols(); ++c) {
                        if (mesh->hasLink(r, c, Direction::SOUTH)) {
                            file << " |" << std::setw(2) << mesh->getLink(r, c, Direction::SOUTH) << " ";
                        } else {
                            file << "     ";
                        }
                        if (c < mesh->getCols() - 1) {
                            file << "      ";
                        }
                    }
                    file << "\n";
                }
            }
            file << "\n";
        }

        // Summary
        file << "--- Summary ---\n";
        file << "Total events: " << events.size() << "\n";

        size_t with_deps = 0, with_issues = 0;
        size_t total_deps = 0, total_issues = 0;
        Time min_start = UINT64_MAX, max_end = 0;

        for (const auto& event : events) {
            if (!event.dependent_set.empty()) {
                with_deps++;
                total_deps += event.dependent_set.size();
            }
            if (!event.issue_set.empty()) {
                with_issues++;
                total_issues += event.issue_set.size();
            }
            if (event.actual_start_time < min_start) min_start = event.actual_start_time;
            if (event.actual_end_time > max_end) max_end = event.actual_end_time;
        }

        file << "Events with dependencies: " << with_deps << "\n";
        file << "Events with issues: " << with_issues << "\n";
        file << "Total dependency edges: " << total_deps << "\n";
        file << "Total issue edges: " << total_issues << "\n";
        file << "Simulation time range: " << min_start << " - " << max_end << " ns\n";
        file << "Total simulation time: " << (max_end - min_start) << " ns\n\n";

        // Detailed event list
        file << "--- Event Details ---\n\n";

        auto all_cards = mesh ? mesh->getAllCards() : std::vector<ComponentId>();
        std::unordered_set<ComponentId> compute_resource_set;
        std::unordered_set<ComponentId> memory_node_set;
        if (mesh) {
            const auto& crs = mesh->getAllComputeResources();
            const auto& mns = mesh->getAllMemoryNodes();
            compute_resource_set.insert(crs.begin(), crs.end());
            memory_node_set.insert(mns.begin(), mns.end());
        }

        for (const auto& event : events) {
            file << "Event " << event.event_id << ":\n";
            file << "  Location: " << event.location;

            // Add location context if mesh is available
            if (mesh) {
                bool classified = false;

                // Card?
                for (ComponentId card : all_cards) {
                    if (card == event.location) {
                        auto [row, col] = mesh->getCoordByCard(card);
                        file << " (Card at row=" << row << ", col=" << col << ")";
                        classified = true;
                        break;
                    }
                }

                // Compute resource?
                if (!classified && compute_resource_set.count(event.location)) {
                    file << " (Compute resource)";
                    classified = true;
                }

                // Memory node?
                if (!classified && memory_node_set.count(event.location)) {
                    file << " (Memory node)";
                    classified = true;
                }

                // Fall back to Link only when we know the id is a link endpoint.
                if (!classified) {
                    auto [src_idx, dst_idx] = mesh->getLinkEndpoints(event.location);
                    if (src_idx != SIZE_MAX && dst_idx != SIZE_MAX) {
                        auto [sr, sc] = mesh->idxToCoord(src_idx);
                        auto [dr, dc] = mesh->idxToCoord(dst_idx);
                        file << " (Link: [" << sr << "," << sc << "] -> ["
                             << dr << "," << dc << "])";
                        classified = true;
                    }
                }

                if (!classified) {
                    file << " (Unknown component)";
                }
            }
            file << "\n";

            file << "  Order: " << event.order << "\n";
            file << "  Start Time (scheduled): " << event.getStartTime() << " ns\n";
            file << "  Execution Time: " << event.execution_time << " ns\n";
            file << "  Actual Start: " << event.actual_start_time << " ns\n";
            file << "  Actual End: " << event.actual_end_time << " ns\n";

            if (event.latency > 0 || event.transfer_time > 0) {
                file << "  Latency: " << event.latency << " ns\n";
                file << "  Transfer Time: " << event.transfer_time << " ns\n";
            }

            // Communication debug info
            if (event.hasCommInfo() || !event.comm_tag.empty()) {
                file << "  Communication Info:\n";
                if (event.comm_src_node != SIZE_MAX) {
                    file << "    Source Node: " << event.comm_src_node;
                    if (mesh) {
                        auto [sr, sc] = mesh->idxToCoord(event.comm_src_node);
                        file << " (row=" << sr << ", col=" << sc << ")";
                    }
                    file << "\n";
                }
                if (event.comm_dst_node != SIZE_MAX) {
                    file << "    Destination Node: " << event.comm_dst_node;
                    if (mesh) {
                        auto [dr, dc] = mesh->idxToCoord(event.comm_dst_node);
                        file << " (row=" << dr << ", col=" << dc << ")";
                    }
                    file << "\n";
                }
                if (!event.comm_tag.empty()) {
                    file << "    Task Tag: " << event.comm_tag << "\n";
                }
            }

            file << "  Dependencies (" << event.dependent_set.size() << "): ";
            if (event.dependent_set.empty()) {
                file << "none";
            } else {
                for (size_t i = 0; i < event.dependent_set.size(); ++i) {
                    file << event.dependent_set[i];
                    if (i < event.dependent_set.size() - 1) file << ", ";
                }
            }
            file << "\n";

            file << "  Issues (" << event.issue_set.size() << "): ";
            if (event.issue_set.empty()) {
                file << "none";
            } else {
                for (size_t i = 0; i < event.issue_set.size(); ++i) {
                    file << event.issue_set[i];
                    if (i < event.issue_set.size() - 1) file << ", ";
                }
            }
            file << "\n\n";
        }

        file.close();
        std::cout << "Detailed report exported to: " << filepath << "\n";
    }
};

} // namespace meshsim
