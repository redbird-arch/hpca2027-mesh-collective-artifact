#include "core/config_parser.hpp"
#include "engine/simulation_engine.hpp"
#include "component/component_factory.hpp"
#include "trace/trace_parser.hpp"
#include "utils/event_printer.hpp"
#include <iostream>
#include <fstream>
#include <chrono>
#include <sys/stat.h>
#include <iomanip>
#include <sstream>
#include <ctime>
#include <cstdarg>

using namespace meshsim;

// Helper function to create directory
static bool createDirectory(const std::string& path) {
    return mkdir(path.c_str(), 0755) == 0 || errno == EEXIST;
}

// Simple logger that writes to both console and file
class Logger {
public:
    std::ofstream file_;
    bool enabled_ = false;

    void open(const std::string& path) {
        file_.open(path);
        enabled_ = file_.is_open();
    }

    void close() {
        if (file_.is_open()) file_.close();
        enabled_ = false;
    }

    template<typename T>
    Logger& operator<<(const T& val) {
        std::cout << val;
        if (enabled_) file_ << val;
        return *this;
    }

    // For std::endl and other manipulators
    Logger& operator<<(std::ostream& (*manip)(std::ostream&)) {
        std::cout << manip;
        if (enabled_) file_ << manip;
        return *this;
    }

    void printf(const char* fmt, ...) {
        char buf[1024];
        va_list args;
        va_start(args, fmt);
        vsnprintf(buf, sizeof(buf), fmt, args);
        va_end(args);
        std::cout << buf;
        if (enabled_) file_ << buf;
    }
};

static Logger logger;

void printUsage(const char* prog) {
    std::cout << "Usage: " << prog << " <trace_file> [trace_file2 ...] [--config config_file] [key value ...]\n";
    std::cout << "\n";
    std::cout << "Arguments:\n";
    std::cout << "  trace_file   Path to trace file(s) (.trace)\n";
    std::cout << "  --config     Optional config file (.cfg)\n";
    std::cout << "  key value    Override config values (after --config)\n";
    std::cout << "\n";
    std::cout << "Config keys: num_threads, verbose, latency_hidden, link_latency,\n";
    std::cout << "             link_bandwidth, tensor_power, vector_power, card_capacity_gb,\n";
    std::cout << "             compute_resources_per_card, memory_nodes_per_card,\n";
    std::cout << "             topology, mesh_rows, mesh_cols, output_dir\n";
    std::cout << "\n";
    std::cout << "Multi-task support:\n";
    std::cout << "  - Multiple files: each file is one task\n";
    std::cout << "  - Single file with @task directives: each @task section is one task\n";
    std::cout << "\n";
    std::cout << "Examples:\n";
    std::cout << "  " << prog << " input/example.trace\n";
    std::cout << "  " << prog << " task1.trace task2.trace --config mesh2d.cfg\n";
    std::cout << "  " << prog << " multi_task.trace --config mesh2d.cfg\n";
    std::cout << "  " << prog << " trace.trace --config mesh2d.cfg latency_hidden true\n";
    std::cout << "  " << prog << " trace.trace --config mesh2d.cfg num_threads 1 verbose true\n";
}

// Extract task name from trace file path
std::string extractTaskName(const std::string& filepath) {
    std::string name = filepath;
    size_t last_slash = name.find_last_of("/\\");
    if (last_slash != std::string::npos) {
        name = name.substr(last_slash + 1);
    }
    size_t last_dot = name.find_last_of('.');
    if (last_dot != std::string::npos) {
        name = name.substr(0, last_dot);
    }
    return name;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        printUsage(argv[0]);
        return 1;
    }

    // Parse arguments
    std::vector<std::string> trace_files;
    std::string config_file;
    std::vector<std::pair<std::string, std::string>> config_overrides;
    bool after_config = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--config" && i + 1 < argc) {
            config_file = argv[++i];
            after_config = true;
        } else if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } else if (after_config && i + 1 < argc && arg[0] != '-' &&
                   arg.find(".trace") == std::string::npos) {
            // After --config, treat pairs as key-value overrides
            std::string key = arg;
            std::string value = argv[++i];
            config_overrides.emplace_back(key, value);
        } else {
            trace_files.push_back(arg);
        }
    }

    if (trace_files.empty()) {
        std::cerr << "Error: No trace files specified\n";
        printUsage(argv[0]);
        return 1;
    }

    std::cout << "=== MeshSim Trace Mode ===\n\n";

    // Load configuration
    SimulationConfig config;
    if (!config_file.empty()) {
        std::cout << "Loading config from: " << config_file << "\n";
        config = SimulationConfig::fromFile(config_file);
    } else {
        std::cout << "Using default configuration\n";
        config.num_threads = 1;
        config.link_latency = 100;
        config.link_bandwidth = 1024;
        config.tensor_power = 256.0;
        config.vector_power = 8.0;
        config.latency_hidden = true;
    }

    // Apply command-line overrides
    if (!config_overrides.empty()) {
        std::cout << "Applying " << config_overrides.size() << " config override(s)\n";
        config.applyOverrides(config_overrides);
    }

    // Collect all tasks from all trace files
    std::vector<TaskTrace> all_tasks;
    TraceParser parser(config);

    for (const auto& trace_file : trace_files) {
        try {
            std::string default_name = extractTaskName(trace_file);
            auto tasks = parser.parseMultiTask(trace_file, default_name);
            for (auto& task : tasks) {
                all_tasks.push_back(std::move(task));
            }
        } catch (const std::exception& e) {
            std::cerr << "Error parsing " << trace_file << ": " << e.what() << "\n";
            return 1;
        }
    }

    std::cout << "Total tasks: " << all_tasks.size() << "\n\n";

    // Write all per-run artifacts directly to the configured output_dir.
    // Previous run files are overwritten - keep output_dir per-run if you
    // need to preserve history.
    std::string base_output_dir = config.output_dir;
    createDirectory(base_output_dir);
    bool multi_task = (all_tasks.size() > 1);

    // Open log file
    logger.open(base_output_dir + "/task.log");

    // Log input command information
    logger << "=== Input Configuration ===\n";
    logger << "Trace file(s):\n";
    for (const auto& tf : trace_files) {
        logger << "  " << tf << "\n";
    }
    if (!config_file.empty()) {
        logger << "Config file: " << config_file << "\n";
    } else {
        logger << "Config file: (default)\n";
    }
    if (!config_overrides.empty()) {
        logger << "Config overrides:\n";
        for (const auto& [key, value] : config_overrides) {
            logger << "  " << key << " = " << value << "\n";
        }
    }
    logger << "\n";

    // Create simulation engine
    SimulationEngine engine(config);

    // Create components using ComponentFactory
    ComponentFactory factory(engine);
    size_t num_cards = 0, num_links = 0;
    LocalResourceIds local_ids;
    std::shared_ptr<Mesh2DTopology> mesh = nullptr;

    if (config.topology == "mesh2d") {
        logger << "Using mesh2d topology: " << config.mesh_rows << "x" << config.mesh_cols << "\n";
        auto component_ids = factory.createComponents(config);
        num_cards = component_ids.cards.size();
        num_links = component_ids.links.size();
        local_ids.compute_resources = component_ids.compute_resources;
        local_ids.memory_nodes = component_ids.memory_nodes;
        mesh = component_ids.mesh2d;
        logger << "Created " << num_cards << " cards, " << num_links << " links, "
               << local_ids.compute_resources.size() << " compute resources, and "
               << local_ids.memory_nodes.size() << " memory nodes\n\n";
    } else {
        // For default topology, use already-parsed component info
        num_cards = parser.getRequiredCards();
        num_links = parser.getRequiredLinks();
        logger << "Creating " << num_cards << " cards and " << num_links << " links\n\n";

        for (size_t i = 0; i < num_cards; ++i) {
            engine.createCard();
        }
        for (size_t i = 0; i < num_links; ++i) {
            engine.createLink();
        }
        std::vector<ComponentId> cards;
        cards.reserve(num_cards);
        for (size_t i = 0; i < num_cards; ++i) {
            cards.push_back(static_cast<ComponentId>(i));
        }
        local_ids = engine.createDefaultLocalResourcesForCards(cards);
        logger << "Created " << local_ids.compute_resources.size()
               << " compute resources and " << local_ids.memory_nodes.size()
               << " memory nodes\n\n";
    }

    // Structure to hold per-task results
    struct TaskResult {
        std::string name;
        SimulationStats stats;
        Time max_time;
        double wall_ms;
    };
    std::vector<TaskResult> task_results;

    // Run each task
    for (size_t task_idx = 0; task_idx < all_tasks.size(); ++task_idx) {
        const TaskTrace& task = all_tasks[task_idx];

        logger << "=== Task " << (task_idx + 1) << "/" << all_tasks.size()
               << ": " << task.name << " ===\n";

        // Reset engine for new task (skip for first task)
        if (task_idx > 0) {
            engine.resetForNextTask();
        }

        logger << "  Events: " << task.events.size() << "\n";

        // Add events to engine
        for (const Event& event : task.events) {
            engine.addEvent(event);
        }

        // Run simulation
        auto start = std::chrono::high_resolution_clock::now();
        SimulationStats stats = engine.run();
        auto end = std::chrono::high_resolution_clock::now();
        double wall_ms = std::chrono::duration<double, std::milli>(end - start).count();

        // Get max time from completed events
        Time max_time = 0;
        for (const Event& e : engine.getEvents()) {
            max_time = std::max(max_time, e.actual_end_time);
        }

        // Store results
        task_results.push_back({task.name, stats, max_time, wall_ms});

        logger << "  Completed: " << stats.completed_events << "/" << stats.total_events
               << ", Time: " << max_time << " ns, Wall: " << wall_ms << " ms\n";

        // Export results for this task
        std::string task_output_dir;
        if (multi_task) {
            task_output_dir = base_output_dir + "/" + task.name;
            createDirectory(task_output_dir);
        } else {
            task_output_dir = base_output_dir;
        }

        // Export engine results (event_trace.csv, component_logs.csv, capacity_usage.csv)
        engine.exportEventTrace(task_output_dir + "/event_trace.csv");
        engine.exportComponentLogs(task_output_dir + "/component_logs.csv");
        engine.exportCapacityUsage(task_output_dir + "/capacity_usage.csv");

        // Export detailed event information
        const auto& completed_events = engine.getEvents();
        EventPrinter::exportToCSV(completed_events, task_output_dir + "/events_detailed.csv");
        EventPrinter::exportToDOT(completed_events, task_output_dir + "/dependency_graph.dot");
        EventPrinter::exportDetailedReport(completed_events, task_output_dir + "/event_report.txt", mesh, task.name);

        logger << "  Results exported to: " << task_output_dir << "\n\n";
    }

    // Print summary of all tasks
    logger << "=== Summary ===\n";
    logger << "--------------------------------------------------------------------------------\n";
    logger << "Task                          Events    Completed   Sim Time (ns)   Wall (ms)\n";
    logger << "--------------------------------------------------------------------------------\n";

    size_t total_events = 0, total_completed = 0;
    Time total_sim_time = 0;
    double total_wall_ms = 0;

    for (const auto& result : task_results) {
        logger.printf("%-30s %-9zu %-11zu %-15lu %.2f\n",
               result.name.c_str(),
               result.stats.total_events,
               result.stats.completed_events,
               static_cast<unsigned long>(result.max_time),
               result.wall_ms);

        total_events += result.stats.total_events;
        total_completed += result.stats.completed_events;
        total_sim_time += result.max_time;
        total_wall_ms += result.wall_ms;
    }

    logger << "--------------------------------------------------------------------------------\n";
    logger.printf("%-30s %-9zu %-11zu %-15lu %.2f\n",
           "TOTAL", total_events, total_completed,
           static_cast<unsigned long>(total_sim_time), total_wall_ms);
    logger << "--------------------------------------------------------------------------------\n";

    logger << "\nAll results exported to: " << base_output_dir << "\n";

    logger.close();
    return 0;
}
