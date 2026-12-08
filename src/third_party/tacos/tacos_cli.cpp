/**
 * TACOS CLI driver for MeshSim integration.
 *
 * Usage:
 *   tacos_cli <width> <height> <bandwidth_GiBs> <latency_us> <collectivesCount> <chunkSize_bytes> [num_runs] [survivor_topology_file]
 *
 * Without a survivor file, a full <width>x<height> 2D mesh is built (NPU id =
 * row*width+col). With a survivor file (used for faulted / irregular meshes),
 * the topology is built over a dense 0..npus-1 index space from an explicit
 * directed edge list, ignoring width/height for connectivity. The MeshSim Python
 * wrapper owns the real<->dense card-ID relabeling.
 *
 * Survivor file format (whitespace-separated):
 *   <npus>
 *   <src> <dest>            # one dense directed edge per line
 *   ...
 *
 * Output (one transfer per line, tab-separated):
 *   SCHEDULE <timestep> <src> <dest> <chunk> <startTime_us> <endTime_us>
 *   RESULT <collectiveTime_us> <totalTransfers>
 */

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <tacos/collective/all_gather.h>
#include <tacos/synthesizer/synthesizer.h>
#include <tacos/topology/mesh_2d.h>
#include <tacos/topology/topology.h>

using namespace tacos;

namespace {

/// @brief Topology built over an explicit dense directed edge list. Used for
/// faulted / irregular meshes where the surviving subgraph is no longer a
/// regular 2D mesh.
class CustomMesh final : public Topology {
  public:
    CustomMesh(int npus,
               const std::vector<std::pair<int, int>>& edges,
               Bandwidth bandwidth,
               Latency latency) noexcept {
        setNpusCount_(npus);
        for (const auto& e : edges) {
            // Edges are already directed (both directions are listed for a
            // healthy bidirectional link), so connect one direction each.
            connect_(e.first, e.second, bandwidth, latency, false);
        }
    }
};

}  // namespace

int main(int argc, char* argv[]) {
    if (argc < 7) {
        std::cerr << "Usage: tacos_cli <width> <height> <bandwidth_GiBs> <latency_us>"
                  << " <collectivesCount> <chunkSize_bytes> [num_runs]"
                  << " [survivor_topology_file]" << std::endl;
        return 1;
    }

    int width = std::atoi(argv[1]);
    int height = std::atoi(argv[2]);
    double bandwidth = std::atof(argv[3]);
    double latency = std::atof(argv[4]);
    int collectivesCount = std::atoi(argv[5]);
    int64_t chunkSize = std::atoll(argv[6]);
    int numRuns = (argc >= 8) ? std::atoi(argv[7]) : 5;
    std::string survivorFile = (argc >= 9) ? argv[8] : "";

    std::unique_ptr<Topology> topologyPtr;
    if (!survivorFile.empty()) {
        std::ifstream in(survivorFile);
        if (!in) {
            std::cerr << "tacos_cli: cannot open survivor file: " << survivorFile
                      << std::endl;
            return 1;
        }
        int npus = 0;
        in >> npus;
        if (!in || npus <= 0) {
            std::cerr << "tacos_cli: invalid npus in survivor file" << std::endl;
            return 1;
        }
        std::vector<std::pair<int, int>> edges;
        int s = 0, d = 0;
        while (in >> s >> d) {
            edges.push_back({s, d});
        }
        topologyPtr = std::make_unique<CustomMesh>(npus, edges, bandwidth, latency);
    } else {
        topologyPtr = std::make_unique<Mesh2D>(width, height, bandwidth, latency);
    }

    const Topology& topology = *topologyPtr;
    auto npusCount = topology.npusCount();
    auto collective = AllGather(npusCount, collectivesCount);

    // Run multiple times (non-deterministic), keep best
    double bestTime = 1e30;
    Synthesizer bestSynth;

    for (int r = 0; r < numRuns; ++r) {
        auto synth = Synthesizer();
        double t = synth.solve(topology, collective, chunkSize);
        if (t < bestTime) {
            bestTime = t;
            bestSynth = std::move(synth);
        }
    }

    // Output schedule
    fixed(std::cout);
    std::cout.precision(6);

    const auto& schedule = bestSynth.schedule();
    for (const auto& t : schedule) {
        std::cout << "SCHEDULE\t" << t.timestep << "\t" << t.src << "\t"
                  << t.dest << "\t" << t.chunk << "\t" << t.startTime << "\t"
                  << t.endTime << std::endl;
    }
    std::cout << "RESULT\t" << bestTime << "\t" << schedule.size() << std::endl;

    return 0;
}
