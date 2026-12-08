// Water routing and store-and-forward scheduling for AllToAll and AllToAllV.
// The planner distributes oversized demands across disjoint routes, then moves
// whole or partial route volumes toward the cut bound. Available routes and the
// per-link visit limit determine the remaining overload. See plan() and
// _schedule() in app/alltoall_algorithms/water.py. Build with make water_cpp.

#include <algorithm>
#include <cstdint>
#include <functional>
#include <queue>
#include <tuple>
#include <vector>

namespace meshsim {
namespace {

using i64 = std::int64_t;
using Route = std::vector<int>;                              // node sequence, source first

constexpr int kVisits = 8;                                   // BUDGET in water.py
constexpr int kTolerance = 50;                               // TOLERANCE in water.py

struct Result {
    i64 bound = 0, initialPeak = 0, peak = 0, makespan = 0;
    std::vector<int> chunkPair, chunkRank;                   // per chunk: demand index, index within the pair
    std::vector<i64> chunkVolume;
    std::vector<i64> opStart;                                // per hop, in start order
    std::vector<int> opChunk, opHop, opU, opV;
};

// Directed link id = 4 * tail + direction; the direction code makes id order equal (u, v) order.
struct Mesh {
    int rows, cols;
    int link(int u, int v) const {
        int d = v - u;
        return 4 * u + (d == -cols ? 0 : d == -1 ? 1 : d == 1 ? 2 : 3);
    }
    int head(int id) const {
        int u = id >> 2;
        switch (id & 3) {
            case 0: return u - cols;
            case 1: return u - 1;
            case 2: return u + 1;
            default: return u + cols;
        }
    }
};

Route xyRoute(int cols, int src, int dst) {
    Route nodes{src};
    int node = src, dc = dst % cols;
    int step = dc > node % cols ? 1 : -1;
    while (node % cols != dc) { node += step; nodes.push_back(node); }
    step = dst > node ? cols : -cols;
    while (node != dst) { node += step; nodes.push_back(node); }
    return nodes;
}

// Straight segments through the waypoints; empty when the walk revisits a node.
Route via(int cols, const int* waypoints, int count, std::vector<int>& stamp, int& clock) {
    Route nodes{waypoints[0]};
    for (int i = 1; i < count; ++i) {
        int node = nodes.back(), target = waypoints[i];
        if (target == node) continue;
        int step = target / cols == node / cols ? (target > node ? 1 : -1) : (target > node ? cols : -cols);
        while (node != target) { node += step; nodes.push_back(node); }
    }
    ++clock;
    for (int node : nodes) {
        if (stamp[node] == clock) return {};
        stamp[node] = clock;
    }
    return nodes;
}

}  // namespace
}  // namespace meshsim

extern "C" {

// Demands: src/dst/volume per pair.  Healthy mesh: pass edgeCount = 0 and null route arrays; the
// primary is the XY route and the alternatives are the one-relay-row / one-relay-column routes.
// Faulted mesh: edges = live directed links (u, v pairs), and for demand i its candidate routes
// are routes [pairOffset[table[i]], pairOffset[table[i] + 1]), each a node sequence
// routeNodes[routeOffset[r] .. routeOffset[r + 1]), primary first.
void* water_run(int rows, int cols, int pairCount, const int* src, const int* dst, const std::int64_t* volume,
                   int edgeCount, const int* edges, const int* table, const int* pairOffset,
                   const int* routeOffset, const int* routeNodes) {
    using namespace meshsim;
    const Mesh mesh{rows, cols};
    const int nodeCount = rows * cols, linkCount = 4 * nodeCount;
    const bool faulted = edgeCount > 0;
    auto* result = new Result();

    std::vector<char> alive(linkCount, 0);
    if (faulted) {
        for (int i = 0; i < edgeCount; ++i) alive[mesh.link(edges[2 * i], edges[2 * i + 1])] = 1;
    } else {
        for (int node = 0; node < nodeCount; ++node) {
            if (node % cols + 1 < cols) { alive[mesh.link(node, node + 1)] = 1; alive[mesh.link(node + 1, node)] = 1; }
            if (node + cols < nodeCount) { alive[mesh.link(node, node + cols)] = 1; alive[mesh.link(node + cols, node)] = 1; }
        }
    }

    // 1. every demand on its primary route
    std::vector<i64> loads(linkCount, 0);
    std::vector<std::vector<Route>> routes(pairCount);       // candidate routes as link-id sequences, primary first
    std::vector<std::vector<i64>> volumes(pairCount);
    std::vector<std::vector<std::pair<int, int>>> crossing(linkCount);
    auto toLinks = [&](const int* nodes, int count) {
        Route links(count - 1);
        for (int i = 0; i + 1 < count; ++i) links[i] = mesh.link(nodes[i], nodes[i + 1]);
        return links;
    };
    for (int index = 0; index < pairCount; ++index) {
        Route primary;
        if (faulted) {
            int r = pairOffset[table[index]];
            primary = toLinks(routeNodes + routeOffset[r], routeOffset[r + 1] - routeOffset[r]);
        } else {
            Route nodes = xyRoute(cols, src[index], dst[index]);
            primary = toLinks(nodes.data(), static_cast<int>(nodes.size()));
        }
        for (int link : primary) {
            loads[link] += volume[index];
            crossing[link].emplace_back(index, 0);
        }
        routes[index].push_back(std::move(primary));
        volumes[index].push_back(volume[index]);
    }
    for (int link = 0; link < linkCount; ++link) result->initialPeak = std::max(result->initialPeak, loads[link]);

    // cut bound: node degrees and straight row / column cuts
    i64 bound = 0;
    {
        std::vector<i64> outTotal(nodeCount, 0), inTotal(nodeCount, 0);
        std::vector<i64> east(cols + 1, 0), west(cols + 1, 0), south(rows + 1, 0), north(rows + 1, 0);
        for (int i = 0; i < pairCount; ++i) {
            outTotal[src[i]] += volume[i];
            inTotal[dst[i]] += volume[i];
            int sr = src[i] / cols, sc = src[i] % cols, dr = dst[i] / cols, dc = dst[i] % cols;
            if (sc < dc) { east[sc + 1] += volume[i]; east[dc + 1] -= volume[i]; }
            else if (dc < sc) { west[dc + 1] += volume[i]; west[sc + 1] -= volume[i]; }
            if (sr < dr) { south[sr + 1] += volume[i]; south[dr + 1] -= volume[i]; }
            else if (dr < sr) { north[dr + 1] += volume[i]; north[sr + 1] -= volume[i]; }
        }
        std::vector<int> outDegree(nodeCount, 0), inDegree(nodeCount, 0);
        std::vector<int> cutE(cols + 1, 0), cutW(cols + 1, 0), cutS(rows + 1, 0), cutN(rows + 1, 0);
        for (int link = 0; link < linkCount; ++link) {
            if (!alive[link]) continue;
            int u = link >> 2, v = mesh.head(link);
            ++outDegree[u];
            ++inDegree[v];
            if (cols > 1 && v == u + 1) ++cutE[v % cols];      // one column: every link is vertical
            else if (cols > 1 && v == u - 1) ++cutW[u % cols];
            else if (v > u) ++cutS[v / cols];
            else ++cutN[u / cols];
        }
        for (int node = 0; node < nodeCount; ++node) {
            if (outTotal[node]) bound = std::max(bound, (outTotal[node] + outDegree[node] - 1) / outDegree[node]);
            if (inTotal[node]) bound = std::max(bound, (inTotal[node] + inDegree[node] - 1) / inDegree[node]);
        }
        auto cuts = [&](const std::vector<i64>& diff, const std::vector<int>& count, int size) {
            i64 flow = 0;
            for (int boundary = 1; boundary < size; ++boundary) {
                flow += diff[boundary];
                if (count[boundary] && flow > 0) bound = std::max(bound, (flow + count[boundary] - 1) / count[boundary]);
            }
        };
        cuts(east, cutE, cols); cuts(west, cutW, cols); cuts(south, cutS, rows); cuts(north, cutN, rows);
    }
    result->bound = bound;

    // 2. pour the peak away
    std::vector<char> expanded(pairCount, 0);
    std::vector<int> shortCount(pairCount, 1);
    std::vector<int> nodeStamp(nodeCount, 0), markHere(linkCount, 0), markThere(linkCount, 0);
    int nodeClock = 0, markClock = 0;
    auto expand = [&](int index) {
        expanded[index] = 1;
        std::vector<Route> extra;
        const Route& primary = routes[index][0];
        if (faulted) {
            for (int r = pairOffset[table[index]] + 1; r < pairOffset[table[index] + 1]; ++r)
                extra.push_back(toLinks(routeNodes + routeOffset[r], routeOffset[r + 1] - routeOffset[r]));
        } else {
            int s = src[index], d = dst[index], sr = s / cols, sc = s % cols, dr = d / cols, dc = d % cols;
            auto offer = [&](const int* waypoints) {
                Route nodes = via(cols, waypoints, 4, nodeStamp, nodeClock);
                if (nodes.empty()) return;
                Route links = toLinks(nodes.data(), static_cast<int>(nodes.size()));
                if (links == primary || std::find(extra.begin(), extra.end(), links) != extra.end()) return;
                extra.push_back(std::move(links));
            };
            for (int row = 0; row < rows; ++row) {
                int waypoints[4] = {s, row * cols + sc, row * cols + dc, d};
                offer(waypoints);
            }
            for (int col = 0; col < cols; ++col) {
                int waypoints[4] = {s, sr * cols + col, dr * cols + col, d};
                offer(waypoints);
            }
        }
        std::stable_sort(extra.begin(), extra.end(), [](const Route& a, const Route& b) { return a.size() < b.size(); });
        int count = 1;
        for (const Route& route : extra) count += route.size() <= primary.size();
        shortCount[index] = count;
        for (Route& route : extra) {
            routes[index].push_back(std::move(route));
            volumes[index].push_back(0);
        }
    };

    // One move of a flow from route `current` to route `other`: the links it leaves and the links it enters.
    std::vector<int> removed, added;
    auto difference = [&](int index, int current, int other, int edge) {
        const Route& here = routes[index][current];
        const Route& there = routes[index][other];
        ++markClock;
        for (int link : here) markHere[link] = markClock;
        for (int link : there) markThere[link] = markClock;
        added.clear();
        if (markThere[edge] == markClock) return false;       // the move must take load off this link
        for (int link : there) if (markHere[link] != markClock) added.push_back(link);
        if (added.empty()) return false;
        removed.clear();
        for (int link : here) if (markThere[link] != markClock) removed.push_back(link);
        return true;
    };
    std::vector<std::vector<char>> listed(pairCount);         // (pair, route) present in `crossing`
    for (int index = 0; index < pairCount; ++index) listed[index].assign(1, 1);

    const i64 soft = bound + bound / kTolerance;

    // 0. distribute oversized flows across available directed-edge-disjoint routes
    if (bound > 0) {
        for (int index = 0; index < pairCount; ++index) {
            const i64 vol = volumes[index][0];
            if (vol <= soft) continue;
            const i64 parts = (vol + bound - 1) / bound;
            expand(index);
            listed[index].resize(routes[index].size(), 0);
            std::vector<int> chosen{0};
            ++markClock;
            for (int link : routes[index][0]) markHere[link] = markClock;
            for (int other = 1; other < static_cast<int>(routes[index].size()); ++other) {
                if (static_cast<i64>(chosen.size()) == parts) break;
                bool disjoint = true;
                for (int link : routes[index][other]) if (markHere[link] == markClock) { disjoint = false; break; }
                if (!disjoint) continue;
                chosen.push_back(other);
                for (int link : routes[index][other]) markHere[link] = markClock;
            }
            const i64 share = vol / static_cast<i64>(chosen.size());
            for (std::size_t i = 1; i < chosen.size(); ++i) {
                const int other = chosen[i];
                for (int link : routes[index][0]) loads[link] -= share;
                for (int link : routes[index][other]) {
                    loads[link] += share;
                    crossing[link].emplace_back(index, other);
                }
                listed[index][other] = 1;
                volumes[index][other] += share;
                volumes[index][0] -= share;
            }
        }
    }

    using HeapItem = std::pair<i64, int>;                    // (-load, link)
    // Work on the links above `limit`; a split brings its link down to `target`.
    auto pour = [&](bool detours, bool split, i64 limit, i64 target) {
        std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> heap;
        for (int link = 0; link < linkCount; ++link)
            if (loads[link] > limit) heap.emplace(-loads[link], link);
        std::vector<int> visits(linkCount, 0);
        std::vector<int> stuck, stuckMark(linkCount, -1);    // links set aside, and the move count at that time
        std::vector<std::pair<int, int>> entries;
        int applied = 0;
        auto reach = [&](int index) {
            if (!expanded[index]) {
                expand(index);
                listed[index].resize(routes[index].size(), 0);
            }
            return detours ? static_cast<int>(routes[index].size()) : shortCount[index];
        };
        auto apply = [&](int index, int current, int other, i64 amount) {   // uses `removed` / `added` of this move
            for (int link : removed) loads[link] -= amount;
            for (int link : added) {
                loads[link] += amount;
                if (loads[link] > limit) heap.emplace(-loads[link], link);
            }
            if (!listed[index][other]) {
                listed[index][other] = 1;
                for (int link : routes[index][other]) crossing[link].emplace_back(index, other);
            }
            volumes[index][other] += amount;
            volumes[index][current] -= amount;
        };
        while (!heap.empty()) {
            auto [negative, edge] = heap.top();
            heap.pop();
            i64 level = loads[edge];
            if (level <= limit) continue;
            if (-negative != level) { heap.emplace(-level, edge); continue; }
            if (visits[edge] >= kVisits) continue;
            ++visits[edge];
            bool progress = false;
            if (!split) {
                // whole flows, largest first: the flow leaves the link for the first route it fits on
                entries = crossing[edge];
                std::sort(entries.begin(), entries.end(), [&](const std::pair<int, int>& a, const std::pair<int, int>& b) {
                    i64 va = volumes[a.first][a.second], vb = volumes[b.first][b.second];
                    return va != vb ? va > vb : a < b;
                });
                for (auto [index, current] : entries) {
                    const i64 vol = volumes[index][current];
                    if (vol <= 0) continue;
                    const int count = reach(index);
                    for (int other = 0; other < count; ++other) {
                        if (other == current || !difference(index, current, other, edge)) continue;
                        i64 highest = 0;
                        for (int link : added) highest = std::max(highest, loads[link]);
                        if (highest + vol >= loads[edge]) continue;
                        apply(index, current, other, vol);
                        progress = true;
                        break;
                    }
                    if (loads[edge] <= limit) break;
                }
            } else {
                // move the largest eligible volume until the target is reached or no move fits
                while (loads[edge] > target) {
                    using Key = std::tuple<i64, int, int, int, int>;   // (amount, adds no chunk, -pair, -current, -other)
                    bool found = false;
                    Key best{};
                    for (std::size_t i = 0; i < crossing[edge].size(); ++i) {
                        const auto [index, current] = crossing[edge][i];
                        const i64 vol = volumes[index][current];
                        if (vol <= 0) continue;
                        const int count = reach(index);
                        for (int other = 0; other < count; ++other) {
                            if (other == current || !difference(index, current, other, edge)) continue;
                            i64 highest = 0;
                            for (int link : added) highest = std::max(highest, loads[link]);
                            i64 room = highest < target ? target - highest : (loads[edge] - highest) / 2;
                            i64 amount = std::min({vol, loads[edge] - target, room});
                            if (amount <= 0) continue;
                            const bool fresh = amount < vol && volumes[index][other] == 0;
                            Key key{amount, fresh ? 0 : 1, -index, -current, -other};
                            if (!found || key > best) { best = key; found = true; }
                        }
                    }
                    if (!found) break;
                    const int index = -std::get<2>(best), current = -std::get<3>(best), other = -std::get<4>(best);
                    difference(index, current, other, edge);
                    apply(index, current, other, std::get<0>(best));
                    progress = true;
                }
            }
            if (progress) {
                ++applied;
                if (loads[edge] > limit) heap.emplace(-loads[edge], edge);
            } else {
                if (stuckMark[edge] < 0) stuck.push_back(edge);
                stuckMark[edge] = applied;
            }
            if (heap.empty()) {
                for (int link : stuck) {
                    if (stuckMark[link] != applied && loads[link] > limit) heap.emplace(-loads[link], link);
                    stuckMark[link] = -1;
                }
                stuck.clear();
            }
        }
    };
    auto above = [&](i64 limit) {
        for (int link = 0; link < linkCount; ++link) if (loads[link] > limit) return true;
        return false;
    };
    for (int detours = 0; detours < 2; ++detours) {
        if (above(bound)) pour(detours != 0, false, bound, bound);   // 1. whole flows, towards the bound
        if (!above(soft)) break;
        pour(detours != 0, true, soft, bound);                       // 2. relieve links above the tolerance toward the bound
        if (!above(soft)) break;
    }
    for (int link = 0; link < linkCount; ++link) result->peak = std::max(result->peak, loads[link]);

    std::vector<const Route*> chunkRoute;
    for (int index = 0; index < pairCount; ++index) {
        int rank = 0;
        for (std::size_t r = 0; r < routes[index].size(); ++r) {
            if (volumes[index][r] <= 0) continue;
            result->chunkPair.push_back(index);
            result->chunkRank.push_back(rank++);
            result->chunkVolume.push_back(volumes[index][r]);
            chunkRoute.push_back(&routes[index][r]);
        }
    }

    // 3. one forward pass: most work ahead after this link first, refreshed at the head of the queue
    const int chunkCount = static_cast<int>(chunkRoute.size());
    std::vector<int> hop(chunkCount, 0);
    std::vector<i64> residual(loads), pending(linkCount, 0), freeAt(linkCount, 0);
    using QueueItem = std::tuple<i64, i64, int, i64>;        // (-priority, ready time, chunk, evaluated at)
    std::vector<std::priority_queue<QueueItem, std::vector<QueueItem>, std::greater<QueueItem>>> queues(linkCount);
    using Event = std::tuple<i64, int, int, int>;            // (time, 0, chunk, 0) arrival | (time, 1, link, 0) dispatch
    std::priority_queue<Event, std::vector<Event>, std::greater<Event>> events;
    for (int c = 0; c < chunkCount; ++c) {
        pending[(*chunkRoute[c])[0]] += result->chunkVolume[c];
        events.emplace(0, 0, c, 0);
    }
    auto priority = [&](int c, i64 now) {
        const Route& path = *chunkRoute[c];
        const int h = hop[c], length = static_cast<int>(path.size());
        i64 extra = 0;
        for (int j = h + 1; j < length; ++j) {
            int e = path[j];
            i64 value = residual[e] - pending[e];
            i64 busy = freeAt[e] - now;
            if (busy > 0) value -= busy;
            if (value > extra) extra = value;
        }
        return result->chunkVolume[c] * (length - h - 1) + extra;
    };
    while (!events.empty()) {
        auto [now, kind, id, unused] = events.top();
        (void)unused;
        events.pop();
        if (kind == 0) {
            const int link = (*chunkRoute[id])[hop[id]];
            queues[link].emplace(-priority(id, now), now, id, now);
            if (freeAt[link] <= now) events.emplace(now, 1, link, 0);
        } else {
            const int link = id;
            auto& queue = queues[link];
            if (queue.empty() || freeAt[link] > now) continue;
            while (std::get<3>(queue.top()) != now) {            // refresh the head until it is current
                const i64 ready = std::get<1>(queue.top());
                const int c = std::get<2>(queue.top());
                queue.pop();
                queue.emplace(-priority(c, now), ready, c, now);
            }
            const int c = std::get<2>(queue.top());
            queue.pop();
            const Route& path = *chunkRoute[c];
            const int h = hop[c];
            const i64 vol = result->chunkVolume[c];
            const i64 end = now + vol;
            freeAt[link] = end;
            residual[link] -= vol;
            pending[link] -= vol;
            result->opStart.push_back(now);
            result->opChunk.push_back(c);
            result->opHop.push_back(h);
            result->opU.push_back(link >> 2);
            result->opV.push_back(mesh.head(link));
            hop[c] = h + 1;
            if (h + 1 < static_cast<int>(path.size())) {
                pending[path[h + 1]] += vol;
                events.emplace(end, 0, c, 0);
            } else if (end > result->makespan) {
                result->makespan = end;
            }
            events.emplace(end, 1, link, 0);
        }
    }
    return result;
}

// out[0..5] = bound, initial peak, peak, makespan, chunk count, hop count
void water_summary(const void* handle, std::int64_t* out) {
    const auto* r = static_cast<const meshsim::Result*>(handle);
    out[0] = r->bound; out[1] = r->initialPeak; out[2] = r->peak; out[3] = r->makespan;
    out[4] = static_cast<std::int64_t>(r->chunkPair.size());
    out[5] = static_cast<std::int64_t>(r->opStart.size());
}

void water_copy(const void* handle, int* chunkPair, int* chunkRank, std::int64_t* chunkVolume,
                   std::int64_t* opStart, int* opChunk, int* opHop, int* opU, int* opV) {
    const auto* r = static_cast<const meshsim::Result*>(handle);
    std::copy(r->chunkPair.begin(), r->chunkPair.end(), chunkPair);
    std::copy(r->chunkRank.begin(), r->chunkRank.end(), chunkRank);
    std::copy(r->chunkVolume.begin(), r->chunkVolume.end(), chunkVolume);
    std::copy(r->opStart.begin(), r->opStart.end(), opStart);
    std::copy(r->opChunk.begin(), r->opChunk.end(), opChunk);
    std::copy(r->opHop.begin(), r->opHop.end(), opHop);
    std::copy(r->opU.begin(), r->opU.end(), opU);
    std::copy(r->opV.begin(), r->opV.end(), opV);
}

void water_free(void* handle) { delete static_cast<meshsim::Result*>(handle); }

}  // extern "C"
