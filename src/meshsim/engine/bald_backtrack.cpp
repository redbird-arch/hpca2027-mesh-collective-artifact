// Native BALD allocator with BusyBarn backtracking. See bald_backtrack.hpp.
#include "engine/bald_backtrack.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <limits>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

namespace meshsim {
namespace bald {
namespace {

// ---------------------------------------------------------------- PRNG ----

class Xorshift64Star {
public:
    explicit Xorshift64Star(uint64_t seed) : state_(seed ? seed : 1) {}
    uint64_t next() {
        uint64_t x = state_;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state_ = x;
        return x * 2685821657736338717ULL;
    }
    double random() { return static_cast<double>(next() >> 11) / 9007199254740992.0; }
    template <class T>
    const T& choice(const std::vector<T>& items) { return items[next() % items.size()]; }
    template <class T>
    void shuffle(std::vector<T>& items) {
        for (size_t index = items.size() - 1; index > 0; --index) {
            size_t other = next() % (index + 1);
            std::swap(items[index], items[other]);
        }
    }

private:
    uint64_t state_;
};

std::vector<int32_t> smoothTransition(int first, int last, int count) {
    std::vector<int32_t> result;
    result.reserve(count);
    for (int index = 0; index < count; ++index) {
        double t = count > 1 ? static_cast<double>(index) / (count - 1) : 1.0;
        double value = first + (last - first) * (1 - std::cos(M_PI * t)) / 2;
        // Python round() is round-half-to-even; the schedule never lands on
        // .5 exactly except at symmetric points, where both agree in practice.
        result.push_back(static_cast<int32_t>(std::nearbyint(value)));
    }
    return result;
}

// --------------------------------------------------------------- Graph ----

struct Edge {
    int dst;       // node index
    int32_t link_id;
    int link;      // link index (input order)
};

double transferTime(int64_t bits, double bandwidth, double latency) {
    double value = static_cast<double>(std::max<int64_t>(1, bits));
    return std::ceil(value / bandwidth) + latency;
}

struct Graph {
    int n = 0;
    std::vector<int32_t> ids;                  // index -> node id (ascending)
    std::unordered_map<int32_t, int> index;    // node id -> index
    std::vector<std::vector<Edge>> adj;        // sorted by (dst id, link_id)
    int m = 0;
    std::vector<int> link_src, link_dst;       // link index -> node index
    std::vector<int> link_order;               // link indices sorted by (src id, dst id)
    std::vector<int> link_at;                  // n*n -> link index or -1
    std::vector<double> dist;                  // n*n
    std::vector<std::vector<std::vector<int>>> next_hops;  // [src][dst] -> neighbor indices
    double transfer = 0.0;

    int linkOf(int u, int v) const { return link_at[u * n + v]; }
    double d(int u, int v) const { return dist[u * n + v]; }

    bool build(int32_t n_nodes, const int32_t* nodes, int32_t n_links, const BaldLinkC* links,
               double transfer_time) {
        n = n_nodes;
        ids.assign(nodes, nodes + n_nodes);
        for (int i = 1; i < n; ++i) {
            if (ids[i] <= ids[i - 1]) return false;
        }
        for (int i = 0; i < n; ++i) index[ids[i]] = i;
        adj.assign(n, {});
        link_at.assign(static_cast<size_t>(n) * n, -1);
        transfer = transfer_time;
        for (int32_t l = 0; l < n_links; ++l) {
            auto su = index.find(links[l].src);
            auto sv = index.find(links[l].dst);
            if (su == index.end() || sv == index.end()) continue;
            int u = su->second, v = sv->second;
            if (link_at[u * n + v] != -1) return false;
            int link = static_cast<int>(link_src.size());
            link_src.push_back(u);
            link_dst.push_back(v);
            link_at[u * n + v] = link;
            adj[u].push_back(Edge{v, links[l].link_id, link});
        }
        m = static_cast<int>(link_src.size());
        for (auto& edges : adj) {
            std::sort(edges.begin(), edges.end(), [&](const Edge& a, const Edge& b) {
                if (ids[a.dst] != ids[b.dst]) return ids[a.dst] < ids[b.dst];
                return a.link_id < b.link_id;
            });
        }
        link_order.resize(m);
        for (int l = 0; l < m; ++l) link_order[l] = l;
        std::sort(link_order.begin(), link_order.end(), [&](int a, int b) {
            if (ids[link_src[a]] != ids[link_src[b]]) return ids[link_src[a]] < ids[link_src[b]];
            return ids[link_dst[a]] < ids[link_dst[b]];
        });
        dist.assign(static_cast<size_t>(n) * n, std::numeric_limits<double>::infinity());
        for (int s = 0; s < n; ++s) dijkstra(s);
        next_hops.assign(n, std::vector<std::vector<int>>(n));
        for (int s = 0; s < n; ++s) {
            for (int t = 0; t < n; ++t) {
                if (s == t || std::isinf(d(s, t))) continue;
                for (const Edge& e : adj[s]) {
                    if (transfer + d(e.dst, t) == d(s, t)) next_hops[s][t].push_back(e.dst);
                }
            }
        }
        return true;
    }

    void dijkstra(int source) {
        using Item = std::pair<double, int>;
        std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap;
        dist[source * n + source] = 0.0;
        heap.emplace(0.0, source);
        while (!heap.empty()) {
            auto [current, node] = heap.top();
            heap.pop();
            if (current > dist[source * n + node]) continue;
            for (const Edge& e : adj[node]) {
                double candidate = current + transfer;
                if (candidate < dist[source * n + e.dst]) {
                    dist[source * n + e.dst] = candidate;
                    heap.emplace(candidate, e.dst);
                }
            }
        }
    }
};

// --------------------------------------------------------- Backtracking ----

struct Adapter {
    virtual ~Adapter() = default;
    virtual const std::vector<int64_t>& metric() const = 0;
    virtual std::vector<int> tags() const = 0;
    virtual bool uses(int tag, int link) const = 0;
    virtual bool isFixed(int /*tag*/) { return false; }
    virtual void remove(int tag) = 0;
    virtual void reroute(const std::vector<int>& tags) = 0;
    virtual void snapshot() = 0;
    virtual void restore() = 0;
    virtual std::vector<int> signature(int tag) const = 0;
    virtual const Graph& graph() const = 0;
};

std::pair<int64_t, std::vector<int>> overloaded(const Adapter& adapter) {
    const auto& metric = adapter.metric();
    int64_t current_max = 0;
    bool any = false;
    for (int64_t value : metric) {
        if (!any || value > current_max) current_max = value;
        any = true;
    }
    std::vector<int> links;
    if (!any) return {0, links};
    for (int link : adapter.graph().link_order) {
        if (metric[link] == current_max) links.push_back(link);
    }
    return {current_max, links};
}

// Returns the removed tag or -1.
int backtrackKeyTask(Adapter& adapter, Xorshift64Star& rng,
                     const std::vector<char>& tabu_forbidden, bool worst_flag) {
    auto [current_max, over] = overloaded(adapter);
    (void)current_max;
    if (over.empty()) return -1;
    int chosen = worst_flag ? rng.choice(over) : rng.choice(adapter.graph().link_order);
    std::vector<int> tags = adapter.tags();
    rng.shuffle(tags);
    for (int tag : tags) {
        if (tabu_forbidden[tag] || adapter.isFixed(tag)) continue;
        if (adapter.uses(tag, chosen)) {
            adapter.remove(tag);
            return tag;
        }
    }
    return -1;
}

// acceptance 0: BusyBarn (lower maximum, or equal maximum on fewer links);
// 1: lexicographic (the descending sorted metric vector must decrease).
std::vector<int64_t> sortedMetric(const Adapter& adapter) {
    std::vector<int64_t> values(adapter.metric());
    std::sort(values.begin(), values.end(), std::greater<int64_t>());
    return values;
}

void iterateBacktracking(Adapter& adapter, int participants, int total_iterations,
                         uint64_t seed, int tag_count, BaldStatsC& stats, int acceptance) {
    Xorshift64Star rng(seed);
    int root = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(participants))));
    std::vector<int32_t> iteration_loops = smoothTransition(root, 2, total_iterations);
    size_t tabu_length = static_cast<size_t>(root);
    std::deque<int> tabu_deque;
    std::vector<char> tabu_forbidden(tag_count, 0);
    int accepted = 0, rejected = 0, rounds = 0;
    stats.initial_max = overloaded(adapter).first;

    auto forbid = [&](int tag) {
        if (tabu_deque.size() == tabu_length && !tabu_deque.empty()) {
            tabu_forbidden[tabu_deque.front()] = 0;
            tabu_deque.pop_front();
        }
        if (!tabu_forbidden[tag]) {
            tabu_forbidden[tag] = 1;
            tabu_deque.push_back(tag);
        }
    };

    std::vector<std::vector<int>> before(tag_count);
    for (int round = 0; round < total_iterations; ++round) {
        auto [current_max, over] = overloaded(adapter);
        if (over.empty()) break;
        adapter.snapshot();
        std::vector<int64_t> before_metric;
        if (acceptance == 1) before_metric = sortedMetric(adapter);
        for (int tag : adapter.tags()) before[tag] = adapter.signature(tag);
        int wanted = iteration_loops[round];
        std::vector<int> backtracked;
        int attempts = 0;
        while (static_cast<int>(backtracked.size()) < wanted && attempts < 10 * wanted + 10) {
            ++attempts;
            bool worst = rng.random() < 0.9;
            int tag = backtrackKeyTask(adapter, rng, tabu_forbidden, worst);
            if (tag >= 0) backtracked.push_back(tag);
        }
        if (backtracked.empty()) break;
        ++rounds;
        adapter.reroute(backtracked);
        auto [new_max, new_over] = overloaded(adapter);
        bool accept = acceptance == 1
            ? sortedMetric(adapter) < before_metric
            : (new_max < current_max || (new_max == current_max && new_over.size() < over.size()));
        if (accept) {
            ++accepted;
            for (int tag : backtracked) {
                if (adapter.signature(tag) == before[tag]) forbid(tag);
            }
        } else {
            ++rejected;
            adapter.restore();
            for (int tag : backtracked) forbid(tag);
        }
    }
    auto [final_max, final_links] = overloaded(adapter);
    stats.iterations = total_iterations;
    stats.rounds = rounds;
    stats.accepted = accepted;
    stats.rejected = rejected;
    stats.final_max = final_max;
    stats.final_max_links = static_cast<int32_t>(final_links.size());
    stats.seed = seed;
    stats.acceptance = acceptance;
}

// ------------------------------------------------------------ AllToAll ----

struct PathEdge {
    int parent, child, link;
    int64_t step;
};

class AllToAllAllocator : public Adapter {
public:
    struct Pair {
        int src, dst;
        int64_t bits;
        double tt;
    };

    AllToAllAllocator(const Graph& graph, std::vector<Pair> pairs)
        : graph_(graph), pairs_(std::move(pairs)),
          loads_(graph.m, 0.0), counts_(graph.m, 0), bits_(graph.m, 0),
          paths_(pairs_.size()), routed_(pairs_.size(), 0),
          fixed_cache_(pairs_.size(), -1) {
        int64_t first = pairs_.empty() ? 0 : pairs_[0].bits;
        weighted_ = false;
        for (const Pair& pair : pairs_) weighted_ = weighted_ || pair.bits != first;
    }

    const Graph& graph() const override { return graph_; }
    const std::vector<int64_t>& metric() const override { return weighted_ ? bits_ : counts_; }

    std::vector<int> tags() const override {
        std::vector<int> result;
        for (size_t tag = 0; tag < pairs_.size(); ++tag) {
            if (routed_[tag]) result.push_back(static_cast<int>(tag));
        }
        return result;
    }

    bool uses(int tag, int link) const override {
        if (!routed_[tag]) return false;
        for (const PathEdge& edge : paths_[tag]) {
            if (edge.link == link) return true;
        }
        return false;
    }

    bool isFixed(int tag) override {
        if (fixed_cache_[tag] < 0) fixed_cache_[tag] = uniqueShortest(tag) ? 1 : 0;
        return fixed_cache_[tag] == 1;
    }

    void remove(int tag) override {
        const Pair& pair = pairs_[tag];
        for (const PathEdge& edge : paths_[tag]) {
            loads_[edge.link] -= pair.tt;
            counts_[edge.link] -= 1;
            bits_[edge.link] -= pair.bits;
        }
        paths_[tag].clear();
        routed_[tag] = 0;
    }

    void reroute(const std::vector<int>& tags) override { route(tags, 1.0, 100.0, 1.0, false); }

    void snapshot() override {
        snap_loads_ = loads_; snap_counts_ = counts_; snap_bits_ = bits_;
        snap_paths_ = paths_; snap_routed_ = routed_; snap_step_ = alloc_step_;
    }
    void restore() override {
        loads_ = snap_loads_; counts_ = snap_counts_; bits_ = snap_bits_;
        paths_ = snap_paths_; routed_ = snap_routed_; alloc_step_ = snap_step_;
    }

    std::vector<int> signature(int tag) const override {
        std::vector<int> result;
        for (const PathEdge& edge : paths_[tag]) result.push_back(edge.link);
        return result;  // ordered path, as the Python tuple
    }

    bool allPairsReachable() const {
        for (const Pair& pair : pairs_) {
            if (std::isinf(graph_.d(pair.src, pair.dst))) return false;
        }
        return true;
    }

    void route(const std::vector<int>& tags, double alpha, double beta, double gamma,
               bool long_first) {
        struct State {
            int tag, current;
            double cost;
            std::vector<char> on_path;
            std::vector<PathEdge> edges;
        };
        std::vector<State> states;
        states.reserve(tags.size());
        for (int tag : tags) {
            State state{tag, pairs_[tag].src, 0.0, std::vector<char>(graph_.n, 0), {}};
            state.on_path[pairs_[tag].src] = 1;
            states.push_back(std::move(state));
        }
        std::vector<State*> active;
        for (State& state : states) active.push_back(&state);
        while (!active.empty()) {
            std::stable_sort(active.begin(), active.end(), [&](const State* a, const State* b) {
                double da = graph_.d(a->current, pairs_[a->tag].dst);
                double db = graph_.d(b->current, pairs_[b->tag].dst);
                if (long_first) { da = -da; db = -db; }
                if (da != db) return da < db;
                if (pairs_[a->tag].bits != pairs_[b->tag].bits) return pairs_[a->tag].bits > pairs_[b->tag].bits;
                return a->tag < b->tag;
            });
            std::vector<State*> next_active;
            for (State* state : active) {
                const Pair& pair = pairs_[state->tag];
                int best = -1;
                double best_pv = 0.0; int64_t best_count = 0; int best_is_dst = 0; double best_rd = 0.0;
                for (int v : graph_.next_hops[state->current][pair.dst]) {
                    if (state->on_path[v]) continue;
                    int link = graph_.linkOf(state->current, v);
                    double rd = graph_.d(v, pair.dst);
                    double pv = alpha * state->cost + beta * loads_[link] + gamma * rd;
                    int64_t count = counts_[link];
                    int is_dst = v == pair.dst ? 0 : 1;
                    bool better;
                    if (best < 0) better = true;
                    else if (pv != best_pv) better = pv < best_pv;
                    else if (count != best_count) better = count < best_count;
                    else if (is_dst != best_is_dst) better = is_dst < best_is_dst;
                    else if (rd != best_rd) better = rd < best_rd;
                    else better = graph_.ids[v] < graph_.ids[best];
                    if (better) { best = v; best_pv = pv; best_count = count; best_is_dst = is_dst; best_rd = rd; }
                }
                if (best < 0) { failed_ = true; return; }
                int link = graph_.linkOf(state->current, best);
                state->edges.push_back(PathEdge{state->current, best, link, alloc_step_++});
                state->on_path[best] = 1;
                state->current = best;
                state->cost += pair.tt;
                loads_[link] += pair.tt;
                counts_[link] += 1;
                bits_[link] += pair.bits;
                if (state->current != pair.dst) next_active.push_back(state);
            }
            active.swap(next_active);
        }
        for (State& state : states) {
            paths_[state.tag] = std::move(state.edges);
            routed_[state.tag] = 1;
        }
    }

    bool failed() const { return failed_; }

    int32_t emit(BaldEdgeC* out, int32_t capacity, int32_t* count) const {
        struct Item { int64_t step; int tag; int depth; int parent, child; };
        std::vector<Item> items;
        for (size_t tag = 0; tag < pairs_.size(); ++tag) {
            int depth = 0;
            for (const PathEdge& edge : paths_[tag]) {
                items.push_back(Item{edge.step, static_cast<int>(tag), ++depth, edge.parent, edge.child});
            }
        }
        std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
            if (a.step != b.step) return a.step < b.step;
            if (a.tag != b.tag) return a.tag < b.tag;
            return a.depth < b.depth;
        });
        if (static_cast<int32_t>(items.size()) > capacity) return BALD_CAPACITY;
        for (size_t i = 0; i < items.size(); ++i) {
            out[i] = BaldEdgeC{items[i].tag, graph_.ids[items[i].parent], graph_.ids[items[i].child], items[i].depth};
        }
        *count = static_cast<int32_t>(items.size());
        return BALD_OK;
    }

    void fillLoadStats(BaldStatsC& stats) const {
        int64_t max_count = 0; double max_load = 0.0, total = 0.0;
        for (int l = 0; l < graph_.m; ++l) {
            max_count = std::max(max_count, counts_[l]);
            max_load = std::max(max_load, loads_[l]);
            total += loads_[l];
        }
        stats.max_count = max_count; stats.max_load = max_load; stats.total_load = total;
    }

    int pairCount() const { return static_cast<int>(pairs_.size()); }

private:
    bool uniqueShortest(int tag) const {
        const Pair& pair = pairs_[tag];
        std::vector<int> order(graph_.n);
        for (int i = 0; i < graph_.n; ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return graph_.d(pair.src, a) < graph_.d(pair.src, b);
        });
        std::vector<int64_t> counts(graph_.n, 0);
        counts[pair.src] = 1;
        for (int node : order) {
            if (counts[node] == 0) continue;
            for (int v : graph_.next_hops[node][pair.dst]) counts[v] += counts[node];
        }
        return counts[pair.dst] == 1;
    }

    const Graph& graph_;
    std::vector<Pair> pairs_;
    std::vector<double> loads_;
    std::vector<int64_t> counts_, bits_;
    std::vector<std::vector<PathEdge>> paths_;
    std::vector<char> routed_;
    std::vector<int> fixed_cache_;
    int64_t alloc_step_ = 0;
    bool weighted_ = false;
    bool failed_ = false;
    std::vector<double> snap_loads_;
    std::vector<int64_t> snap_counts_, snap_bits_;
    std::vector<std::vector<PathEdge>> snap_paths_;
    std::vector<char> snap_routed_;
    int64_t snap_step_ = 0;
};

// ----------------------------------------------------------- AllGather ----

struct TreeEdge {
    int parent, child, link, depth;
    int64_t step;
};

class AllGatherAllocator : public Adapter {
public:
    AllGatherAllocator(const Graph& graph, double tt)
        : graph_(graph), tt_(tt), loads_(graph.m, 0.0), counts_(graph.m, 0),
          edges_(graph.n), cand_(static_cast<size_t>(graph.n) * graph.n, -1.0) {}

    const Graph& graph() const override { return graph_; }
    const std::vector<int64_t>& metric() const override { return counts_; }
    std::vector<int> tags() const override {
        std::vector<int> result(graph_.n);
        for (int tag = 0; tag < graph_.n; ++tag) result[tag] = tag;
        return result;
    }
    bool uses(int tag, int link) const override {
        for (const TreeEdge& edge : edges_[tag]) {
            if (edge.link == link) return true;
        }
        return false;
    }
    void remove(int tag) override {
        for (const TreeEdge& edge : edges_[tag]) {
            loads_[edge.link] -= tt_;
            counts_[edge.link] -= 1;
        }
        edges_[tag].clear();
    }
    void reroute(const std::vector<int>& tags) override {
        int produced = record(tags, 1.0, 100.0, 1.0, false, next_step_);
        next_step_ += produced;
    }
    void snapshot() override {
        snap_loads_ = loads_; snap_counts_ = counts_; snap_edges_ = edges_; snap_next_ = next_step_;
    }
    void restore() override {
        loads_ = snap_loads_; counts_ = snap_counts_; edges_ = snap_edges_; next_step_ = snap_next_;
    }
    std::vector<int> signature(int tag) const override {
        std::vector<int> result;
        for (const TreeEdge& edge : edges_[tag]) result.push_back(edge.link);
        std::sort(result.begin(), result.end());  // frozenset semantics
        return result;
    }

    bool failed() const { return failed_; }

    // Greedy allocation of the given tags on top of the current ledgers.
    // Returns the number of edges produced; steps are base + sweep index.
    int record(std::vector<int> tags, double alpha, double beta, double gamma, bool long_first,
               int64_t base) {
        std::sort(tags.begin(), tags.end());
        struct State {
            int tag, source, n_remaining;
            std::vector<char> in_tree, remaining, branch;
            std::vector<double> node_cost;
            std::vector<int> depth;
            std::vector<TreeEdge> edges;
        };
        std::vector<State> states;
        states.reserve(tags.size());
        for (int tag : tags) {
            State st{tag, tag, graph_.n - 1,
                     std::vector<char>(graph_.n, 0), std::vector<char>(graph_.n, 1), std::vector<char>(graph_.n, 0),
                     std::vector<double>(graph_.n, 0.0), std::vector<int>(graph_.n, 0), {}};
            st.in_tree[tag] = 1;
            st.remaining[tag] = 0;
            st.branch[tag] = 1;
            for (int t = 0; t < graph_.n; ++t) {
                if (t != tag && std::isinf(graph_.d(tag, t))) { failed_ = true; return 0; }
            }
            states.push_back(std::move(st));
        }
        auto remainingCost = [&](const State& st) {
            if (st.n_remaining == 0) return 0.0;
            double worst = 0.0;
            bool any = false;
            for (int t = 0; t < graph_.n; ++t) {
                if (!st.remaining[t]) continue;
                double best = std::numeric_limits<double>::infinity();
                for (int b = 0; b < graph_.n; ++b) {
                    if (st.branch[b]) best = std::min(best, graph_.d(b, t));
                }
                if (!any || best > worst) worst = best;
                any = true;
            }
            return worst;
        };
        std::vector<State*> active;
        for (State& st : states) active.push_back(&st);
        int64_t local_step = 0;
        int produced = 0;
        while (!active.empty()) {
            std::vector<std::pair<double, State*>> keyed;
            keyed.reserve(active.size());
            for (State* st : active) keyed.emplace_back(remainingCost(*st), st);
            std::stable_sort(keyed.begin(), keyed.end(), [&](const auto& a, const auto& b) {
                double ka = long_first ? -a.first : a.first;
                double kb = long_first ? -b.first : b.first;
                if (ka != kb) return ka < kb;
                return a.second->tag < b.second->tag;
            });
            active.clear();
            for (auto& item : keyed) active.push_back(item.second);
            std::vector<State*> sweep = active;
            bool made_progress = false;
            for (State* st : sweep) {
                if (st->n_remaining == 0) {
                    active.erase(std::find(active.begin(), active.end(), st));
                    continue;
                }
                int parent = -1, child = -1;
                if (!choose(*st, alpha, beta, gamma, parent, child)) { failed_ = true; return produced; }
                add(*st, parent, child, base + local_step);
                ++local_step;
                ++produced;
                made_progress = true;
                if (st->n_remaining == 0) active.erase(std::find(active.begin(), active.end(), st));
            }
            if (!made_progress) { failed_ = true; return produced; }
        }
        for (State& st : states) edges_[st.tag] = std::move(st.edges);
        return produced;
    }

    int32_t emit(BaldEdgeC* out, int32_t capacity, int32_t* count) const {
        struct Item { int64_t step; int tag; int depth; int parent, child; };
        std::vector<Item> items;
        for (int tag = 0; tag < graph_.n; ++tag) {
            for (const TreeEdge& edge : edges_[tag]) {
                items.push_back(Item{edge.step, tag, edge.depth, edge.parent, edge.child});
            }
        }
        std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
            if (a.step != b.step) return a.step < b.step;
            if (a.tag != b.tag) return a.tag < b.tag;
            return a.depth < b.depth;
        });
        if (static_cast<int32_t>(items.size()) > capacity) return BALD_CAPACITY;
        for (size_t i = 0; i < items.size(); ++i) {
            out[i] = BaldEdgeC{graph_.ids[items[i].tag], graph_.ids[items[i].parent],
                               graph_.ids[items[i].child], items[i].depth};
        }
        *count = static_cast<int32_t>(items.size());
        return BALD_OK;
    }

    void fillLoadStats(BaldStatsC& stats) const {
        int64_t max_count = 0; double max_load = 0.0, total = 0.0;
        for (int l = 0; l < graph_.m; ++l) {
            max_count = std::max(max_count, counts_[l]);
            max_load = std::max(max_load, loads_[l]);
            total += loads_[l];
        }
        stats.max_count = max_count; stats.max_load = max_load; stats.total_load = total;
    }

    void setNextStep(int64_t step) { next_step_ = step; }

private:
    template <class State>
    bool choose(const State& st, double alpha, double beta, double gamma, int& out_parent, int& out_child) {
        std::vector<std::pair<int, int>> touched;
        for (int branch = 0; branch < graph_.n; ++branch) {
            if (!st.branch[branch]) continue;
            for (int target = 0; target < graph_.n; ++target) {
                if (!st.remaining[target]) continue;
                for (int v : graph_.next_hops[branch][target]) {
                    if (st.in_tree[v]) continue;
                    double nd = graph_.d(v, target);
                    double& slot = cand_[static_cast<size_t>(branch) * graph_.n + v];
                    if (slot < 0.0) { slot = nd; touched.emplace_back(branch, v); }
                    else if (nd < slot) slot = nd;
                }
            }
        }
        bool found = false;
        double b_pv = 0, b_nd = 0, b_tc = 0; int64_t b_count = 0; int b_rem = 0, b_branch = -1, b_v = -1;
        for (auto [branch, v] : touched) {
            double nd = cand_[static_cast<size_t>(branch) * graph_.n + v];
            int link = graph_.linkOf(branch, v);
            double tree_cost = st.node_cost[branch];
            double pv = alpha * tree_cost + beta * loads_[link] + gamma * nd;
            int64_t count = counts_[link];
            int rem = st.remaining[v] ? 0 : 1;
            bool better;
            if (!found) better = true;
            else if (pv != b_pv) better = pv < b_pv;
            else if (count != b_count) better = count < b_count;
            else if (rem != b_rem) better = rem < b_rem;
            else if (nd != b_nd) better = nd < b_nd;
            else if (tree_cost != b_tc) better = tree_cost < b_tc;
            else if (graph_.ids[branch] != graph_.ids[b_branch]) better = graph_.ids[branch] < graph_.ids[b_branch];
            else better = graph_.ids[v] < graph_.ids[b_v];
            if (better) { found = true; b_pv = pv; b_count = count; b_rem = rem; b_nd = nd; b_tc = tree_cost; b_branch = branch; b_v = v; }
        }
        for (auto [branch, v] : touched) cand_[static_cast<size_t>(branch) * graph_.n + v] = -1.0;
        out_parent = b_branch;
        out_child = b_v;
        return found;
    }

    template <class State>
    void add(State& st, int parent, int child, int64_t step) {
        int link = graph_.linkOf(parent, child);
        st.in_tree[child] = 1;
        if (st.remaining[child]) { st.remaining[child] = 0; --st.n_remaining; }
        st.node_cost[child] = st.node_cost[parent] + tt_;
        st.depth[child] = st.depth[parent] + 1;
        loads_[link] += tt_;
        counts_[link] += 1;
        for (int node = 0; node < graph_.n; ++node) {
            if (!st.in_tree[node]) { st.branch[node] = 0; continue; }
            bool has_unvisited = false;
            for (const Edge& e : graph_.adj[node]) {
                if (!st.in_tree[e.dst]) { has_unvisited = true; break; }
            }
            st.branch[node] = has_unvisited ? 1 : 0;
        }
        st.edges.push_back(TreeEdge{parent, child, link, st.depth[child], step});
    }

    const Graph& graph_;
    double tt_;
    std::vector<double> loads_;
    std::vector<int64_t> counts_;
    std::vector<std::vector<TreeEdge>> edges_;
    std::vector<double> cand_;
    int64_t next_step_ = 0;
    bool failed_ = false;
    std::vector<double> snap_loads_;
    std::vector<int64_t> snap_counts_;
    std::vector<std::vector<TreeEdge>> snap_edges_;
    int64_t snap_next_ = 0;
};

}  // namespace
}  // namespace bald
}  // namespace meshsim

using namespace meshsim::bald;

extern "C" int32_t bald_alltoall_route(
    int32_t n_nodes, const int32_t* nodes, int32_t n_links, const BaldLinkC* links,
    int32_t n_pairs, const BaldPairC* pairs, double bandwidth, double latency,
    double alpha, double beta, double gamma, int32_t iterations, uint64_t seed, int32_t acceptance,
    BaldEdgeC* out_edges, int32_t capacity, int32_t* out_count, BaldStatsC* stats) {
    auto started = std::chrono::steady_clock::now();
    if (n_nodes <= 0 || n_pairs <= 0 || bandwidth <= 0.0 || !stats || !out_count) return BALD_BAD_INPUT;
    if (acceptance < 0 || acceptance > 1) return BALD_BAD_INPUT;
    *stats = BaldStatsC{};
    int64_t profile_bits = 1;
    for (int32_t i = 0; i < n_pairs; ++i) profile_bits = std::max(profile_bits, pairs[i].bits);
    Graph graph;
    if (!graph.build(n_nodes, nodes, n_links, links, transferTime(profile_bits, bandwidth, latency))) {
        return BALD_BAD_INPUT;
    }
    std::vector<AllToAllAllocator::Pair> items;
    items.reserve(n_pairs);
    for (int32_t i = 0; i < n_pairs; ++i) {
        auto su = graph.index.find(pairs[i].src);
        auto sv = graph.index.find(pairs[i].dst);
        if (su == graph.index.end() || sv == graph.index.end() || pairs[i].bits <= 0 || su == sv) return BALD_BAD_INPUT;
        items.push_back({su->second, sv->second, pairs[i].bits, transferTime(pairs[i].bits, bandwidth, latency)});
    }
    for (int32_t i = 1; i < n_pairs; ++i) {
        const auto& a = pairs[i - 1]; const auto& b = pairs[i];
        if (a.src > b.src || (a.src == b.src && a.dst >= b.dst)) return BALD_BAD_INPUT;  // sorted, unique
    }
    AllToAllAllocator allocator(graph, std::move(items));
    if (!allocator.allPairsReachable()) return BALD_UNREACHABLE;
    std::vector<int> all(allocator.pairCount());
    for (int tag = 0; tag < allocator.pairCount(); ++tag) all[tag] = tag;
    allocator.route(all, alpha, beta, gamma, true);
    if (allocator.failed()) return BALD_NO_PROGRESS;
    if (iterations > 0) iterateBacktracking(allocator, n_nodes, iterations, seed, allocator.pairCount(), *stats, acceptance);
    if (allocator.failed()) return BALD_NO_PROGRESS;
    allocator.fillLoadStats(*stats);
    int32_t status = allocator.emit(out_edges, capacity, out_count);
    stats->solver_time_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - started).count();
    return status;
}

extern "C" int32_t bald_allgather_route(
    int32_t n_nodes, const int32_t* nodes, int32_t n_links, const BaldLinkC* links,
    int64_t chunk_bits, double bandwidth, double latency,
    double alpha, double beta, double gamma, int32_t iterations, uint64_t seed, int32_t acceptance,
    BaldEdgeC* out_edges, int32_t capacity, int32_t* out_count, BaldStatsC* stats) {
    auto started = std::chrono::steady_clock::now();
    if (n_nodes < 2 || bandwidth <= 0.0 || !stats || !out_count) return BALD_BAD_INPUT;
    if (acceptance < 0 || acceptance > 1) return BALD_BAD_INPUT;
    *stats = BaldStatsC{};
    double tt = transferTime(chunk_bits, bandwidth, latency);
    Graph graph;
    if (!graph.build(n_nodes, nodes, n_links, links, tt)) return BALD_BAD_INPUT;
    AllGatherAllocator allocator(graph, tt);
    std::vector<int> all(n_nodes);
    for (int tag = 0; tag < n_nodes; ++tag) all[tag] = tag;
    int produced = allocator.record(all, alpha, beta, gamma, true, 0);
    if (allocator.failed()) return BALD_UNREACHABLE;
    allocator.setNextStep(produced);
    if (iterations > 0) iterateBacktracking(allocator, n_nodes, iterations, seed, n_nodes, *stats, acceptance);
    if (allocator.failed()) return BALD_NO_PROGRESS;
    allocator.fillLoadStats(*stats);
    int32_t status = allocator.emit(out_edges, capacity, out_count);
    stats->solver_time_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - started).count();
    return status;
}
