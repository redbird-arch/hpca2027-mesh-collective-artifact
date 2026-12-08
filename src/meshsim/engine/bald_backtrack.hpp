#pragma once
// Native BALD allocator with BusyBarn backtracking (C ABI for ctypes).
//
// Mirrors app/alltoall_algorithms/bald.py, app/allgather_algorithms/bald.py
// and app/alltoall_algorithms/bald_backtrack.py operation for operation:
// same greedy sweep order, same candidate priority tuples, same xorshift64*
// generator (seed 123), same acceptance rule. Python and C therefore produce
// identical routes; the equivalence test lives in
// app/collective_algorithms/audit/s10_bald_native_equivalence.py.
//
// Build without -ffast-math and with -ffp-contract=off so the double
// arithmetic matches CPython exactly.

#include <cstdint>

extern "C" {

struct BaldLinkC {
    int32_t src;
    int32_t dst;
    int32_t link_id;
};

struct BaldPairC {
    int32_t src;
    int32_t dst;
    int64_t bits;
};

struct BaldEdgeC {
    int32_t tag;
    int32_t parent;
    int32_t child;
    int32_t depth;
};

struct BaldStatsC {
    int32_t iterations;
    int32_t rounds;
    int32_t accepted;
    int32_t rejected;
    int64_t initial_max;
    int64_t final_max;
    int32_t final_max_links;
    uint64_t seed;
    int32_t acceptance;   // 0 = BusyBarn rule, 1 = lexicographic
    int64_t max_count;
    double max_load;
    double total_load;
    double solver_time_us;
};

enum BaldStatus : int32_t {
    BALD_OK = 0,
    BALD_BAD_INPUT = 1,
    BALD_UNREACHABLE = 2,
    BALD_CAPACITY = 3,
    BALD_NO_PROGRESS = 4,
};

// Destination-specific shortest paths for AllToAll(V). ``links`` must be the
// alive directed links in link_id order; ``pairs`` are (src, dst, bits) with
// unique endpoints. Output edges are in final allocation-step order; the
// depth field is the hop index within the pair's path (1-based).
int32_t bald_alltoall_route(
    int32_t n_nodes, const int32_t* nodes,
    int32_t n_links, const BaldLinkC* links,
    int32_t n_pairs, const BaldPairC* pairs,
    double bandwidth, double latency,
    double alpha, double beta, double gamma,
    int32_t iterations, uint64_t seed, int32_t acceptance,
    BaldEdgeC* out_edges, int32_t capacity, int32_t* out_count,
    BaldStatsC* stats);

// One multicast tree per alive node carrying ``chunk_bits``. Output edges
// are in final allocation-step order with tree depth (1-based).
int32_t bald_allgather_route(
    int32_t n_nodes, const int32_t* nodes,
    int32_t n_links, const BaldLinkC* links,
    int64_t chunk_bits, double bandwidth, double latency,
    double alpha, double beta, double gamma,
    int32_t iterations, uint64_t seed, int32_t acceptance,
    BaldEdgeC* out_edges, int32_t capacity, int32_t* out_count,
    BaldStatsC* stats);

}  // extern "C"
