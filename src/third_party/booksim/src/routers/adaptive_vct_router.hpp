#ifndef MESHSIM_ADAPTIVE_VCT_ROUTER_HPP
#define MESHSIM_ADAPTIVE_VCT_ROUTER_HPP

#include "router.hpp"
#include <deque>
#include <map>
#include <tuple>
#include <set>

// Whole-packet VC reservation with flit-serial links. Normal packets may stream;
// SWAP/DRAIN only relocate complete packets after in-flight transfers finish.
class AdaptiveVctRouter : public Router {
    struct Slot {
        std::deque<Flit *> flits;
        int pid = -1, dest = -1, state = -1, received = 0, size = 0;
        int ready = 0, available = 0;
        bool reserved = false, locked = false, complete = false;
    };
    struct Transmission {
        int input = -1, busy_input = -1, vc = -1, target_vc = -1, state = -1;
        int target_input = -1, start = 0, kind = 0;
        std::deque<Flit *> detached;
        bool active = false;
    };
    struct Choice { int port, state, vc; };
    int vcs_, capacity_, pipeline_, pointer_ = 0, rr_ = 0;
    std::vector<std::vector<Slot> > slots_;
    std::vector<Transmission> tx_;
    std::vector<std::deque<std::pair<int, int> > > credits_;
    std::vector<long long> link_flits_;
    long long normal_hops_ = 0, recovered_hops_ = 0, blocked_ = 0;
    long long adaptive_choices_ = 0, occupancy_sum_ = 0, congestion_selections_ = 0;
    int peak_occupancy_ = 0;

    static std::vector<AdaptiveVctRouter *> routers_;
    static std::map<std::tuple<int,int,int>, std::vector<Choice> > routes_;
    static std::set<std::pair<int,int> > links_;
    static std::map<std::pair<int,int>, int> drain_turns_;
    static std::string mode_, selector_, stats_path_, events_path_;
    static bool recovery_enabled_;
    static int link_latency_;
    static int epoch_, full_every_, swap_period_, max_cycles_, packet_limit_;
    static int next_drain_, drain_remaining_, drain_round_, drain_wait_;
    static int swap_busy_, last_step_, seed_, sample_every_;
    static long long swaps_, swap_requests_, swap_nacks_, drain_steps_, full_drains_;
    static void load(const Configuration &config);
    static void step();
    static void drain_step(int now);
    static void swap_step(int now);
    static void event(const std::string &kind, int router, int peer, int pid, int other = -1);
    static bool in_flight();
    static void write_stats();

    AdaptiveVctRouter *neighbor(int output) const;
    bool ready(int input, int vc, int now, bool complete = false) const;
    std::vector<Choice> choices(const Slot &slot) const;
    std::vector<int> target_vcs(const Choice &choice, int input, int vc) const;
    void normal_step(int now, bool eject_only);
    void start_normal(int input, int vc, const Choice &choice, int target_vc, int now);
    std::deque<Flit *> detach(int input, int vc, int now);
    void reserve(int input, int vc, int pid);
    void start_recovery(int source_input, int output, std::deque<Flit *> packet, int target_input,
                        int target_vc, int start, int kind);
    void advance_pointer(int input, int vc);
    virtual void _InternalStep();
public:
    AdaptiveVctRouter(const Configuration &config, Module *parent,
                      const std::string &name, int id, int inputs, int outputs);
    virtual ~AdaptiveVctRouter();
    virtual void ReadInputs();
    virtual void WriteOutputs();
    virtual void Display(std::ostream &os = std::cout) const;
    virtual int GetUsedCredit(int output) const;
    virtual int GetBufferOccupancy(int input) const;
    virtual std::vector<int> UsedCredits() const;
    virtual std::vector<int> FreeCredits() const;
    virtual std::vector<int> MaxCredits() const;
#ifdef TRACK_BUFFERS
    virtual int GetUsedCreditForClass(int output, int cl) const;
    virtual int GetBufferOccupancyForClass(int input, int cl) const;
#endif
};
#endif
