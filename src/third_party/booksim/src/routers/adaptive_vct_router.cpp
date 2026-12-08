#include "adaptive_vct_router.hpp"
#include "globals.hpp"
#include "random_utils.hpp"
#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>

using namespace std;
vector<AdaptiveVctRouter *> AdaptiveVctRouter::routers_;
map<tuple<int,int,int>, vector<AdaptiveVctRouter::Choice> > AdaptiveVctRouter::routes_;
set<pair<int,int> > AdaptiveVctRouter::links_;
map<pair<int,int>, int> AdaptiveVctRouter::drain_turns_;
string AdaptiveVctRouter::mode_, AdaptiveVctRouter::selector_, AdaptiveVctRouter::stats_path_, AdaptiveVctRouter::events_path_;
bool AdaptiveVctRouter::recovery_enabled_;
int AdaptiveVctRouter::link_latency_;
int AdaptiveVctRouter::epoch_, AdaptiveVctRouter::full_every_, AdaptiveVctRouter::swap_period_, AdaptiveVctRouter::max_cycles_, AdaptiveVctRouter::packet_limit_;
int AdaptiveVctRouter::next_drain_, AdaptiveVctRouter::drain_remaining_, AdaptiveVctRouter::drain_round_, AdaptiveVctRouter::drain_wait_;
int AdaptiveVctRouter::swap_busy_, AdaptiveVctRouter::last_step_, AdaptiveVctRouter::seed_, AdaptiveVctRouter::sample_every_;
long long AdaptiveVctRouter::swaps_, AdaptiveVctRouter::swap_requests_, AdaptiveVctRouter::swap_nacks_, AdaptiveVctRouter::drain_steps_, AdaptiveVctRouter::full_drains_;

void AdaptiveVctRouter::load(const Configuration &config) {
    if(config.GetStr("topology") != "mesh" || config.GetInt("n") != 2 ||
       config.GetInt("subnets") != 1 || config.GetInt("classes") != 1 ||
       config.GetInt("injection_ports") != 1 || config.GetInt("multicast_enabled") != 0 ||
       config.GetInt("wait_for_tail_credit") != 1 || config.GetFloat("internal_speedup") != 1.0 ||
       config.GetInt("input_speedup") != 1 || config.GetInt("output_speedup") != 1)
        throw runtime_error("adaptive_vct requires 2D mesh, one subnet/class/NI, unicast, tail credits, internal_speedup=1");
    mode_ = config.GetStr("adaptive_algorithm");
    selector_ = config.GetStr("adaptive_selector");
    if(mode_ != "fate" && mode_ != "sfft" && mode_ != "swap" && mode_ != "drain" && mode_ != "scheduled")
        throw runtime_error("unknown adaptive algorithm");
    if(selector_ != "credit" && selector_ != "random") throw runtime_error("unknown adaptive selector");
    recovery_enabled_ = config.GetInt("adaptive_recovery") != 0;
    link_latency_ = config.GetInt("adaptive_link_latency");
    epoch_ = config.GetInt("adaptive_epoch");
    full_every_ = config.GetInt("adaptive_full_every");
    swap_period_ = config.GetInt("adaptive_swap_period");
    max_cycles_ = config.GetInt("adaptive_max_cycles");
    packet_limit_ = config.GetInt("adaptive_packet_flits");
    seed_ = config.GetInt("seed");
    sample_every_ = config.GetInt("adaptive_sample_every");
    stats_path_ = config.GetStr("adaptive_stats");
    events_path_ = config.GetStr("adaptive_events");
    if(events_path_ == "none") events_path_.clear();
    if(epoch_ < 1 || full_every_ < 1 || swap_period_ < 1 || max_cycles_ < 1 || packet_limit_ < 1)
        throw runtime_error("adaptive timing parameters must be positive");
    int swap_bound = 2*(5*config.GetInt("num_vcs")+config.GetInt("adaptive_router_latency")+config.GetInt("adaptive_link_latency"))+packet_limit_;
    if(mode_ == "swap" && swap_period_ < swap_bound) throw runtime_error("SWAP period violates paper livelock bound");
    if(mode_ == "sfft" && config.GetInt("num_vcs") != 2)
        throw runtime_error("SF-FT uses exactly two channel classes");
    if(packet_limit_ > config.GetInt("vc_buf_size")) throw runtime_error("VCT packet exceeds VC capacity");
    routes_.clear(); links_.clear(); drain_turns_.clear(); routers_.clear();
    ifstream file(config.GetStr("adaptive_table").c_str());
    string tag;
    file >> tag;
    if(tag != "ADAPTIVE_V1") throw runtime_error("invalid adaptive routing table header");
    int count = 0;
    while(file >> tag) {
        if(tag == "N") { file >> count; routers_.resize(count, nullptr); }
        else if(tag == "E") { int a,b; file >> a >> b; links_.insert(make_pair(a,b)); }
        else if(tag == "R") {
            int r,s,d,p,t,v; file >> r >> s >> d >> p >> t >> v;
            routes_[make_tuple(r,s,d)].push_back(Choice{p,t,v});
        } else if(tag == "D") { int r,i,o; file >> r >> i >> o; drain_turns_[make_pair(r,i)] = o; }
        else throw runtime_error("unknown adaptive table record: " + tag);
        if(!file) throw runtime_error("truncated adaptive table");
    }
    if(count != gKvec[0]*gKvec[1]) throw runtime_error("table dimensions do not match mesh");
    next_drain_ = epoch_; drain_remaining_ = drain_round_ = drain_wait_ = 0;
    swap_busy_ = 0; last_step_ = -1;
    swaps_ = swap_requests_ = swap_nacks_ = drain_steps_ = full_drains_ = 0;
    if(!events_path_.empty()) { ofstream out(events_path_.c_str()); }
}

AdaptiveVctRouter::AdaptiveVctRouter(const Configuration &config, Module *parent,
    const string &name, int id, int inputs, int outputs) : Router(config,parent,name,id,inputs,outputs) {
    if(id == 0) load(config);
    if(id >= (int)routers_.size()) throw runtime_error("adaptive router ID outside table");
    routers_[id] = this;
    vcs_ = config.GetInt("num_vcs"); capacity_ = config.GetInt("vc_buf_size");
    pipeline_ = config.GetInt("adaptive_router_latency");
    if(vcs_ < 1 || pipeline_ < 1) throw runtime_error("invalid adaptive router resources");
    slots_.resize(inputs, vector<Slot>(vcs_));
    tx_.resize(outputs); credits_.resize(inputs); link_flits_.resize(outputs,0);
#ifdef TRACK_FLOWS
    for(int c=0;c<_classes;++c) { _stored_flits[c].assign(inputs,0); _active_packets[c].assign(inputs,0); }
#endif
}

AdaptiveVctRouter::~AdaptiveVctRouter() {
    if(_id == 0) write_stats();
    routers_[_id] = nullptr;
}

AdaptiveVctRouter *AdaptiveVctRouter::neighbor(int output) const {
    if(output < 0 || output >= 4) return nullptr;
    const Router *r = _output_channels[output]->GetSink();
    if(!r || !links_.count(make_pair(_id,r->GetID()))) return nullptr;
    return routers_[r->GetID()];
}

void AdaptiveVctRouter::ReadInputs() {
    int now = GetSimTime();
    for(int i=0;i<_inputs;++i) {
        Flit *f = _input_channels[i]->Receive();
        if(!f) continue;
        int actual = f->adaptive_input >= 0 ? f->adaptive_input : i;
        f->adaptive_input = -1;
        if(actual < 0 || actual >= _inputs || f->vc < 0 || f->vc >= vcs_)
            throw runtime_error("invalid adaptive input or VC");
        Slot &slot = slots_[actual][f->vc];
        if(f->head) {
            if(slot.pid != -1 && slot.pid != f->pid) throw runtime_error("two packets occupy one adaptive VC");
            if(f->adaptive_size <= 0 || f->adaptive_size > packet_limit_ || f->IsMulticast())
                throw runtime_error("adaptive router packet has invalid size or multicast destinations");
            slot.pid = f->pid; slot.dest = f->dest; slot.state = f->adaptive_state;
            slot.size = f->adaptive_size; slot.ready = now+pipeline_;
            slot.reserved = true;
            if(f->adaptive_swap_forward) pointer_ = actual*vcs_+f->vc;
        }
        if(slot.pid != f->pid) throw runtime_error("body flit has no matching head");
        slot.flits.push_back(f); ++slot.received;
        if((int)slot.flits.size() > capacity_ || slot.received > slot.size)
            throw runtime_error("adaptive VC overflow");
        if(f->tail) {
            if(slot.received != slot.size) throw runtime_error("adaptive packet length mismatch");
            slot.complete = true;
        }
    }
    for(int o=0;o<_outputs;++o) {
        Credit *c = _output_credits[o]->Receive();
        if(c) c->Free(); // network reservations use delayed whole-packet credits
    }
}

bool AdaptiveVctRouter::ready(int input, int vc, int now, bool complete) const {
    const Slot &s = slots_[input][vc];
    return s.pid >= 0 && !s.locked && !s.flits.empty() && s.flits.front()->head &&
           s.ready <= now && (!complete || s.complete);
}

vector<AdaptiveVctRouter::Choice> AdaptiveVctRouter::choices(const Slot &s) const {
    if(s.dest == _id) return vector<Choice>(1,Choice{4,-1,-1});
    auto it = routes_.find(make_tuple(_id,s.state,s.dest));
    if(it == routes_.end()) throw runtime_error("missing adaptive route at router " + to_string(_id) + " state " + to_string(s.state) + " destination " + to_string(s.dest));
    return it->second;
}

vector<int> AdaptiveVctRouter::target_vcs(const Choice &c, int input, int vc) const {
    if(c.vc >= 0) return vector<int>(1,c.vc);
    vector<int> result;
    if(mode_ == "drain") {
        // Escape VC 0 is sticky; every non-escape packet can request it.
        if(input < 4 && vc == 0) return vector<int>(1,0);
        for(int v=1;v<vcs_;++v) result.push_back(v);
        result.push_back(0);
    } else for(int v=0;v<vcs_;++v) result.push_back(v);
    return result;
}

void AdaptiveVctRouter::reserve(int input, int vc, int pid) {
    Slot &s = slots_[input][vc];
    if(s.reserved || s.pid >= 0 || !s.flits.empty()) throw runtime_error("double reservation");
    s.reserved = true; s.pid = pid;
}

void AdaptiveVctRouter::advance_pointer(int input, int vc) {
    if(pointer_ == input*vcs_+vc) pointer_ = (pointer_+1) % (4*vcs_);
}

void AdaptiveVctRouter::start_normal(int input, int vc, const Choice &c, int target_vc, int now) {
    Slot &s = slots_[input][vc];
    if(c.port < 4) neighbor(c.port)->reserve(c.port^1,target_vc,s.pid);
    Transmission &t = tx_[c.port];
    t.active = true; t.input = input; t.vc = vc; t.target_vc = target_vc;
    t.state = c.state; t.target_input = -1; t.start = now; t.kind = 0;
    s.locked = true;
    advance_pointer(input,vc);
    if(c.port < 4) { ++normal_hops_; event("normal",_id,neighbor(c.port)->_id,s.pid,c.port); }
}

void AdaptiveVctRouter::normal_step(int now, bool eject_only) {
    set<int> granted_inputs;
    // A physical input drives at most one output in a cycle (speedup=1).
    for(const auto &t : tx_) if(t.active) {
        if(t.input >= 0) granted_inputs.insert(t.input);
        if(t.busy_input >= 0) granted_inputs.insert(t.busy_input);
    }
    int total = _inputs*vcs_;
    for(int k=0;k<total;++k) {
        int pos = (rr_+k)%total, i=pos/vcs_, v=pos%vcs_;
        if(granted_inputs.count(i) || !ready(i,v,now)) continue;
        Slot &s = slots_[i][v];
        if(eject_only && s.dest != _id) continue;
        vector<Choice> candidates = choices(s);
        vector<pair<Choice,int> > viable;
        int best = 2147483647, worst = -1;
        for(const auto &c : candidates) {
            if(tx_[c.port].active) continue;
            if(c.port == 4) { viable.push_back(make_pair(c,v)); break; }
            AdaptiveVctRouter *next = neighbor(c.port);
            if(!next) throw runtime_error("routing table uses failed or boundary link");
            int score = selector_ == "credit" ? GetUsedCredit(c.port) : 0;
            for(int target : target_vcs(c,i,v)) {
                Slot &dst = next->slots_[c.port^1][target];
                if(dst.reserved || dst.pid >= 0 || dst.available > now) continue;
                worst = max(worst,score);
                if(score < best) { best = score; viable.clear(); }
                if(score == best) viable.push_back(make_pair(c,target));
                break;
            }
        }
        if(viable.empty()) { ++blocked_; continue; }
        if(viable.size() > 1) ++adaptive_choices_;
        if(worst > best) ++congestion_selections_;
        auto selected = viable[RandomInt((int)viable.size()-1)];
        start_normal(i,v,selected.first,selected.second,now);
        granted_inputs.insert(i);
    }
    rr_ = (rr_+1)%total;
}

void AdaptiveVctRouter::WriteOutputs() {
    int now = GetSimTime();
    for(int o=0;o<_outputs;++o) {
        Transmission &t = tx_[o];
        if(!t.active || t.start > now) continue;
        deque<Flit *> &q = t.input >= 0 ? slots_[t.input][t.vc].flits : t.detached;
        if(q.empty()) continue; // a streaming tail has not arrived yet
        Flit *f=q.front(); q.pop_front();
        if(t.input >= 4) credits_[t.input].push_back(make_pair(now+_credit_delay,t.vc));
        if(o < 4) ++f->hops;
        f->vc = t.target_vc; f->adaptive_state = t.state;
        f->adaptive_input = t.target_input;
        f->adaptive_swap_forward = t.kind == 1;
        bool tail = f->tail;
        _output_channels[o]->Send(f); ++link_flits_[o];
        if(tail) {
            if(!q.empty()) throw runtime_error("flits after adaptive packet tail");
            if(t.input >= 0) {
                Slot &s=slots_[t.input][t.vc];
                s=Slot(); s.available=now+_input_channels[t.input]->GetLatency()+_credit_delay;
            }
            t=Transmission();
        }
    }
    for(int i=0;i<_inputs;++i) {
        if(credits_[i].empty() || credits_[i].front().first > now) continue;
        Credit *c=Credit::New(); c->vc.insert(credits_[i].front().second);
        credits_[i].pop_front(); _input_credits[i]->Send(c);
    }
}

bool AdaptiveVctRouter::in_flight() {
    for(auto r : routers_) {
        for(const auto &t : r->tx_) if(t.active) return true;
        for(const auto &port : r->slots_) for(const auto &s : port)
            if(s.reserved && (!s.complete || s.ready>GetSimTime())) return true;
    }
    return false;
}

// Recovery only detaches complete network packets. Injection queues are outside
// the channel dependency cycle and continue to obey ordinary injection credits.
deque<Flit *> AdaptiveVctRouter::detach(int input, int vc, int now) {
    Slot &s=slots_[input][vc];
    if(input >= 4 || !s.complete || s.locked) throw runtime_error("invalid recovery packet");
    deque<Flit *> result; result.swap(s.flits);
    s=Slot(); s.available=now+_input_channels[input]->GetLatency()+_credit_delay;
    advance_pointer(input,vc);
    return result;
}

void AdaptiveVctRouter::start_recovery(int source_input, int output, deque<Flit *> packet, int target_input,
    int target_vc, int start, int kind) {
    if(tx_[output].active || packet.empty()) throw runtime_error("invalid recovery output reservation");
    Transmission &t=tx_[output]; t.active=true; t.start=start; t.target_input=target_input;
    t.target_vc=target_vc; t.state=-1; t.kind=kind; t.busy_input=source_input; t.detached.swap(packet);
    ++recovered_hops_;
}

void AdaptiveVctRouter::drain_step(int now) {
    // First take every packet out; then reserve the permutation's destinations.
    // Serial extraction/reservation would falsely report full buffers on cycles.
    struct Move { AdaptiveVctRouter *r; int input, out; deque<Flit *> packet; };
    vector<Move> moves;
    for(const auto &entry : drain_turns_) {
        auto r=routers_[entry.first.first]; int i=entry.first.second, o=entry.second;
        if(r->slots_[i][0].pid >= 0) {
            if(!r->ready(i,0,now,true)) throw runtime_error("DRAIN began before pre-drain completed");
            moves.push_back(Move{r,i,o,r->detach(i,0,now)});
        }
    }
    for(auto &m : moves) {
        auto next=m.r->neighbor(m.out);
        if(!next) throw runtime_error("DRAIN turn uses missing link");
        next->reserve(m.out^1,0,m.packet.front()->pid);
        event("drain",m.r->_id,next->_id,m.packet.front()->pid);
        m.r->start_recovery(m.input,m.out,std::move(m.packet),-1,0,now,3);
    }
    ++drain_steps_;
    drain_wait_=now+packet_limit_+routers_[0]->pipeline_+2;
}

void AdaptiveVctRouter::swap_step(int now) {
    if(now < swap_busy_) return;
    int n=(int)routers_.size();
    // Round-robin router slots: each router receives one opportunity per period.
    int spacing=max(packet_limit_+3*link_latency_+3,(swap_period_+n-1)/n);
    if(now % spacing) return;
    auto r=routers_[(now/spacing)%n];
    int count=4*r->vcs_;
    for(int k=0;k<count;++k) {
        int pos=(r->pointer_+k)%count, i=pos/r->vcs_, v=pos%r->vcs_;
        if(!r->ready(i,v,now,true) || r->slots_[i][v].dest==r->_id) continue;
        r->pointer_=pos;
        Slot &s=r->slots_[i][v];
        vector<Choice> options=r->choices(s);
        // Select among current minimal routes using the configured live metric.
        for(int j=(int)options.size()-1;j>0;--j) swap(options[j],options[RandomInt(j)]);
        if(selector_=="credit") stable_sort(options.begin(),options.end(),[r](const Choice &a,const Choice &b){return r->GetUsedCredit(a.port)<r->GetUsedCredit(b.port);});
        for(const auto &c : options) {
            if(c.port>=4) continue;
            ++swap_requests_;
            auto next=r->neighbor(c.port); int in=c.port^1;
            bool full=true;
            for(int z=0;z<r->vcs_;++z) if(!next->slots_[in][z].reserved) full=false;
            if(!full || r->tx_[c.port].active || next->tx_[in].active || !next->ready(in,v,now,true)) {++swap_nacks_;continue;}
            // Reserve both physical inputs as well as both links for the exchange.
            bool conflict=false;
            for(const auto &t:r->tx_) if(t.active && t.input==i) conflict=true;
            for(const auto &t:next->tx_) if(t.active && t.input==in) conflict=true;
            if(conflict) {++swap_nacks_;continue;}
            int pid=s.pid, back=next->slots_[in][v].pid;
            auto fwd=r->detach(i,v,now), rev=next->detach(in,v,now);
            r->reserve(i,v,back); next->reserve(in,v,pid);
            // Four request/check/ACK/transfer-control stages plus serialized data.
            r->start_recovery(i,c.port,std::move(fwd),in,v,now+2+2*link_latency_,1);
            next->start_recovery(in,in,std::move(rev),i,v,now+2+2*link_latency_,2);
            swap_busy_=now+packet_limit_+3*link_latency_+3;
            ++swaps_; event("swap",r->_id,next->_id,pid,back);
            return;
        }
        return; // keep this pointer until its packet leaves naturally or swaps
    }
}

void AdaptiveVctRouter::step() {
    int now=GetSimTime();
    if(now==last_step_) return;
    last_step_=now;
    if(now>=max_cycles_) { write_stats(); throw runtime_error("adaptive simulation cycle limit reached (timeout, not a deadlock proof)"); }
    bool freeze=false;
    if(recovery_enabled_ && mode_=="drain" && (now>=next_drain_ || drain_remaining_>0 || now<drain_wait_)) {
        freeze=true;
        // Ejection is always allowed, including in full drain windows.
        for(auto r:routers_) r->normal_step(now,true);
        if(!in_flight() && now>=drain_wait_ && (drain_remaining_>0 || now>=next_drain_)) {
            if(drain_remaining_==0) {
                ++drain_round_;
                bool full=drain_round_%full_every_==0;
                drain_remaining_=full ? max(1,(int)links_.size()) : 1;
                if(full) ++full_drains_;
            }
            drain_step(now);
            --drain_remaining_;
            if(drain_remaining_==0) next_drain_=drain_wait_+epoch_;
        }
    }
    if(!freeze) {
        if(recovery_enabled_ && mode_=="swap") swap_step(now);
        for(size_t k=0;k<routers_.size();++k) routers_[(k+now)%routers_.size()]->normal_step(now,false);
    }
    for(auto r:routers_) {
        int used=0;
        for(int i=0;i<r->_inputs;++i) used+=r->GetBufferOccupancy(i);
        r->occupancy_sum_+=used; r->peak_occupancy_=max(r->peak_occupancy_,used);
    }
    if(sample_every_>0 && now%sample_every_==0) write_stats();
}

void AdaptiveVctRouter::_InternalStep() {
    // All routers have read inputs before Network::Evaluate. Central ordering
    // implements synchronized reservations without granting extra bandwidth.
    if(_id==0) step();
}

void AdaptiveVctRouter::event(const string &kind,int router,int peer,int pid,int other) {
    if(events_path_.empty()) return;
    ofstream out(events_path_.c_str(),ios::app);
    out << "{\"cycle\":" << GetSimTime() << ",\"kind\":\"" << kind << "\",\"router\":" << router
        << ",\"peer\":" << peer << ",\"packet\":" << pid << ",\"other\":" << other << "}\n";
}

void AdaptiveVctRouter::write_stats() {
    if(stats_path_.empty()) return;
    ofstream out(stats_path_.c_str());
    out << "{\"algorithm\":\"" << mode_ << "\",\"selector\":\"" << selector_
        << "\",\"seed\":" << seed_ << ",\"cycles\":" << last_step_
        << ",\"swaps\":" << swaps_ << ",\"swap_requests\":" << swap_requests_
        << ",\"swap_nacks\":" << swap_nacks_ << ",\"drain_steps\":" << drain_steps_
        << ",\"full_drains\":" << full_drains_ << ",\"routers\":[";
    bool first=true;
    for(auto r:routers_) {
        if(!r) continue;
        if(!first) out << ','; first=false;
        out << "{\"id\":" << r->_id << ",\"normal_hops\":" << r->normal_hops_
            << ",\"recovery_hops\":" << r->recovered_hops_ << ",\"blocked_requests\":" << r->blocked_
            << ",\"adaptive_choices\":" << r->adaptive_choices_ << ",\"congestion_selections\":" << r->congestion_selections_ << ",\"occupancy_sum\":" << r->occupancy_sum_
            << ",\"peak_occupancy\":" << r->peak_occupancy_ << ",\"link_flits\":[";
        for(size_t i=0;i<r->link_flits_.size();++i) {if(i) out << ','; out << r->link_flits_[i];}
        out << "]}";
    }
    out << "]}\n";
}

void AdaptiveVctRouter::Display(ostream &os) const {os << "adaptive_vct " << _id << '\n';}
int AdaptiveVctRouter::GetBufferOccupancy(int input) const {
    int used=0; for(const auto &s:slots_[input]) used+=(int)s.flits.size(); return used;
}
int AdaptiveVctRouter::GetUsedCredit(int output) const {
    auto next=neighbor(output); if(!next) return 0;
    int used=0;
    for(const auto &s:next->slots_[output^1]) if(s.reserved || s.available>GetSimTime()) used+=capacity_;
    return used;
}
vector<int> AdaptiveVctRouter::UsedCredits() const {vector<int> x;for(int o=0;o<_outputs;++o)x.push_back(GetUsedCredit(o));return x;}
vector<int> AdaptiveVctRouter::FreeCredits() const {auto x=UsedCredits();for(auto &v:x)v=vcs_*capacity_-v;return x;}
vector<int> AdaptiveVctRouter::MaxCredits() const {return vector<int>(_outputs,vcs_*capacity_);}
#ifdef TRACK_BUFFERS
int AdaptiveVctRouter::GetUsedCreditForClass(int o,int) const {return GetUsedCredit(o);}
int AdaptiveVctRouter::GetBufferOccupancyForClass(int i,int) const {return GetBufferOccupancy(i);}
#endif
