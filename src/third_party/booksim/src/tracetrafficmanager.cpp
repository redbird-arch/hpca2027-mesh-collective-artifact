// $Id$

/*
 Copyright (c) 2007-2015, Trustees of The Leland Stanford Junior University
 All rights reserved.

 Redistribution and use in source and binary forms, with or without
 modification, are permitted provided that the following conditions are met:

 Redistributions of source code must retain the above copyright notice, this
 list of conditions and the following disclaimer.
 Redistributions in binary form must reproduce the above copyright notice, this
 list of conditions and the following disclaimer in the documentation and/or
 other materials provided with the distribution.

 THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR
 ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
 ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

#include <fstream>
#include <sstream>
#include <limits>
#include <cassert>

#include "booksim.hpp"
#include "booksim_config.hpp"
#include "tracetrafficmanager.hpp"
#include "random_utils.hpp"
#include "packet_reply_info.hpp"

TraceTrafficManager::TraceTrafficManager(const Configuration &config,
                                         const vector<Network *> & net)
    : TrafficManager(config, net), _events_injected(0), _events_retired(0), _packet_flits(0)
{
    string trace_file = config.GetStr("trace_file");
    if(trace_file.empty()) {
        cerr << "Error: trace_file must be specified for trace simulation." << endl;
        exit(-1);
    }
    _LoadTrace(trace_file);

    _source_queue.resize(_nodes);
    _inject_state.resize(_nodes);
    for(int n = 0; n < _nodes; ++n) {
        _inject_state[n].pid = -1;
    }

    // Build dependency structures
    for(size_t i = 0; i < _trace_events.size(); ++i) {
        TraceEvent const & evt = _trace_events[i];
        _event_index[evt.id] = i;
        if(evt.deps.empty()) {
            // No dependencies: enqueue immediately (subject to cycle check later)
            _pending_deps[evt.id] = set<int>();
            _newly_ready.push_back(evt.id);
        } else {
            set<int> depset(evt.deps.begin(), evt.deps.end());
            _pending_deps[evt.id] = depset;
            for(size_t d = 0; d < evt.deps.size(); ++d) {
                _dependents[evt.deps[d]].push_back(evt.id);
            }
        }
    }

    // Enqueue events with no pending dependencies
    _EnqueueReadyEvents();
}

TraceTrafficManager::~TraceTrafficManager()
{
}

void TraceTrafficManager::_LoadTrace(const string & filename)
{
    ifstream infile(filename.c_str());
    if(!infile) {
        cerr << "Error: Could not open trace file: " << filename << endl;
        exit(-1);
    }

    string line;
    while(getline(infile, line)) {
        // Skip empty lines and comments; "# packet_flits=N" selects message mode
        if(line.empty() || line[0] == '#') {
            size_t pos = line.find("packet_flits=");
            if(pos != string::npos) {
                _packet_flits = atoi(line.c_str() + pos + 13);
            }
            continue;
        }

        istringstream iss(line);
        TraceEvent evt;
        evt.is_wait = false;
        string dst_str;
        if(!(iss >> evt.id >> evt.cycle >> evt.src >> dst_str >> evt.size)) {
            cerr << "Error: Malformed trace line: " << line << endl;
            exit(-1);
        }

        if(evt.src < 0 || evt.src >= _nodes) {
            cerr << "Error: Trace event " << evt.id
                 << " has invalid source " << evt.src
                 << " (nodes = " << _nodes << ")" << endl;
            exit(-1);
        }

        if(dst_str == "WAIT") {
            // Wait/compute event: no destinations, size = duration in cycles
            evt.is_wait = true;
            if(evt.size <= 0) {
                cerr << "Error: Trace wait event " << evt.id
                     << " has invalid duration " << evt.size << endl;
                exit(-1);
            }
        } else {
            // Parse comma-separated destinations
            {
                istringstream dss(dst_str);
                string token;
                while(getline(dss, token, ',')) {
                    evt.dsts.push_back(atoi(token.c_str()));
                }
            }

            for(size_t di = 0; di < evt.dsts.size(); ++di) {
                if(evt.dsts[di] < 0 || evt.dsts[di] >= _nodes) {
                    cerr << "Error: Trace event " << evt.id
                         << " has invalid destination " << evt.dsts[di]
                         << " (nodes = " << _nodes << ")" << endl;
                    exit(-1);
                }
            }
            if(evt.dsts.empty()) {
                cerr << "Error: Trace event " << evt.id
                     << " has no destinations" << endl;
                exit(-1);
            }
            if(evt.size <= 0) {
                cerr << "Error: Trace event " << evt.id
                     << " has invalid size " << evt.size << endl;
                exit(-1);
            }
        }

        int dep;
        while(iss >> dep) {
            evt.deps.push_back(dep);
        }
        evt.flits_left = evt.is_wait ? 0 : evt.size;
        evt.packets_out = 0;

        _trace_events.push_back(evt);
    }

    infile.close();

    int wait_count = 0;
    for(size_t i = 0; i < _trace_events.size(); ++i) {
        if(_trace_events[i].is_wait) ++wait_count;
    }
    cout << "Loaded " << _trace_events.size() << " trace events ("
         << wait_count << " wait, "
         << (_trace_events.size() - wait_count) << " network) from "
         << filename << "." << endl;
    if(_packet_flits > 0) {
        cout << "Message mode: packets of at most " << _packet_flits << " flits." << endl;
    }
}

void TraceTrafficManager::_EnqueueReadyEvents()
{
    // Events whose dependency set just became empty, in the order they were
    // unblocked (dependents are stored in trace order, i.e. by event id).
    for(size_t i = 0; i < _newly_ready.size(); ++i) {
        int evt_id = _newly_ready[i];
        _pending_deps.erase(evt_id);
        map<int, size_t>::const_iterator it = _event_index.find(evt_id);
        assert(it != _event_index.end());
        _source_queue[_trace_events[it->second].src].push((int)it->second);
    }
    _newly_ready.clear();
}

void TraceTrafficManager::_CompleteEvent(int evt_id)
{
    _completed_events.insert(evt_id);
    _events_retired++;

    // Unblock dependents
    map<int, vector<int> >::iterator dit = _dependents.find(evt_id);
    if(dit != _dependents.end()) {
        vector<int> const & deps = dit->second;
        for(size_t i = 0; i < deps.size(); ++i) {
            map<int, set<int> >::iterator pit = _pending_deps.find(deps[i]);
            if(pit != _pending_deps.end()) {
                pit->second.erase(evt_id);
                if(pit->second.empty()) {
                    _newly_ready.push_back(deps[i]);
                }
            }
        }
        _dependents.erase(dit);
    }

    _EnqueueReadyEvents();
}

void TraceTrafficManager::_ProcessWaitEvents()
{
    vector<int> completed;
    for(map<int, WaitInfo>::iterator it = _active_waits.begin();
        it != _active_waits.end(); ++it) {
        if(_time >= it->second.end_cycle) {
            completed.push_back(it->first);
        }
    }

    for(size_t i = 0; i < completed.size(); ++i) {
        int evt_id = completed[i];
        _active_waits.erase(evt_id);
        _CompleteEvent(evt_id);
    }
}

void TraceTrafficManager::_StartWaitEvents()
{
    for(int source = 0; source < _nodes; ++source) {
        // Process consecutive wait events at front of this source's queue
        while(!_source_queue[source].empty()) {
            int evt_idx = _source_queue[source].front();
            TraceEvent const & evt = _trace_events[evt_idx];
            if(!evt.is_wait) break;       // network event — stop
            if(_time < evt.cycle) break;   // cycle constraint not met

            _source_queue[source].pop();

            WaitInfo w;
            w.event_id = evt.id;
            w.end_cycle = _time + evt.size;
            _active_waits[evt.id] = w;
            _events_injected++;
        }
    }
}

bool TraceTrafficManager::_HasNetworkActivity() const
{
    // Multicast packets with replicas still in flight
    if(!_multicast_pending.empty()) return true;
    for(int c = 0; c < _classes; ++c) {
        if(!_total_in_flight_flits[c].empty()) return true;
    }
    // Partial packets waiting to inject
    int total_inject = _nodes * _injection_ports;
    for(int idx = 0; idx < total_inject; ++idx) {
        for(int c = 0; c < _classes; ++c) {
            if(!_partial_packets[idx][c].empty()) return true;
        }
    }
    return false;
}

bool TraceTrafficManager::_HasReadyNetworkEvent() const
{
    for(int n = 0; n < _nodes; ++n) {
        if(!_source_queue[n].empty()) {
            int evt_idx = _source_queue[n].front();
            TraceEvent const & evt = _trace_events[evt_idx];
            if(!evt.is_wait && _time >= evt.cycle) return true;
        }
    }
    return false;
}

int TraceTrafficManager::_ComputeFastForwardTarget() const
{
    int target = numeric_limits<int>::max();

    // Earliest active wait completion
    for(map<int, WaitInfo>::const_iterator it = _active_waits.begin();
        it != _active_waits.end(); ++it) {
        if(it->second.end_cycle < target) {
            target = it->second.end_cycle;
        }
    }

    // Earliest source queue event cycle constraint
    for(int n = 0; n < _nodes; ++n) {
        if(!_source_queue[n].empty()) {
            int evt_idx = _source_queue[n].front();
            TraceEvent const & evt = _trace_events[evt_idx];
            if(evt.cycle < target) {
                target = evt.cycle;
            }
        }
    }

    return target;
}

void TraceTrafficManager::_RetireFlit(Flit *f, int dest)
{
    _deadlock_timer = 0;

    // Multicast replicas have new flit IDs not in _total_in_flight_flits
    if(_total_in_flight_flits[f->cl].count(f->id) > 0) {
        _total_in_flight_flits[f->cl].erase(f->id);
    }

    if(f->record) {
        if(_measured_in_flight_flits[f->cl].count(f->id) > 0) {
            _measured_in_flight_flits[f->cl].erase(f->id);
        }
    }

    if(f->watch) {
        *gWatchOut << GetSimTime() << " | "
                   << "node" << dest << " | "
                   << "Retiring flit " << f->id
                   << " (packet " << f->pid
                   << ", src = " << f->src
                   << ", dest = " << f->dest
                   << ", hops = " << f->hops
                   << ", flat = " << f->atime - f->itime
                   << ")." << endl;
    }

    // ===== Multicast replica retirement =====
    if(_multicast_pending.count(f->pid)) {

        // Per-flit stats
        if((_slowest_flit[f->cl] < 0) ||
           (_flat_stats[f->cl]->Max() < (f->atime - f->itime)))
            _slowest_flit[f->cl] = f->id;
        _flat_stats[f->cl]->AddSample(f->atime - f->itime);
        if(_pair_stats) {
            _pair_flat[f->cl][f->src * _nodes + dest]->AddSample(f->atime - f->itime);
        }

        if(f->tail) {
            MulticastTracker &t = _multicast_pending[f->pid];
            if(t.itime < 0) {
                t.itime = f->itime;
            }
            t.remaining--;

            // Per-replica packet stats
            if(f->record) {
                _hop_stats[f->cl]->AddSample(f->hops);
                _plat_stats[f->cl]->AddSample(f->atime - t.ctime);
                _nlat_stats[f->cl]->AddSample(f->atime - t.itime);
                if(_pair_stats) {
                    _pair_plat[f->cl][f->src * _nodes + dest]->AddSample(f->atime - t.ctime);
                    _pair_nlat[f->cl][f->src * _nodes + dest]->AddSample(f->atime - t.itime);
                }
            }

            if(t.remaining == 0) {
                // All destinations served — clean up tracker
                _multicast_pending.erase(f->pid);

                // One packet of the trace event retired; the event completes
                // when every packet of the message has been retired
                map<int, int>::iterator pid_iter = _pid_to_event.find(f->pid);
                if(pid_iter != _pid_to_event.end()) {
                    int evt_id = pid_iter->second;
                    _pid_to_event.erase(pid_iter);
                    TraceEvent & evt = _trace_events[_event_index[evt_id]];
                    evt.packets_out--;
                    if(evt.packets_out == 0 && evt.flits_left == 0) {
                        _CompleteEvent(evt_id);
                    }
                }
            }
        }

        f->Free();
        return;
    }

    // ===== Normal unicast retirement =====
    if(f->head && (f->dest != dest)) {
        ostringstream err;
        err << "Flit " << f->id << " arrived at incorrect output " << dest;
        Error(err.str());
    }

    if((_slowest_flit[f->cl] < 0) ||
       (_flat_stats[f->cl]->Max() < (f->atime - f->itime)))
        _slowest_flit[f->cl] = f->id;
    _flat_stats[f->cl]->AddSample(f->atime - f->itime);
    if(_pair_stats) {
        _pair_flat[f->cl][f->src * _nodes + dest]->AddSample(f->atime - f->itime);
    }

    if(f->tail) {
        Flit * head;
        if(f->head) {
            head = f;
        } else {
            map<int, Flit *>::iterator iter = _retired_packets[f->cl].find(f->pid);
            assert(iter != _retired_packets[f->cl].end());
            head = iter->second;
            _retired_packets[f->cl].erase(iter);
            assert(head->head);
            assert(f->pid == head->pid);
        }

        if(f->watch) {
            *gWatchOut << GetSimTime() << " | "
                       << "node" << dest << " | "
                       << "Retiring packet " << f->pid
                       << " (plat = " << f->atime - head->ctime
                       << ", nlat = " << f->atime - head->itime
                       << ", src = " << head->src
                       << ", dest = " << head->dest
                       << ")." << endl;
        }

        // Record statistics
        if(f->record) {
            _hop_stats[f->cl]->AddSample(f->hops);

            if((_slowest_packet[f->cl] < 0) ||
               (_plat_stats[f->cl]->Max() < (f->atime - head->itime)))
                _slowest_packet[f->cl] = f->pid;
            _plat_stats[f->cl]->AddSample(f->atime - head->ctime);
            _nlat_stats[f->cl]->AddSample(f->atime - head->itime);
            _frag_stats[f->cl]->AddSample(
                static_cast<double>((f->atime - head->atime) - (f->id - head->id)));

            if(_pair_stats) {
                _pair_plat[f->cl][f->src * _nodes + dest]->AddSample(f->atime - head->ctime);
                _pair_nlat[f->cl][f->src * _nodes + dest]->AddSample(f->atime - head->itime);
            }
        }

        // One packet of the trace event retired; the event completes
        // when every packet of the message has been retired
        map<int, int>::iterator pid_iter = _pid_to_event.find(f->pid);
        if(pid_iter != _pid_to_event.end()) {
            int evt_id = pid_iter->second;
            _pid_to_event.erase(pid_iter);
            TraceEvent & evt = _trace_events[_event_index[evt_id]];
            evt.packets_out--;
            if(evt.packets_out == 0 && evt.flits_left == 0) {
                _CompleteEvent(evt_id);
            }
        }

        if(f != head) {
            head->Free();
        }
    }

    if(f->head && !f->tail) {
        _retired_packets[f->cl].insert(make_pair(f->pid, f));
    } else {
        f->Free();
    }
}

void TraceTrafficManager::_Inject()
{
    for(int source = 0; source < _nodes; ++source) {
        InjectState & st = _inject_state[source];

        if(st.pid < 0) {
            // Start the next packet only once the previous one has fully
            // entered the network (injection queue of the port empty)
            int pidx = source * _injection_ports + _next_inject_port[source];
            if(!_partial_packets[pidx][0].empty()) {
                continue;
            }
            if(_source_queue[source].empty()) {
                continue;
            }
            int evt_idx = _source_queue[source].front();
            TraceEvent & evt = _trace_events[evt_idx];

            // Wait events are handled by _StartWaitEvents(), not here
            if(evt.is_wait) {
                continue;
            }
            // Check cycle constraint
            if(_time < evt.cycle) {
                continue;
            }

            // Next packet of the message (the whole message when _packet_flits == 0)
            int psize = (_packet_flits > 0) ? min(_packet_flits, evt.flits_left) : evt.flits_left;
            assert(psize > 0);
            evt.flits_left -= psize;
            evt.packets_out++;
            if(evt.flits_left == 0) {
                _source_queue[source].pop();
                _events_injected++;
            }

            int cl = 0;
            int pid = _cur_pid++;
            assert(_cur_pid);
            _pid_to_event[pid] = evt.id;

            st.pid = pid;
            st.evt_idx = evt_idx;
            st.psize = psize;
            st.flit_index = 0;
            st.port = pidx;
            st.cl = cl;
            st.subnetwork = RandomInt(_subnets - 1);
            st.watch = gWatchOut && (_packets_to_watch.count(pid) > 0);
            st.is_multicast = (evt.dsts.size() > 1);
            _next_inject_port[source] = (_next_inject_port[source] + 1) % _injection_ports;

            if(st.watch) {
                *gWatchOut << GetSimTime() << " | "
                           << "node" << source << " | "
                           << "Enqueuing trace event " << evt.id
                           << " as packet " << pid
                           << " (src=" << evt.src
                           << ", dst=";
                if(st.is_multicast) {
                    *gWatchOut << "{";
                    for(size_t di = 0; di < evt.dsts.size(); ++di) {
                        if(di) *gWatchOut << ",";
                        *gWatchOut << evt.dsts[di];
                    }
                    *gWatchOut << "}";
                } else {
                    *gWatchOut << evt.dsts[0];
                }
                *gWatchOut << ", size=" << psize
                           << ") at time " << _time
                           << "." << endl;
            }

            // Register multicast tracker for trace events with multiple destinations
            if(st.is_multicast) {
                MulticastTracker t;
                t.remaining = (int)evt.dsts.size();
                t.ctime = _time;
                t.itime = -1;
                t.record = (_sim_state == running);
                _multicast_pending[pid] = t;
            }

            if(_sim_state == running) {
                ++_sent_packets[cl][source];
                _sent_flits[cl][source] += psize;
            }
        }

        // Create flits of the packet in progress just ahead of injection
        // (the network takes at most one flit per cycle from the queue)
        while(st.pid >= 0 && _partial_packets[st.port][st.cl].size() < 2) {
            TraceEvent const & evt = _trace_events[st.evt_idx];
            int i = st.flit_index;
            Flit * f = Flit::New();
            f->id = _cur_id++;
            assert(_cur_id);
            f->pid = st.pid;
            f->adaptive_size = st.psize;
            f->watch = st.watch | (gWatchOut && (_flits_to_watch.count(f->id) > 0));
            f->subnetwork = st.subnetwork;
            f->src = source;
            f->ctime = _time;
            f->record = true;
            f->cl = st.cl;

            _total_in_flight_flits[f->cl].insert(make_pair(f->id, f));
            _measured_in_flight_flits[f->cl].insert(make_pair(f->id, f));

            if(gTrace) {
                cout << "New Flit " << f->src << endl;
            }
            f->type = Flit::ANY_TYPE;

            if(st.is_multicast) {
                // Multicast: all flits carry the destination set
                f->head = (i == 0);
                f->dest = -1;
                f->dests = evt.dsts;
            } else if(i == 0) { // Head flit (unicast)
                f->head = true;
                f->dest = evt.dsts[0];
            } else {
                f->head = false;
                f->dest = -1;
            }

            switch(_pri_type) {
            case class_based:
                f->pri = _class_priority[st.cl];
                assert(f->pri >= 0);
                break;
            case age_based:
                f->pri = numeric_limits<int>::max() - _time;
                assert(f->pri >= 0);
                break;
            case sequence_based:
                f->pri = numeric_limits<int>::max() - _packet_seq_no[source];
                assert(f->pri >= 0);
                break;
            default:
                f->pri = 0;
            }

            f->tail = (i == st.psize - 1);
            f->vc = -1;

            if(f->watch) {
                *gWatchOut << GetSimTime() << " | "
                           << "node" << source << " | "
                           << "Enqueuing flit " << f->id
                           << " (packet " << f->pid
                           << ") at time " << _time
                           << "." << endl;
            }

            _partial_packets[st.port][st.cl].push_back(f);
            st.flit_index++;
            if(st.flit_index == st.psize) {
                st.pid = -1;
            }
        }
    }
}

bool TraceTrafficManager::_SingleSim()
{
    int total_events = (int)_trace_events.size();

    if(total_events == 0) {
        cout << "No trace events to simulate." << endl;
        return true;
    }

    _sim_state = running;
    _ClearStats();

    cout << "Starting trace-driven simulation with " << total_events
         << " events..." << endl;

    int step_count = 0;
    while(_events_retired < total_events) {

        // 1. Complete any finished wait events (unblocks dependents)
        _ProcessWaitEvents();

        // 2. Start any ready wait events from source queues
        _StartWaitEvents();

        // Check if done after processing waits
        if(_events_retired >= total_events) break;

        // 3. Decide: run network or fast-forward
        bool network_active = _HasNetworkActivity();
        bool network_event_ready = _HasReadyNetworkEvent();

        if(network_active || network_event_ready) {
            // Network needs simulation this cycle
            _Step();
            ++step_count;

            if(step_count % 10000 == 0) {
                cout << "  Cycle " << _time
                     << ": " << _events_injected << " injected, "
                     << _events_retired << " retired of "
                     << total_events << " total events." << endl;
            }
        } else {
            // Network is idle — try to fast-forward
            int target = _ComputeFastForwardTarget();

            if(target <= _time) {
                // No progress possible
                if(!_active_waits.empty() || !_pending_deps.empty()) {
                    cerr << "Error: Trace simulation stalled. "
                         << _events_retired << " of " << total_events
                         << " events completed. "
                         << _active_waits.size() << " active waits, "
                         << _pending_deps.size()
                         << " events blocked on unresolvable dependencies." << endl;
                    return false;
                }
                break;
            }

            if(target > _time + 1) {
                cout << "  Fast-forward: cycle " << _time
                     << " -> " << target << " (skipped "
                     << (target - _time) << " idle cycles)" << endl;
            }
            _time = target;
        }
    }

    _sim_state = draining;
    _drain_time = _time;

    cout << "Trace simulation complete at cycle " << _time << "." << endl;
    cout << "  Events injected: " << _events_injected << endl;
    cout << "  Events retired:  " << _events_retired << endl;

    UpdateStats();
    DisplayStats();

    return true;
}

void TraceTrafficManager::_UpdateOverallStats()
{
    TrafficManager::_UpdateOverallStats();
}

void TraceTrafficManager::DisplayOverallStats(ostream & os) const
{
    TrafficManager::DisplayOverallStats(os);
    os << "Total trace events = " << _trace_events.size() << endl;
    os << "Trace completion time = " << _drain_time << " cycles" << endl;
}
