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

#ifndef _TRACETRAFFICMANAGER_HPP_
#define _TRACETRAFFICMANAGER_HPP_

#include <iostream>
#include <vector>
#include <map>
#include <set>
#include <queue>

#include "config_utils.hpp"
#include "stats.hpp"
#include "trafficmanager.hpp"

struct TraceEvent {
    int id;
    int cycle;
    int src;
    vector<int> dsts;  // one or more destinations (multicast if > 1); empty for wait events
    int size;          // message size (flits) for network events; duration (cycles) for wait events
    vector<int> deps;
    bool is_wait;      // true = wait/compute event (no network traffic)
    int flits_left;    // flits of the message not yet generated as packets
    int packets_out;   // packets generated but not yet retired
};

// Packet being generated for one source: flits are created only as the
// injection queue drains, so memory is proportional to flits in the network
// and not to the size of the packet or message.
struct InjectState {
    int pid;          // -1 = no packet in progress
    int evt_idx;
    int psize;        // flits in this packet
    int flit_index;   // next flit to create
    int port;         // _partial_packets index
    int cl;
    int subnetwork;
    bool watch;
    bool is_multicast;
};

struct WaitInfo {
    int event_id;
    int end_cycle;     // cycle at which wait completes (start + duration)
};

class TraceTrafficManager : public TrafficManager {

protected:

    vector<TraceEvent> _trace_events;

    // Per-source queue of event indices that are ready or waiting
    vector<queue<int> > _source_queue;

    // Dependency tracking
    set<int> _completed_events;
    // Map from event id -> set of dependency event ids not yet completed
    map<int, set<int> > _pending_deps;
    // Map from completed event id -> list of event ids that depend on it
    map<int, vector<int> > _dependents;

    // Map from packet id (pid) -> trace event id
    map<int, int> _pid_to_event;

    // Active wait events
    map<int, WaitInfo> _active_waits;  // event_id -> wait info

    // Message-level trace: a network event is one message that the injector
    // cuts into packets of at most _packet_flits flits (0 = one packet per
    // event, the legacy packet-level trace). Dependencies are between events.
    int _packet_flits;
    vector<InjectState> _inject_state;  // per source
    map<int, size_t> _event_index;     // event id -> index in _trace_events
    vector<int> _newly_ready;          // events whose last dependency just completed

    int _events_injected;
    int _events_retired;

    void _LoadTrace(const string & filename);
    void _EnqueueReadyEvents();
    void _CompleteEvent(int evt_id);
    void _ProcessWaitEvents();
    void _StartWaitEvents();
    bool _HasNetworkActivity() const;
    bool _HasReadyNetworkEvent() const;
    int _ComputeFastForwardTarget() const;

    virtual void _RetireFlit(Flit *f, int dest);
    virtual void _Inject();
    virtual bool _SingleSim();

    virtual void _UpdateOverallStats();

public:

    TraceTrafficManager(const Configuration &config,
                        const vector<Network *> & net);
    virtual ~TraceTrafficManager();

    virtual void DisplayOverallStats(ostream & os = cout) const;
};

#endif
