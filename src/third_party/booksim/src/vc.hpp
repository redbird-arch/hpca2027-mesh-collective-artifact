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

#ifndef _VC_HPP_
#define _VC_HPP_

#include <deque>
#include <map>
#include <vector>

#include "flit.hpp"
#include "outputset.hpp"
#include "routefunc.hpp"
#include "config_utils.hpp"

class VC : public Module {
public:
  enum eVCState { state_min = 0, idle = state_min, routing, vc_alloc, active, 
		  state_max = active };
  struct state_info_t {
    int cycles;
  };
  static const char * const VCSTATE[];
  
private:

  deque<Flit *> _buffer;
  
  eVCState _state;
  
  OutputSet *_route_set;
  int _out_port, _out_vc;

  enum ePrioType { local_age_based, queue_length_based, hop_count_based, none, other };

  ePrioType _pri_type;

  int _pri;

  int _priority_donation;

  bool _watched;

  int _expected_pid;

  FlitId _last_id;
  int _last_pid;

  bool _lookahead_routing;

  // Multicast state
  bool _multicast;
  vector<int> _mc_outputs;              // all outports needed
  vector<int> _mc_remaining;            // outports where HEAD not yet sent
  vector<int> _mc_active;               // outports with BODY/TAIL in progress
  map<int, int> _mc_out_vc;             // outport -> allocated output VC (-1 = not yet)
  map<int, vector<int> > _mc_out_dests; // outport -> dest subset for that branch
  vector<int> _mc_flit_pending;         // outports that still need the current front flit

public:
  
  VC( const Configuration& config, int outputs,
      Module *parent, const string& name );
  ~VC();

  void AddFlit( Flit *f );
  inline Flit *FrontFlit( ) const
  {
    return _buffer.empty() ? NULL : _buffer.front();
  }
  
  Flit *RemoveFlit( );
  
  
  inline bool Empty( ) const
  {
    return _buffer.empty( );
  }

  inline VC::eVCState GetState( ) const
  {
    return _state;
  }


  void SetState( eVCState s );

  const OutputSet *GetRouteSet( ) const;
  void SetRouteSet( OutputSet * output_set );

  void SetOutput( int port, int vc );

  inline int GetOutputPort( ) const
  {
    return _out_port;
  }


  inline int GetOutputVC( ) const
  {
    return _out_vc;
  }

  void UpdatePriority();
 
  inline int GetPriority( ) const
  {
    return _pri;
  }
  void Route( tRoutingFunction rf, const Router* router, const Flit* f, int in_channel );

  inline int GetOccupancy() const
  {
    return (int)_buffer.size();
  }

  // ==== Multicast functions ====

  bool IsMulticast() const { return _multicast; }
  void SetMulticastOutputs(const vector<int> &outputs, const map<int,vector<int> > &out_dests, int pkt_size);
  void ClearMulticastInfo();

  const vector<int>& GetMulticastRemainingOutputs() const { return _mc_remaining; }
  const vector<int>& GetMulticastActiveOutputs() const { return _mc_active; }
  const vector<int>& GetMulticastOutputs() const { return _mc_outputs; }
  const vector<int>& GetMulticastDestsForOutput(int outport) const;

  void AddActiveOutput(int outport);
  void RemoveActiveOutput(int outport);
  void RemoveRemainingOutput(int outport);
  bool IsLastActiveGroup() const { return _mc_remaining.empty(); }

  void SetMulticastOutVC(int outport, int outvc);
  int GetMulticastOutVC(int outport) const;

  const vector<int>& GetMulticastFlitPending() const { return _mc_flit_pending; }
  void RemoveFlitPending(int outport);
  bool FlitPendingEmpty() const { return _mc_flit_pending.empty(); }
  void InitFlitPending();

  // ==== Debug functions ====

  void SetWatch( bool watch = true );
  bool IsWatched( ) const;
  void Display( ostream & os = cout ) const;
};

#endif 
