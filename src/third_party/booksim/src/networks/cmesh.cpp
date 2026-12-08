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

// ----------------------------------------------------------------------
//
// CMesh: Network with <Int> Terminal Nodes arranged in a concentrated
//        mesh topology
//
// ----------------------------------------------------------------------

// ----------------------------------------------------------------------
//  $Author: jbalfour $
//  $Date: 2007/06/28 17:24:35 $
//  $Id$
//  Modified 11/6/2007 by Ted Jiang
//  Now handeling n = most power of 2: 16, 64, 256, 1024
// ----------------------------------------------------------------------
#include "booksim.hpp"
#include <vector>
#include <set>
#include <utility>
#include <sstream>
#include <cassert>
#include "random_utils.hpp"
#include "misc_utils.hpp"
#include "config_utils.hpp"
#include "cmesh.hpp"

int CMesh::_cX = 0 ;
int CMesh::_cY = 0 ;
int CMesh::_memo_NodeShiftX = 0 ;
int CMesh::_memo_NodeShiftY = 0 ;
int CMesh::_memo_PortShiftY = 0 ;

static inline int cmesh_x_count()
{
  assert(gKvec.size() >= 2);
  return gKvec[0];
}

static inline int cmesh_y_count()
{
  assert(gKvec.size() >= 2);
  return gKvec[1];
}

static inline int cmesh_router_id(int x, int y)
{
  return y * cmesh_x_count() + x;
}

static inline int cmesh_router_x(int router)
{
  return router % cmesh_x_count();
}

static inline int cmesh_router_y(int router)
{
  return router / cmesh_x_count();
}

// ---- Fault-tolerant Wild-First routing support ----------------------------
// cmesh inter-router output-port directions (offset by gC for the NI ports).
static const int WFR_POS_X = 0;
static const int WFR_NEG_X = 1;
static const int WFR_POS_Y = 2;
static const int WFR_NEG_Y = 3;

// Global set of faulty (router, output_port) pairs, populated from the
// `faulty_ports` config. Needed because a routing function only holds the
// CURRENT router, but Wild-First Routing must look ahead along a DOR path to
// choose a base order (virtual network) that can sandwich the fault.
static std::set<std::pair<int, int> > gCmeshFaultyPorts;

static inline bool cmesh_port_faulty(int router, int port)
{
  return gCmeshFaultyPorts.count(std::make_pair(router, port)) > 0;
}

// Walk the DOR path (order "XY" or "YX") from cur_router to dest_router and
// report whether it crosses any faulty X-dimension and/or Y-dimension link.
static void cmesh_dor_path_faults(int cur_router, int dest_router,
                                  const char *order,
                                  bool &has_x_fault, bool &has_y_fault)
{
  has_x_fault = false;
  has_y_fault = false;
  int cx = cmesh_router_x(cur_router), cy = cmesh_router_y(cur_router);
  int dx = cmesh_router_x(dest_router), dy = cmesh_router_y(dest_router);
  for (int d = 0; d < 2; ++d) {
    if (order[d] == 'X') {
      while (cx != dx) {
        int port = gC + ((cx < dx) ? WFR_POS_X : WFR_NEG_X);
        if (cmesh_port_faulty(cmesh_router_id(cx, cy), port)) has_x_fault = true;
        cx += (cx < dx) ? 1 : -1;
      }
    } else {  // 'Y'
      while (cy != dy) {
        int port = gC + ((cy < dy) ? WFR_POS_Y : WFR_NEG_Y);
        if (cmesh_port_faulty(cmesh_router_id(cx, cy), port)) has_y_fault = true;
        cy += (cy < dy) ? 1 : -1;
      }
    }
  }
}

// Choose the Wild-First virtual network for a src->dst pair:
//   0 = VN-A (XY base + wild-Y, sandwiches X -> dodges X-link faults)
//   1 = VN-B (YX base + wild-X, sandwiches Y -> dodges Y-link faults)
//  -1 = unroutable (the surviving fault is in the un-sandwiched dimension of
//       both base orders, or needs more than one wild hop).
// VN-A is chosen whenever the XY path has no Y-fault (its X-faults are
// dodgeable by the wild-Y); otherwise VN-B if the YX path has no X-fault.
static int cmesh_wfr_choose_vn(int cur_router, int dest_router)
{
  bool xy_x, xy_y;
  cmesh_dor_path_faults(cur_router, dest_router, "XY", xy_x, xy_y);
  if (!xy_y) return 0;
  bool yx_x, yx_y;
  cmesh_dor_path_faults(cur_router, dest_router, "YX", yx_x, yx_y);
  if (!yx_x) return 1;
  return -1;
}

static inline char cmesh_nested_opposite_dim(char dim)
{
  return (dim == 'X') ? 'Y' : 'X';
}

static bool cmesh_nested_step_toward(int cur, int dest, char dim, int &nxt)
{
  int cx = cmesh_router_x(cur), cy = cmesh_router_y(cur);
  int dx = cmesh_router_x(dest), dy = cmesh_router_y(dest);
  if (dim == 'X') {
    if (cx == dx) return false;
    nxt = cmesh_router_id(cx + ((cx < dx) ? 1 : -1), cy);
    return true;
  }
  if (cy == dy) return false;
  nxt = cmesh_router_id(cx, cy + ((cy < dy) ? 1 : -1));
  return true;
}

static bool cmesh_nested_step_in_dim(int cur, char dim, int sign, int &nxt)
{
  int cx = cmesh_router_x(cur), cy = cmesh_router_y(cur);
  if (dim == 'X') {
    int nx = cx + sign;
    if (nx < 0 || nx >= cmesh_x_count()) return false;
    nxt = cmesh_router_id(nx, cy);
    return true;
  }
  int ny = cy + sign;
  if (ny < 0 || ny >= cmesh_y_count()) return false;
  nxt = cmesh_router_id(cx, ny);
  return true;
}

static int cmesh_nested_port_between(int cur, int nxt)
{
  int cx = cmesh_router_x(cur), cy = cmesh_router_y(cur);
  int nx = cmesh_router_x(nxt), ny = cmesh_router_y(nxt);
  if (nx == cx + 1 && ny == cy) return gC + WFR_POS_X;
  if (nx == cx - 1 && ny == cy) return gC + WFR_NEG_X;
  if (ny == cy + 1 && nx == cx) return gC + WFR_POS_Y;
  if (ny == cy - 1 && nx == cx) return gC + WFR_NEG_Y;
  return -1;
}

static bool cmesh_nested_edge_available(
  int cur,
  int nxt,
  const set<int> &used_nodes,
  const set<pair<int, int> > &used_edges,
  bool avoid_used_nodes,
  int final_dest)
{
  int port = cmesh_nested_port_between(cur, nxt);
  if (port < 0) return false;
  if (used_edges.count(make_pair(cur, nxt))) return false;
  if (avoid_used_nodes && nxt != final_dest && used_nodes.count(nxt)) return false;
  return !cmesh_port_faulty(cur, port);
}

static void cmesh_nested_toward_signs(int cur, int dest, char dim, int signs[2])
{
  int cx = cmesh_router_x(cur), cy = cmesh_router_y(cur);
  int dx = cmesh_router_x(dest), dy = cmesh_router_y(dest);
  if (dim == 'X') {
    signs[0] = (dx < cx) ? -1 : 1;
  } else {
    signs[0] = (dy < cy) ? -1 : 1;
  }
  signs[1] = -signs[0];
}

static bool cmesh_nested_dor_segment(
  int cur,
  int dest,
  const string &order,
  bool avoid_used_nodes,
  set<int> used_nodes,
  set<pair<int, int> > used_edges,
  vector<int> &nodes_after,
  char &failed_dim)
{
  nodes_after.clear();
  failed_dim = '\0';
  for (size_t i = 0; i < order.size(); ++i) {
    char dim = order[i];
    while (true) {
      int nxt;
      if (!cmesh_nested_step_toward(cur, dest, dim, nxt)) break;
      if (!cmesh_nested_edge_available(
            cur, nxt, used_nodes, used_edges, avoid_used_nodes, dest)) {
        failed_dim = dim;
        nodes_after.clear();
        return false;
      }
      nodes_after.push_back(nxt);
      used_nodes.insert(nxt);
      used_edges.insert(make_pair(cur, nxt));
      cur = nxt;
    }
  }
  return cur == dest;
}

static bool cmesh_nested_dfs(
  int cur,
  int dest,
  const string &order,
  int remaining,
  bool avoid_used_nodes,
  const set<int> &used_nodes,
  const set<pair<int, int> > &used_edges,
  vector<int> &nodes_after);

static bool cmesh_nested_try_prefixes(
  int start,
  int dest,
  char dim,
  int sign,
  const string &next_order,
  int remaining,
  bool avoid_used_nodes,
  const set<int> &used_nodes,
  const set<pair<int, int> > &used_edges,
  vector<int> &nodes_after)
{
  int cur = start;
  vector<int> prefix;
  set<int> local_nodes = used_nodes;
  set<pair<int, int> > local_edges = used_edges;

  while (true) {
    int nxt;
    if (!cmesh_nested_step_in_dim(cur, dim, sign, nxt)) break;
    if (!cmesh_nested_edge_available(
          cur, nxt, local_nodes, local_edges, avoid_used_nodes, dest)) {
      break;
    }

    prefix.push_back(nxt);
    local_nodes.insert(nxt);
    local_edges.insert(make_pair(cur, nxt));

    vector<int> rest;
    if (cmesh_nested_dfs(
          nxt,
          dest,
          next_order,
          remaining,
          avoid_used_nodes,
          local_nodes,
          local_edges,
          rest)) {
      nodes_after = prefix;
      nodes_after.insert(nodes_after.end(), rest.begin(), rest.end());
      return true;
    }
    if (nxt == dest) break;
    cur = nxt;
  }
  return false;
}

static bool cmesh_nested_dfs(
  int cur,
  int dest,
  const string &order,
  int remaining,
  bool avoid_used_nodes,
  const set<int> &used_nodes,
  const set<pair<int, int> > &used_edges,
  vector<int> &nodes_after)
{
  nodes_after.clear();
  if (cur == dest) return true;

  char failed_dim = '\0';
  if (cmesh_nested_dor_segment(
        cur,
        dest,
        order,
        avoid_used_nodes,
        used_nodes,
        used_edges,
        nodes_after,
        failed_dim)) {
    return true;
  }
  if (failed_dim == '\0' || remaining <= 0) return false;

  char other = cmesh_nested_opposite_dim(failed_dim);
  string next_order;
  next_order.push_back(failed_dim);
  next_order.push_back(other);

  int signs[2];
  cmesh_nested_toward_signs(cur, dest, other, signs);
  for (int i = 0; i < 2; ++i) {
    if (cmesh_nested_try_prefixes(
          cur,
          dest,
          other,
          signs[i],
          next_order,
          remaining - 1,
          avoid_used_nodes,
          used_nodes,
          used_edges,
          nodes_after)) {
      return true;
    }
  }

  cmesh_nested_toward_signs(cur, dest, failed_dim, signs);
  for (int i = 1; i >= 0; --i) {
    if (cmesh_nested_try_prefixes(
          cur,
          dest,
          failed_dim,
          signs[i],
          order,
          remaining - 1,
          avoid_used_nodes,
          used_nodes,
          used_edges,
          nodes_after)) {
      return true;
    }
  }

  return false;
}

static bool cmesh_nested_route_nodes(
  int src_router,
  int dest_router,
  const string &preferred_order,
  int max_sandwiches,
  vector<int> &path)
{
  path.clear();
  if (src_router == dest_router) {
    path.push_back(src_router);
    return true;
  }

  const string alternate_order = (preferred_order == "XY") ? "YX" : "XY";
  const string orders[2] = {preferred_order, alternate_order};
  for (int i = 0; i < 2; ++i) {
    set<int> used_nodes;
    set<pair<int, int> > used_edges;
    used_nodes.insert(src_router);
    vector<int> nodes_after;
    if (cmesh_nested_dfs(
          src_router,
          dest_router,
          orders[i],
          max_sandwiches,
          true,
          used_nodes,
          used_edges,
          nodes_after)) {
      path.clear();
      path.push_back(src_router);
      path.insert(path.end(), nodes_after.begin(), nodes_after.end());
      return true;
    }
  }
  return false;
}

CMesh::CMesh( const Configuration& config, const string & name )
  : Network(config, name)
{
  _ComputeSize( config );
  _Alloc();
  _BuildNet(config);
  _ApplyConfigFaults(config);
}

// Mark specific output ports faulty for fault-tolerant routing. The list is a
// flat "{router,port,router,port,...}" of inter-router output ports (gC+dir).
// This is the deterministic analogue of the (random-only) InsertRandomFaults.
void CMesh::_ApplyConfigFaults( const Configuration& config ) {
  gCmeshFaultyPorts.clear();
  string spec = config.GetStr("faulty_ports");
  if (spec.empty()) {
    return;
  }
  vector<int> vals = tokenize_int(spec);
  if (vals.size() % 2 != 0) {
    Error("faulty_ports must be a flat list of (router, port) pairs");
  }
  for (size_t i = 0; i + 1 < vals.size(); i += 2) {
    int router = vals[i];
    int port   = vals[i + 1];
    if (router < 0 || router >= _size) {
      Error("faulty_ports: router index out of range");
    }
    _routers[router]->OutChannelFault(port);     // local IsFaultyOutput()
    gCmeshFaultyPorts.insert(std::make_pair(router, port));  // global look-ahead
  }
}

void CMesh::RegisterRoutingFunctions() {
  gRoutingFunctionMap["dor_cmesh"] = &dor_cmesh;
  gRoutingFunctionMap["dor_no_express_cmesh"] = &dor_no_express_cmesh;
  gRoutingFunctionMap["xy_yx_cmesh"] = &xy_yx_cmesh;
  gRoutingFunctionMap["xy_yx_no_express_cmesh"]  = &xy_yx_no_express_cmesh;
  gRoutingFunctionMap["wfr_cmesh"] = &wfr_cmesh;
  gRoutingFunctionMap["wfr_nested_cmesh"] = &wfr_nested_cmesh;

  gMCRoutingFunctionMap["multicast_dor_cmesh"] = &multicast_dor_cmesh;
  gMCRoutingFunctionMap["multicast_dor_no_express_cmesh"] =
    &multicast_dor_no_express_cmesh;
  // wfr variants are unicast-only (the WFR AllGather methods emit no
  // multicast); alias multicast entries to plain DOR so router construction
  // succeeds when a cfg enables multicast. They are never actually invoked for
  // wfr traffic.
  gMCRoutingFunctionMap["multicast_wfr_cmesh"] = &multicast_dor_no_express_cmesh;
  gMCRoutingFunctionMap["multicast_wfr_nested_cmesh"] = &multicast_dor_no_express_cmesh;
}

void CMesh::_ComputeSize( const Configuration &config ) {

  int n = config.GetInt( "n" );
  if(n != 2) {
    Error("cmesh requires n = 2");
  }
  int c = config.GetInt( "c" );
  if(c <= 0) {
    Error("cmesh requires positive c");
  }

  //how many routers in the x or y direction
  _xcount = config.GetInt("x");
  _ycount = config.GetInt("y");
  if(_xcount <= 0 || _ycount <= 0) {
    Error("cmesh requires positive x and y");
  }
  //configuration of how many clients in X and Y per router
  _xrouter = config.GetInt("xr");
  _yrouter = config.GetInt("yr");
  if(_xrouter <= 0 || _yrouter <= 0) {
    Error("cmesh requires positive xr and yr");
  }

  gN = _n = n ;
  gC = _c = c ;
  _k = (_xcount == _ycount) ? _xcount : -1;
  gK = _k;
  gKvec.clear();
  gKvec.push_back(_xcount);
  gKvec.push_back(_ycount);

  if(c != _xrouter * _yrouter) {
    Error("cmesh requires c == xr * yr");
  }
  
  _size     = _xcount * _ycount;  // Number of routers in network
  _nodes    = _c * _size;         // Number of nodes in network
  _channels = 2 * _n * _size;     // Number of channels in network

  _cX = _xrouter;   // Concentration in X Dimension
  _cY = _yrouter;   // Concentration in Y Dimension

  _memo_NodeShiftX = 0;
  _memo_NodeShiftY = 0;
  _memo_PortShiftY = 0;

}

void CMesh::_BuildNet( const Configuration& config ) {

  int x_index ;
  int y_index ;

  //standard trace configuration 
  if(gTrace){
    cout<<"Setup Finished Router"<<endl;
  }

  //latency type, noc or conventional network
  bool use_noc_latency;
  use_noc_latency = (config.GetInt("use_noc_latency")==1);
  
  ostringstream name;
  // The following vector is used to check that every
  //  processor in the system is connected to the network
  vector<bool> channel_vector(_nodes, false) ;
  
  //
  // Routers and Channel
  //
  for (int node = 0; node < _size; ++node) {

    // Router index derived from mesh index
    y_index = node / _xcount ;
    x_index = node % _xcount ;

    const int degree_in  = 2 *_n + _c ;
    const int degree_out = 2 *_n + _c ;

    name << "router_" << y_index << '_' << x_index;
    _routers[node] = Router::NewRouter( config, 
					this, 
					name.str(), 
					node,
					degree_in,
					degree_out);
    _timed_modules.push_back(_routers[node]);
    name.str("");

    //
    // Port Numbering: as best as I can determine, the order in
    //  which the input and output channels are added to the
    //  router determines the associated port number that must be
    //  used by the router. Output port number increases with 
    //  each new channel
    //

    //
    // Processing node channels
    //
    for (int y = 0; y < _cY ; y++) {
      for (int x = 0; x < _cX ; x++) {
	int link = (_xcount * _cX) * (_cY * y_index + y) + (_cX * x_index + x) ;
	assert( link >= 0 ) ;
	assert( link < _nodes ) ;
	assert( channel_vector[ link ] == false ) ;
	channel_vector[link] = true ;
	// Ingress Ports
	_routers[node]->AddInputChannel(_inject[link], _inject_cred[link]);
	// Egress Ports
	_routers[node]->AddOutputChannel(_eject[link], _eject_cred[link]);
	//injeciton ejection latency is 1
	_inject[link]->SetLatency( 1 );
	_eject[link]->SetLatency( 1 );
      }
    }

    //
    // router to router channels
    //
    const int x = x_index ;
    const int y = y_index ;
    const int offset = _size ;

    //the channel number of the input output channels.
    int px_out = _xcount * y + x + 0 * offset ;
    int nx_out = _xcount * y + x + 1 * offset ;
    int py_out = _xcount * y + x + 2 * offset ;
    int ny_out = _xcount * y + x + 3 * offset ;
    int px_in;
    int nx_in;
    int py_in;
    int ny_in;

    if (x < (_xcount - 1)) {
      px_in = _xcount * y + (x + 1) + 1 * offset ;
    } else {
      int const ey = (y + ((_ycount / 2) > 0 ? (_ycount / 2) : 1)) % _ycount;
      px_in = _xcount * ey + x + 0 * offset ;
    }

    if (x > 0) {
      nx_in = _xcount * y + (x - 1) + 0 * offset ;
    } else {
      int const ey = (y + ((_ycount / 2) > 0 ? (_ycount / 2) : 1)) % _ycount;
      nx_in = _xcount * ey + x + 1 * offset ;
    }

    if (y < (_ycount - 1)) {
      py_in = _xcount * (y + 1) + x + 3 * offset ;
    } else {
      int const ex = (x + ((_xcount / 2) > 0 ? (_xcount / 2) : 1)) % _xcount;
      py_in = _xcount * y + ex + 2 * offset ;
    }

    if (y > 0) {
      ny_in = _xcount * (y - 1) + x + 2 * offset ;
    } else {
      int const ex = (x + ((_xcount / 2) > 0 ? (_xcount / 2) : 1)) % _xcount;
      ny_in = _xcount * y + ex + 3 * offset ;
    }

    /*set latency and add the channels*/

    // Port 0: +x channel
    if(use_noc_latency) {
      int const edge_distance = (_ycount / 2) > 0 ? (_ycount / 2) : 1;
      int const px_latency = (x == _xcount-1) ? (_cY*edge_distance) : _cX;
      _chan[px_out]->SetLatency( px_latency );
      _chan_cred[px_out]->SetLatency( px_latency );
    } else {
      _chan[px_out]->SetLatency( 1 );
      _chan_cred[px_out]->SetLatency( 1 );
    }
    _routers[node]->AddOutputChannel( _chan[px_out], _chan_cred[px_out] );
    _routers[node]->AddInputChannel( _chan[px_in], _chan_cred[px_in] );
    
    if(gTrace) {
      cout<<"Link "<<" "<<px_out<<" "<<px_in<<" "<<node<<" "<<_chan[px_out]->GetLatency()<<endl;
    }

    // Port 1: -x channel
    if(use_noc_latency) {
      int const edge_distance = (_ycount / 2) > 0 ? (_ycount / 2) : 1;
      int const nx_latency = (x == 0) ? (_cY*edge_distance) : _cX;
      _chan[nx_out]->SetLatency( nx_latency );
      _chan_cred[nx_out]->SetLatency( nx_latency );
    } else {
      _chan[nx_out]->SetLatency( 1 );
      _chan_cred[nx_out]->SetLatency( 1 );
    }
    _routers[node]->AddOutputChannel( _chan[nx_out], _chan_cred[nx_out] );
    _routers[node]->AddInputChannel( _chan[nx_in], _chan_cred[nx_in] );

    if(gTrace){
      cout<<"Link "<<" "<<nx_out<<" "<<nx_in<<" "<<node<<" "<<_chan[nx_out]->GetLatency()<<endl;
    }

    // Port 2: +y channel
    if(use_noc_latency) {
      int const edge_distance = (_xcount / 2) > 0 ? (_xcount / 2) : 1;
      int const py_latency = (y == _ycount-1) ? (_cX*edge_distance) : _cY;
      _chan[py_out]->SetLatency( py_latency );
      _chan_cred[py_out]->SetLatency( py_latency );
    } else {
      _chan[py_out]->SetLatency( 1 );
      _chan_cred[py_out]->SetLatency( 1 );
    }
    _routers[node]->AddOutputChannel( _chan[py_out], _chan_cred[py_out] );
    _routers[node]->AddInputChannel( _chan[py_in], _chan_cred[py_in] );
    
    if(gTrace){
      cout<<"Link "<<" "<<py_out<<" "<<py_in<<" "<<node<<" "<<_chan[py_out]->GetLatency()<<endl;
    }

    // Port 3: -y channel
    if(use_noc_latency){
      int const edge_distance = (_xcount / 2) > 0 ? (_xcount / 2) : 1;
      int const ny_latency = (y == 0) ? (_cX*edge_distance) : _cY;
      _chan[ny_out]->SetLatency( ny_latency );
      _chan_cred[ny_out]->SetLatency( ny_latency );
    } else {
      _chan[ny_out]->SetLatency( 1 );
      _chan_cred[ny_out]->SetLatency( 1 );
    }
    _routers[node]->AddOutputChannel( _chan[ny_out], _chan_cred[ny_out] );
    _routers[node]->AddInputChannel( _chan[ny_in], _chan_cred[ny_in] );    

    if(gTrace){
      cout<<"Link "<<" "<<ny_out<<" "<<ny_in<<" "<<node<<" "<<_chan[ny_out]->GetLatency()<<endl;
    }
    
  }    

  // Check that all processors were connected to the network
  for ( int i = 0 ; i < _nodes ; i++ ) 
    assert( channel_vector[i] == true ) ;
  
  if(gTrace){
    cout<<"Setup Finished Link"<<endl;
  }
}


// ----------------------------------------------------------------------
//
//  Routing Helper Functions
//
// ----------------------------------------------------------------------

int CMesh::NodeToRouter( int address ) {

  int const fine_width = _cX * cmesh_x_count();
  int const fine_x = address % fine_width;
  int const fine_y = address / fine_width;
  int const x = fine_x / _cX;
  int const y = fine_y / _cY;
  int router = cmesh_router_id(x, y);
  
  return router ;
}

int CMesh::NodeToPort( int address ) {
  
  int const fine_width = _cX * cmesh_x_count();
  int const fine_x = address % fine_width;
  int const fine_y = address / fine_width;
  int const x = fine_x % _cX;
  int const y = fine_y % _cY;

  return _cX * y + x;
}

// ----------------------------------------------------------------------
//
//  Routing Functions
//
// ----------------------------------------------------------------------

// Concentrated Mesh: X-Y
int cmesh_xy( int cur, int dest ) {

  const int POSITIVE_X = 0 ;
  const int NEGATIVE_X = 1 ;
  const int POSITIVE_Y = 2 ;
  const int NEGATIVE_Y = 3 ;

  int const x_count = cmesh_x_count();
  int const y_count = cmesh_y_count();
  int cur_y  = cmesh_router_y(cur);
  int cur_x  = cmesh_router_x(cur);
  int dest_y = cmesh_router_y(dest);
  int dest_x = cmesh_router_x(dest);

  // Dimension-order Routing: x , y
  if (cur_x < dest_x) {
    // Express?
    if ((dest_x - cur_x) > 1){
      if (cur_y == 0)
    	return gC + NEGATIVE_Y ;
      if (cur_y == (y_count-1))
    	return gC + POSITIVE_Y ;
    }
    return gC + POSITIVE_X ;
  }
  if (cur_x > dest_x) {
    // Express ? 
    if ((cur_x - dest_x) > 1){
      if (cur_y == 0)
    	return gC + NEGATIVE_Y ;
      if (cur_y == (y_count-1))
    	return gC + POSITIVE_Y ;
    }
    return gC + NEGATIVE_X ;
  }
  if (cur_y < dest_y) {
    // Express?
    if ((dest_y - cur_y) > 1) {
      if (cur_x == 0)
    	return gC + NEGATIVE_X ;
      if (cur_x == (x_count-1))
    	return gC + POSITIVE_X ;
    }
    return gC + POSITIVE_Y ;
  }
  if (cur_y > dest_y) {
    // Express ?
    if ((cur_y - dest_y) > 1 ){
      if (cur_x == 0)
    	return gC + NEGATIVE_X ;
      if (cur_x == (x_count-1))
    	return gC + POSITIVE_X ;
    }
    return gC + NEGATIVE_Y ;
  }
  return 0;
}

// Concentrated Mesh: Y-X
int cmesh_yx( int cur, int dest ) {
  const int POSITIVE_X = 0 ;
  const int NEGATIVE_X = 1 ;
  const int POSITIVE_Y = 2 ;
  const int NEGATIVE_Y = 3 ;

  int const x_count = cmesh_x_count();
  int const y_count = cmesh_y_count();
  int cur_y  = cmesh_router_y(cur);
  int cur_x  = cmesh_router_x(cur);
  int dest_y = cmesh_router_y(dest);
  int dest_x = cmesh_router_x(dest);

  // Dimension-order Routing: y, x
  if (cur_y < dest_y) {
    // Express?
    if ((dest_y - cur_y) > 1) {
      if (cur_x == 0)
    	return gC + NEGATIVE_X ;
      if (cur_x == (x_count-1))
    	return gC + POSITIVE_X ;
    }
    return gC + POSITIVE_Y ;
  }
  if (cur_y > dest_y) {
    // Express ?
    if ((cur_y - dest_y) > 1 ){
      if (cur_x == 0)
    	return gC + NEGATIVE_X ;
      if (cur_x == (x_count-1))
    	return gC + POSITIVE_X ;
    }
    return gC + NEGATIVE_Y ;
  }
  if (cur_x < dest_x) {
    // Express?
    if ((dest_x - cur_x) > 1){
      if (cur_y == 0)
    	return gC + NEGATIVE_Y ;
      if (cur_y == (y_count-1))
    	return gC + POSITIVE_Y ;
    }
    return gC + POSITIVE_X ;
  }
  if (cur_x > dest_x) {
    // Express ? 
    if ((cur_x - dest_x) > 1){
      if (cur_y == 0)
    	return gC + NEGATIVE_Y ;
      if (cur_y == (y_count-1))
    	return gC + POSITIVE_Y ;
    }
    return gC + NEGATIVE_X ;
  }
  return 0;
}

void xy_yx_cmesh( const Router *r, const Flit *f, int in_channel, 
		  OutputSet *outputs, bool inject )
{

  // ( Traffic Class , Routing Order ) -> Virtual Channel Range
  int vcBegin = 0, vcEnd = gNumVCs-1;
  if ( f->type == Flit::READ_REQUEST ) {
    vcBegin = gReadReqBeginVC;
    vcEnd = gReadReqEndVC;
  } else if ( f->type == Flit::WRITE_REQUEST ) {
    vcBegin = gWriteReqBeginVC;
    vcEnd = gWriteReqEndVC;
  } else if ( f->type ==  Flit::READ_REPLY ) {
    vcBegin = gReadReplyBeginVC;
    vcEnd = gReadReplyEndVC;
  } else if ( f->type ==  Flit::WRITE_REPLY ) {
    vcBegin = gWriteReplyBeginVC;
    vcEnd = gWriteReplyEndVC;
  }
  assert(((f->vc >= vcBegin) && (f->vc <= vcEnd)) || (inject && (f->vc < 0)));

  int out_port;

  if(inject) {

    out_port = -1;

  } else {

    // Current Router
    int cur_router = r->GetID();

    // Destination Router
    int dest_router = CMesh::NodeToRouter( f->dest ) ;  

    if (dest_router == cur_router) {

      // Forward to processing element
      out_port = CMesh::NodeToPort( f->dest );      

    } else {

      // Forward to neighbouring router

      //each class must have at least 2 vcs assigned or else xy_yx will deadlock
      int const available_vcs = (vcEnd - vcBegin + 1) / 2;
      assert(available_vcs > 0);

      // randomly select dimension order at first hop
      bool x_then_y = ((in_channel < gC) ?
		       (RandomInt(1) > 0) :
		       (f->vc < (vcBegin + available_vcs)));

      if(x_then_y) {
	out_port = cmesh_xy( cur_router, dest_router );
	vcEnd -= available_vcs;
      } else {
	out_port = cmesh_yx( cur_router, dest_router );
	vcBegin += available_vcs;
      }
    }

  }

  outputs->Clear();

  outputs->AddRange( out_port , vcBegin, vcEnd );
}

// ----------------------------------------------------------------------
//
//  Concentrated Mesh: Random XY-YX w/o Express Links
//
//   <int> cur:  current router address 
///  <int> dest: destination router address 
//
// ----------------------------------------------------------------------

int cmesh_xy_no_express( int cur, int dest ) {
  
  const int POSITIVE_X = 0 ;
  const int NEGATIVE_X = 1 ;
  const int POSITIVE_Y = 2 ;
  const int NEGATIVE_Y = 3 ;

  const int cur_y  = cmesh_router_y(cur);
  const int cur_x  = cmesh_router_x(cur);
  const int dest_y = cmesh_router_y(dest);
  const int dest_x = cmesh_router_x(dest);


  //  Note: channel numbers bellow gC (degree of concentration) are
  //        injection and ejection links

  // Dimension-order Routing: X , Y
  if (cur_x < dest_x) {
    return gC + POSITIVE_X ;
  }
  if (cur_x > dest_x) {
    return gC + NEGATIVE_X ;
  }
  if (cur_y < dest_y) {
    return gC + POSITIVE_Y ;
  }
  if (cur_y > dest_y) {
    return gC + NEGATIVE_Y ;
  }
  return 0;
}

int cmesh_yx_no_express( int cur, int dest ) {

  const int POSITIVE_X = 0 ;
  const int NEGATIVE_X = 1 ;
  const int POSITIVE_Y = 2 ;
  const int NEGATIVE_Y = 3 ;
  
  const int cur_y  = cmesh_router_y(cur);
  const int cur_x  = cmesh_router_x(cur);
  const int dest_y = cmesh_router_y(dest);
  const int dest_x = cmesh_router_x(dest);

  //  Note: channel numbers bellow gC (degree of concentration) are
  //        injection and ejection links

  // Dimension-order Routing: X , Y
  if (cur_y < dest_y) {
    return gC + POSITIVE_Y ;
  }
  if (cur_y > dest_y) {
    return gC + NEGATIVE_Y ;
  }
  if (cur_x < dest_x) {
    return gC + POSITIVE_X ;
  }
  if (cur_x > dest_x) {
    return gC + NEGATIVE_X ;
  }
  return 0;
}

void xy_yx_no_express_cmesh( const Router *r, const Flit *f, int in_channel, 
			     OutputSet *outputs, bool inject )
{
  // ( Traffic Class , Routing Order ) -> Virtual Channel Range
  int vcBegin = 0, vcEnd = gNumVCs-1;
  if ( f->type == Flit::READ_REQUEST ) {
    vcBegin = gReadReqBeginVC;
    vcEnd = gReadReqEndVC;
  } else if ( f->type == Flit::WRITE_REQUEST ) {
    vcBegin = gWriteReqBeginVC;
    vcEnd = gWriteReqEndVC;
  } else if ( f->type ==  Flit::READ_REPLY ) {
    vcBegin = gReadReplyBeginVC;
    vcEnd = gReadReplyEndVC;
  } else if ( f->type ==  Flit::WRITE_REPLY ) {
    vcBegin = gWriteReplyBeginVC;
    vcEnd = gWriteReplyEndVC;
  }
  assert(((f->vc >= vcBegin) && (f->vc <= vcEnd)) || (inject && (f->vc < 0)));

  int out_port;

  if(inject) {

    out_port = -1;

  } else {

    // Current Router
    int cur_router = r->GetID();

    // Destination Router
    int dest_router = CMesh::NodeToRouter( f->dest );  

    if (dest_router == cur_router) {

      // Forward to processing element
      out_port = CMesh::NodeToPort( f->dest );

    } else {

      // Forward to neighbouring router
    
      //each class must have at least 2 vcs assigned or else xy_yx will deadlock
      int const available_vcs = (vcEnd - vcBegin + 1) / 2;
      assert(available_vcs > 0);

      // randomly select dimension order at first hop
      bool x_then_y = ((in_channel < gC) ?
		       (RandomInt(1) > 0) :
		       (f->vc < (vcBegin + available_vcs)));

      if(x_then_y) {
	out_port = cmesh_xy_no_express( cur_router, dest_router );
	vcEnd -= available_vcs;
      } else {
	out_port = cmesh_yx_no_express( cur_router, dest_router );
	vcBegin += available_vcs;
      }
    }
  }

  outputs->Clear();

  outputs->AddRange( out_port , vcBegin, vcEnd );
}
//============================================================
//
//=====
int cmesh_next( int cur, int dest ) {

  const int POSITIVE_X = 0 ;
  const int NEGATIVE_X = 1 ;
  const int POSITIVE_Y = 2 ;
  const int NEGATIVE_Y = 3 ;
  
  int const x_count = cmesh_x_count();
  int const y_count = cmesh_y_count();
  int cur_y  = cmesh_router_y(cur);
  int cur_x  = cmesh_router_x(cur);
  int dest_y = cmesh_router_y(dest);
  int dest_x = cmesh_router_x(dest);

  // Dimension-order Routing: x , y
  if (cur_x < dest_x) {
    // Express?
    if ((dest_x - cur_x) > x_count/2-1){
      if (cur_y == 0)
	return gC + NEGATIVE_Y ;
      if (cur_y == (y_count-1))
	return gC + POSITIVE_Y ;
    }
    return gC + POSITIVE_X ;
  }
  if (cur_x > dest_x) {
    // Express ? 
    if ((cur_x - dest_x) > x_count/2-1){
      if (cur_y == 0)
	return gC + NEGATIVE_Y ;
      if (cur_y == (y_count-1)) 
	return gC + POSITIVE_Y ;
    }
    return gC + NEGATIVE_X ;
  }
  if (cur_y < dest_y) {
    // Express?
    if ((dest_y - cur_y) > y_count/2-1) {
      if (cur_x == 0)
	return gC + NEGATIVE_X ;
      if (cur_x == (x_count-1))
	return gC + POSITIVE_X ;
    }
    return gC + POSITIVE_Y ;
  }
  if (cur_y > dest_y) {
    // Express ?
    if ((cur_y - dest_y) > y_count/2-1){
      if (cur_x == 0)
	return gC + NEGATIVE_X ;
      if (cur_x == (x_count-1))
	return gC + POSITIVE_X ;
    }
    return gC + NEGATIVE_Y ;
  }

  assert(false);
  return -1;
}

void dor_cmesh( const Router *r, const Flit *f, int in_channel, 
		OutputSet *outputs, bool inject )
{
  // ( Traffic Class , Routing Order ) -> Virtual Channel Range
  int vcBegin = 0, vcEnd = gNumVCs-1;
  if ( f->type == Flit::READ_REQUEST ) {
    vcBegin = gReadReqBeginVC;
    vcEnd = gReadReqEndVC;
  } else if ( f->type == Flit::WRITE_REQUEST ) {
    vcBegin = gWriteReqBeginVC;
    vcEnd = gWriteReqEndVC;
  } else if ( f->type ==  Flit::READ_REPLY ) {
    vcBegin = gReadReplyBeginVC;
    vcEnd = gReadReplyEndVC;
  } else if ( f->type ==  Flit::WRITE_REPLY ) {
    vcBegin = gWriteReplyBeginVC;
    vcEnd = gWriteReplyEndVC;
  }
  assert(((f->vc >= vcBegin) && (f->vc <= vcEnd)) || (inject && (f->vc < 0)));

  int out_port;

  if(inject) {

    out_port = -1;

  } else {

    // Current Router
    int cur_router = r->GetID();

    // Destination Router
    int dest_router = CMesh::NodeToRouter( f->dest ) ;  
  
    if (dest_router == cur_router) {

      // Forward to processing element
      out_port = CMesh::NodeToPort( f->dest ) ;

    } else {

      // Forward to neighbouring router
      out_port = cmesh_next( cur_router, dest_router );
    }
  }

  outputs->Clear();

  outputs->AddRange( out_port, vcBegin, vcEnd);
}

//============================================================
//
//=====
int cmesh_next_no_express( int cur, int dest ) {

  const int POSITIVE_X = 0 ;
  const int NEGATIVE_X = 1 ;
  const int POSITIVE_Y = 2 ;
  const int NEGATIVE_Y = 3 ;
  
  int cur_y  = cmesh_router_y(cur);
  int cur_x  = cmesh_router_x(cur);
  int dest_y = cmesh_router_y(dest);
  int dest_x = cmesh_router_x(dest);

  // Dimension-order Routing: x , y
  if (cur_x < dest_x) {
    return gC + POSITIVE_X ;
  }
  if (cur_x > dest_x) {
    return gC + NEGATIVE_X ;
  }
  if (cur_y < dest_y) {
    return gC + POSITIVE_Y ;
  }
  if (cur_y > dest_y) {
    return gC + NEGATIVE_Y ;
  }
  assert(false);
  return -1;
}

void dor_no_express_cmesh( const Router *r, const Flit *f, int in_channel, 
			   OutputSet *outputs, bool inject )
{
  // ( Traffic Class , Routing Order ) -> Virtual Channel Range
  int vcBegin = 0, vcEnd = gNumVCs-1;
  if ( f->type == Flit::READ_REQUEST ) {
    vcBegin = gReadReqBeginVC;
    vcEnd = gReadReqEndVC;
  } else if ( f->type == Flit::WRITE_REQUEST ) {
    vcBegin = gWriteReqBeginVC;
    vcEnd = gWriteReqEndVC;
  } else if ( f->type ==  Flit::READ_REPLY ) {
    vcBegin = gReadReplyBeginVC;
    vcEnd = gReadReplyEndVC;
  } else if ( f->type ==  Flit::WRITE_REPLY ) {
    vcBegin = gWriteReplyBeginVC;
    vcEnd = gWriteReplyEndVC;
  }
  assert(((f->vc >= vcBegin) && (f->vc <= vcEnd)) || (inject && (f->vc < 0)));

  int out_port;

  if(inject) {

    out_port = -1;

  } else {

    // Current Router
    int cur_router = r->GetID();

    // Destination Router
    int dest_router = CMesh::NodeToRouter( f->dest ) ;  
  
    if (dest_router == cur_router) {

      // Forward to processing element
      out_port = CMesh::NodeToPort( f->dest );

    } else {

      // Forward to neighbouring router
      out_port = cmesh_next_no_express( cur_router, dest_router );
    }
  }

  outputs->Clear();

  outputs->AddRange( out_port, vcBegin, vcEnd );
}

//============================================================
// Fault-tolerant Wild-First Routing (WFR / "sandwich") for cmesh.
//
// Supports a single link fault in EITHER dimension via two virtual networks
// (NSDI'24 libtpunet sections 4.1/4.2). The base order is chosen per packet at
// the first hop by a global fault look-ahead:
//   VN-A: XY-DOR + one wild-Y hop  -> sandwiches X -> dodges X-link faults
//   VN-B: YX-DOR + one wild-X hop  -> sandwiches Y -> dodges Y-link faults
//
// Deadlock-free with 4 VC classes (>= 4 VCs, 8 recommended): each VN is a
// 2-VC escalation network (wild hop emitted on the VN's phase0 quarter, then
// f->ph escalates so the resume hop routes on the phase1 quarter -- the lone
// reverse-dimension turn lands only on the one-way phase0->phase1 edge, so each
// VN subgraph is pure DOR = acyclic). VN-A (low half) and VN-B (high half) share
// no VCs and no packet crosses between them -> independent virtual networks ->
// combined channel-dependency graph acyclic.
//
// f->ph encodes (VN, phase): 0=A.phase0, 1=A.phase1, 2=B.phase0, 3=B.phase1.
// Coverage: any single link fault (X or Y). A fault in the un-sandwiched
// dimension of both base orders, or a second wild hop, aborts loudly via
// Error() rather than misrouting onto a faulty link.
//============================================================
void wfr_cmesh( const Router *r, const Flit *f, int in_channel,
		OutputSet *outputs, bool inject )
{
  // Traffic-class VC band.
  int vcBegin = 0, vcEnd = gNumVCs - 1;
  if ( f->type == Flit::READ_REQUEST ) {
    vcBegin = gReadReqBeginVC;  vcEnd = gReadReqEndVC;
  } else if ( f->type == Flit::WRITE_REQUEST ) {
    vcBegin = gWriteReqBeginVC; vcEnd = gWriteReqEndVC;
  } else if ( f->type == Flit::READ_REPLY ) {
    vcBegin = gReadReplyBeginVC; vcEnd = gReadReplyEndVC;
  } else if ( f->type == Flit::WRITE_REPLY ) {
    vcBegin = gWriteReplyBeginVC; vcEnd = gWriteReplyEndVC;
  }
  // NOTE: intentionally no assert(f->vc in band): the escalation hop routes a
  // phase0-quarter flit onto the phase1-quarter band (one-way VC escalation),
  // and the first hop moves the injected flit into its chosen VN's quarter.

  outputs->Clear();

  if ( inject ) {
    outputs->AddRange( -1, vcBegin, vcEnd );   // VN is chosen at the first hop
    return;
  }

  int cur_router  = r->GetID();
  int dest_router = CMesh::NodeToRouter( f->dest );

  if ( dest_router == cur_router ) {
    // Local ejection: offer the full class band (no phase split at the dest).
    outputs->AddRange( CMesh::NodeToPort( f->dest ), vcBegin, vcEnd );
    return;
  }

  // Choose the virtual network on the first hop (from a local NI port) via
  // fault look-ahead; deterministic in (src, dst, faults), so every flit of a
  // packet picks the same VN. Afterwards the (VN, phase) rides in f->ph.
  int code;
  if ( in_channel < gC ) {
    int vn = cmesh_wfr_choose_vn( cur_router, dest_router );
    if ( vn < 0 ) {
      r->Error("wfr_cmesh: no fault-tolerant route (fault in the un-sandwiched "
	       "dimension of both base orders, or needs >1 wild hop)");
    }
    code = vn * 2;                   // phase0 of the chosen VN
    f->ph = code;
  } else {
    code = ( f->ph >= 0 && f->ph <= 3 ) ? f->ph : 0;
  }
  int vn    = code / 2;              // 0 = VN-A (XY+wildY), 1 = VN-B (YX+wildX)
  int phase = code % 2;              // 0 = no wild hop yet, 1 = escalated

  int cur_x  = cmesh_router_x(cur_router),  cur_y  = cmesh_router_y(cur_router);
  int dest_x = cmesh_router_x(dest_router), dest_y = cmesh_router_y(dest_router);
  int x_count = cmesh_x_count(), y_count = cmesh_y_count();

  int out_port = -1;

  if ( vn == 0 ) {
    // ===== VN-A: XY-DOR base, wild-Y dodges X-link faults =====
    if ( cur_x != dest_x ) {                       // X phase (sandwiched)
      int xport = gC + ( (cur_x < dest_x) ? WFR_POS_X : WFR_NEG_X );
      if ( !r->IsFaultyOutput(xport) ) {
        out_port = xport;
      } else if ( phase == 0 ) {
        int cand[2]; int ncand = 0;
        if ( cur_y < dest_y )      { cand[ncand++] = WFR_POS_Y; cand[ncand++] = WFR_NEG_Y; }
        else if ( cur_y > dest_y ) { cand[ncand++] = WFR_NEG_Y; cand[ncand++] = WFR_POS_Y; }
        else                       { cand[ncand++] = WFR_POS_Y; cand[ncand++] = WFR_NEG_Y; }
        int chosen = -1;
        for ( int i = 0; i < ncand; ++i ) {
          bool inb = (cand[i] == WFR_POS_Y) ? (cur_y + 1 < y_count) : (cur_y > 0);
          int yp = gC + cand[i];
          if ( inb && !r->IsFaultyOutput(yp) ) { chosen = yp; break; }
        }
        if ( chosen < 0 ) r->Error("wfr_cmesh: no valid wild-Y hop to dodge a faulty X link");
        out_port = chosen;
        f->ph = code + 1;            // escalate A.phase0 -> A.phase1 downstream
      } else {
        r->Error("wfr_cmesh: second X-link fault on the VN-A detour (single-fault coverage)");
      }
    } else {                                        // Y phase (final dimension)
      int yport = gC + ( (cur_y < dest_y) ? WFR_POS_Y : WFR_NEG_Y );
      if ( r->IsFaultyOutput(yport) )
        r->Error("wfr_cmesh: faulty Y link on VN-A's final dimension");
      out_port = yport;
    }
  } else {
    // ===== VN-B: YX-DOR base, wild-X dodges Y-link faults =====
    if ( cur_y != dest_y ) {                        // Y phase (sandwiched)
      int yport = gC + ( (cur_y < dest_y) ? WFR_POS_Y : WFR_NEG_Y );
      if ( !r->IsFaultyOutput(yport) ) {
        out_port = yport;
      } else if ( phase == 0 ) {
        int cand[2]; int ncand = 0;
        if ( cur_x < dest_x )      { cand[ncand++] = WFR_POS_X; cand[ncand++] = WFR_NEG_X; }
        else if ( cur_x > dest_x ) { cand[ncand++] = WFR_NEG_X; cand[ncand++] = WFR_POS_X; }
        else                       { cand[ncand++] = WFR_POS_X; cand[ncand++] = WFR_NEG_X; }
        int chosen = -1;
        for ( int i = 0; i < ncand; ++i ) {
          bool inb = (cand[i] == WFR_POS_X) ? (cur_x + 1 < x_count) : (cur_x > 0);
          int xp = gC + cand[i];
          if ( inb && !r->IsFaultyOutput(xp) ) { chosen = xp; break; }
        }
        if ( chosen < 0 ) r->Error("wfr_cmesh: no valid wild-X hop to dodge a faulty Y link");
        out_port = chosen;
        f->ph = code + 1;            // escalate B.phase0 -> B.phase1 downstream
      } else {
        r->Error("wfr_cmesh: second Y-link fault on the VN-B detour (single-fault coverage)");
      }
    } else {                                        // X phase (final dimension)
      int xport = gC + ( (cur_x < dest_x) ? WFR_POS_X : WFR_NEG_X );
      if ( r->IsFaultyOutput(xport) )
        r->Error("wfr_cmesh: faulty X link on VN-B's final dimension");
      out_port = xport;
    }
  }

  // VC quarter for THIS hop = current phase code. A wild hop emits on its
  // phase0 quarter (code unchanged here) and bumps f->ph, so the next (resume)
  // hop reads phase1 and escalates -- the only phase0->phase1 crossing.
  //   code 0 -> A.phase0, 1 -> A.phase1, 2 -> B.phase0, 3 -> B.phase1.
  int quarter = (vcEnd - vcBegin + 1) / 4;
  assert(quarter > 0);               // requires >= 4 VCs in the class band
  int lo = vcBegin + code * quarter;
  int hi = (code == 3) ? vcEnd : (vcBegin + (code + 1) * quarter - 1);

  outputs->AddRange( out_port, lo, hi );
}

// Recursive nested sandwich routing for cmesh.
//
// Each hop recomputes the deterministic source-to-destination route and uses the
// next output port. All flits of a packet therefore follow the same path.
// Each hop offers the full traffic-class VC range. Deadlock freedom for this
// VC allocation has not been established.
void wfr_nested_cmesh( const Router *r, const Flit *f, int in_channel,
		       OutputSet *outputs, bool inject )
{
  (void)in_channel;

  int vcBegin = 0, vcEnd = gNumVCs - 1;
  if ( f->type == Flit::READ_REQUEST ) {
    vcBegin = gReadReqBeginVC;  vcEnd = gReadReqEndVC;
  } else if ( f->type == Flit::WRITE_REQUEST ) {
    vcBegin = gWriteReqBeginVC; vcEnd = gWriteReqEndVC;
  } else if ( f->type == Flit::READ_REPLY ) {
    vcBegin = gReadReplyBeginVC; vcEnd = gReadReplyEndVC;
  } else if ( f->type == Flit::WRITE_REPLY ) {
    vcBegin = gWriteReplyBeginVC; vcEnd = gWriteReplyEndVC;
  }

  outputs->Clear();

  if ( inject ) {
    outputs->AddRange( -1, vcBegin, vcEnd );
    return;
  }

  int cur_router  = r->GetID();
  int src_router  = CMesh::NodeToRouter( f->src );
  int dest_router = CMesh::NodeToRouter( f->dest );

  if ( dest_router == cur_router ) {
    outputs->AddRange( CMesh::NodeToPort( f->dest ), vcBegin, vcEnd );
    return;
  }

  vector<int> path;
  if ( !cmesh_nested_route_nodes(src_router, dest_router, "XY", 3, path) ) {
    r->Error("wfr_nested_cmesh: no recursive sandwich route");
  }

  int pos = -1;
  for ( size_t i = 0; i < path.size(); ++i ) {
    if ( path[i] == cur_router ) {
      pos = static_cast<int>(i);
      break;
    }
  }
  if ( pos < 0 || pos + 1 >= static_cast<int>(path.size()) ) {
    r->Error("wfr_nested_cmesh: current router is not on computed source route");
  }

  int out_port = cmesh_nested_port_between(cur_router, path[pos + 1]);
  if ( out_port < 0 ) {
    r->Error("wfr_nested_cmesh: computed route has non-neighbor hop");
  }
  if ( r->IsFaultyOutput(out_port) ) {
    r->Error("wfr_nested_cmesh: computed route uses a faulty output port");
  }

  outputs->AddRange( out_port, vcBegin, vcEnd );
}

void multicast_dor_cmesh( const Router *r, const Flit *f, int in_channel,
			  map<int, vector<int> > &outport_dests )
{
  outport_dests.clear();

  int const cur_router = r->GetID();
  for(size_t i = 0; i < f->dests.size(); ++i) {
    int const dest = f->dests[i];
    int const dest_router = CMesh::NodeToRouter(dest);
    int out_port;

    if(dest_router == cur_router) {
      out_port = CMesh::NodeToPort(dest);
    } else {
      out_port = cmesh_next(cur_router, dest_router);
    }

    outport_dests[out_port].push_back(dest);
  }
}

void multicast_dor_no_express_cmesh( const Router *r, const Flit *f,
				     int in_channel,
				     map<int, vector<int> > &outport_dests )
{
  outport_dests.clear();

  int const cur_router = r->GetID();
  for(size_t i = 0; i < f->dests.size(); ++i) {
    int const dest = f->dests[i];
    int const dest_router = CMesh::NodeToRouter(dest);
    int out_port;

    if(dest_router == cur_router) {
      out_port = CMesh::NodeToPort(dest);
    } else {
      out_port = cmesh_next_no_express(cur_router, dest_router);
    }

    outport_dests[out_port].push_back(dest);
  }
}
