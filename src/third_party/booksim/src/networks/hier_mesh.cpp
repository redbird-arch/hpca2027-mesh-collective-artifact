/*
 * hier_mesh.cpp
 *
 * Hierarchical mesh topology: a grid of chiplets, each containing a mesh
 * of routers. Topologically identical to a flat rectangular mesh, but
 * inter-chiplet channels have higher latency than intra-chiplet channels.
 */

#include "booksim.hpp"
#include <vector>
#include <sstream>
#include <cassert>
#include <algorithm>
#include "hier_mesh.hpp"
#include "globals.hpp"
#include "misc_utils.hpp"
#include "config_utils.hpp"
#include "routefunc.hpp"


HierMesh::HierMesh( const Configuration &config, const string & name ) :
  Network( config, name )
{
  _ComputeSize( config );
  _Alloc( );
  _BuildNet( config );
}

void HierMesh::_ComputeSize( const Configuration &config )
{
  // Parse chiplet grid sizes
  string chip_str = config.GetStr( "hmesh_chip_sizes" );
  if ( chip_str.empty() ) {
    Error( "hmesh_chip_sizes must be specified for hmesh topology" );
  }
  _chip_sizes = tokenize_int( chip_str );

  // Parse per-chiplet node sizes
  string node_str = config.GetStr( "hmesh_node_sizes" );
  if ( node_str.empty() ) {
    Error( "hmesh_node_sizes must be specified for hmesh topology" );
  }
  _node_sizes = tokenize_int( node_str );

  _n = (int)_chip_sizes.size();
  if ( (int)_node_sizes.size() != _n ) {
    Error( "hmesh_chip_sizes length (" + to_string(_chip_sizes.size()) +
           ") does not match hmesh_node_sizes length (" + to_string(_node_sizes.size()) + ")" );
  }

  // Compute global dimensions
  _global_sizes.resize( _n );
  _size = 1;
  for ( int d = 0; d < _n; ++d ) {
    if ( _chip_sizes[d] <= 0 || _node_sizes[d] <= 0 ) {
      Error( "hmesh dimensions must be positive" );
    }
    _global_sizes[d] = _chip_sizes[d] * _node_sizes[d];
    _size *= _global_sizes[d];
  }

  // Inter-chiplet link latency and bandwidth
  _interchip_latency = config.GetInt( "hmesh_interchip_latency" );
  _interchip_serdes = config.GetInt( "hmesh_interchip_serdes" );

  // Set globals so mesh routing functions work
  gN = _n;
  gKvec = _global_sizes;
  gChipSizes = _chip_sizes;
  gNodeSizes = _node_sizes;

  // Set gK for backward compatibility
  bool uniform = true;
  for ( int d = 1; d < _n; ++d ) {
    if ( _global_sizes[d] != _global_sizes[0] ) {
      uniform = false;
      break;
    }
  }
  gK = uniform ? _global_sizes[0] : -1;

  _channels = 2 * _n * _size;
  _nodes = _size;
}

int HierMesh::_DimStride( int dim ) const
{
  int stride = 1;
  for ( int d = 0; d < dim; ++d ) {
    stride *= _global_sizes[d];
  }
  return stride;
}

bool HierMesh::_CrossesChipBoundary( int node, int dim, bool right ) const
{
  int stride = _DimStride( dim );
  int coord = ( node / stride ) % _global_sizes[dim];
  int chip_idx = coord / _node_sizes[dim];

  int neighbor_coord;
  if ( right ) {
    neighbor_coord = ( coord + 1 ) % _global_sizes[dim];
  } else {
    neighbor_coord = ( coord - 1 + _global_sizes[dim] ) % _global_sizes[dim];
  }
  int neighbor_chip = neighbor_coord / _node_sizes[dim];

  return chip_idx != neighbor_chip;
}

void HierMesh::_BuildNet( const Configuration &config )
{
  int left_node;
  int right_node;

  int right_input;
  int left_input;

  int right_output;
  int left_output;

  ostringstream router_name;

  bool use_noc_latency;
  use_noc_latency = (config.GetInt("use_noc_latency")==1);

  for ( int node = 0; node < _size; ++node ) {

    router_name << "router";

    if ( _size > 1 ) {
      for ( int dim = _n - 1; dim >= 0; --dim ) {
	router_name << "_" << ( node / _DimStride( dim ) ) % _global_sizes[dim];
      }
    }

    _routers[node] = Router::NewRouter( config, this, router_name.str( ),
					node, 2*_n + _injection_ports, 2*_n + _injection_ports );
    _timed_modules.push_back(_routers[node]);

    router_name.str("");

    for ( int dim = 0; dim < _n; ++dim ) {

      left_node  = _LeftNode( node, dim );
      right_node = _RightNode( node, dim );

      // Determine latency and serialization: inter-chiplet links are slower
      bool right_cross = _CrossesChipBoundary( node, dim, true );
      bool left_cross = _CrossesChipBoundary( node, dim, false );
      int right_latency = right_cross ? _interchip_latency : 1;
      int left_latency = left_cross ? _interchip_latency : 1;

      // Get the input channel numbers
      right_input = _LeftChannel( right_node, dim );
      left_input  = _RightChannel( left_node, dim );

      // Add input channels
      _routers[node]->AddInputChannel( _chan[right_input], _chan_cred[right_input] );
      _routers[node]->AddInputChannel( _chan[left_input], _chan_cred[left_input] );

      // Set input channel latency
      // right_input comes from right neighbor going left (so it crosses boundary if right neighbor is in different chiplet)
      // left_input comes from left neighbor going right (so it crosses boundary if left neighbor is in different chiplet)
      if(use_noc_latency){
	_chan[right_input]->SetLatency( right_latency );
	_chan[left_input]->SetLatency( left_latency );
	_chan_cred[right_input]->SetLatency( right_latency );
	_chan_cred[left_input]->SetLatency( left_latency );
      } else {
	_chan[right_input]->SetLatency( 1 );
	_chan[left_input]->SetLatency( 1 );
	_chan_cred[right_input]->SetLatency( 1 );
	_chan_cred[left_input]->SetLatency( 1 );
      }

      // Get the output channel numbers
      right_output = _RightChannel( node, dim );
      left_output  = _LeftChannel( node, dim );

      // Add output channels
      _routers[node]->AddOutputChannel( _chan[right_output], _chan_cred[right_output] );
      _routers[node]->AddOutputChannel( _chan[left_output], _chan_cred[left_output] );

      // Set output channel latency
      if(use_noc_latency){
	_chan[right_output]->SetLatency( right_latency );
	_chan[left_output]->SetLatency( left_latency );
	_chan_cred[right_output]->SetLatency( right_latency );
	_chan_cred[left_output]->SetLatency( left_latency );
      } else {
	_chan[right_output]->SetLatency( 1 );
	_chan[left_output]->SetLatency( 1 );
	_chan_cred[right_output]->SetLatency( 1 );
	_chan_cred[left_output]->SetLatency( 1 );
      }

      // Set serialization for inter-chiplet flit channels (not credits)
      if(_interchip_serdes > 1) {
	if(right_cross) {
	  _chan[right_output]->SetCyclesPerFlit( _interchip_serdes );
	  _chan[right_input]->SetCyclesPerFlit( _interchip_serdes );
	}
	if(left_cross) {
	  _chan[left_output]->SetCyclesPerFlit( _interchip_serdes );
	  _chan[left_input]->SetCyclesPerFlit( _interchip_serdes );
	}
      }
    }

    // Injection and ejection channels, always 1 latency
    for ( int p = 0; p < _injection_ports; ++p ) {
      int idx = node * _injection_ports + p;
      _routers[node]->AddInputChannel( _inject[idx], _inject_cred[idx] );
      _routers[node]->AddOutputChannel( _eject[idx], _eject_cred[idx] );
      _inject[idx]->SetLatency( 1 );
      _eject[idx]->SetLatency( 1 );
    }
    _inject[node]->SetLatency( 1 );
    _eject[node]->SetLatency( 1 );
  }
}

int HierMesh::_LeftChannel( int node, int dim )
{
  int base = 2*_n*node;
  int off  = 2*dim + 1;
  return ( base + off );
}

int HierMesh::_RightChannel( int node, int dim )
{
  int base = 2*_n*node;
  int off  = 2*dim;
  return ( base + off );
}

int HierMesh::_LeftNode( int node, int dim )
{
  int stride = _DimStride( dim );
  int k = _global_sizes[dim];
  int loc_in_dim = ( node / stride ) % k;
  int left_node;
  if ( loc_in_dim == 0 ) {
    left_node = node + (k-1)*stride;
  } else {
    left_node = node - stride;
  }
  return left_node;
}

int HierMesh::_RightNode( int node, int dim )
{
  int stride = _DimStride( dim );
  int k = _global_sizes[dim];
  int loc_in_dim = ( node / stride ) % k;
  int right_node;
  if ( loc_in_dim == ( k-1 ) ) {
    right_node = node - (k-1)*stride;
  } else {
    right_node = node + stride;
  }
  return right_node;
}

void HierMesh::RegisterRoutingFunctions() {
  // Register hmesh aliases that point to the same mesh routing functions.
  // The routing lookup constructs "routingfunc_topology", so we need
  // "_hmesh" entries that map to the existing "_mesh" implementations.
  for ( map<string, tRoutingFunction>::const_iterator it = gRoutingFunctionMap.begin();
        it != gRoutingFunctionMap.end(); ++it ) {
    const string &name = it->first;
    // Find entries ending with "_mesh" and create "_hmesh" aliases
    if ( name.size() > 5 && name.substr(name.size() - 5) == "_mesh" ) {
      string hmesh_name = name.substr(0, name.size() - 5) + "_hmesh";
      gRoutingFunctionMap[hmesh_name] = it->second;
    }
  }
  for ( map<string, tMulticastRoutingFunction>::const_iterator it = gMCRoutingFunctionMap.begin();
        it != gMCRoutingFunctionMap.end(); ++it ) {
    const string &name = it->first;
    if ( name.size() > 5 && name.substr(name.size() - 5) == "_mesh" ) {
      string hmesh_name = name.substr(0, name.size() - 5) + "_hmesh";
      gMCRoutingFunctionMap[hmesh_name] = it->second;
    }
  }
}

double HierMesh::Capacity( ) const
{
  int min_k = *min_element( _global_sizes.begin(), _global_sizes.end() );
  return (double)min_k / 8.0;
}
