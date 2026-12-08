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

/*kn.cpp
 *
 *Meshs, cube, torus
 *
 */

#include "booksim.hpp"
#include <vector>
#include <sstream>
#include <ctime>
#include <cassert>
#include <algorithm>
#include "kncube.hpp"
#include "random_utils.hpp"
#include "misc_utils.hpp"
#include "config_utils.hpp"
 //#include "iq_router.hpp"


KNCube::KNCube( const Configuration &config, const string & name, bool mesh ) :
Network( config, name )
{
  _mesh = mesh;

  _ComputeSize( config );
  _Alloc( );
  _BuildNet( config );
}

void KNCube::_ComputeSize( const Configuration &config )
{
  _n = config.GetInt( "n" );
  gN = _n;

  string k_sizes_str = config.GetStr( "k_sizes" );
  if ( !k_sizes_str.empty() ) {
    _kvec = tokenize_int( k_sizes_str );
    if ( (int)_kvec.size() != _n ) {
      Error( "k_sizes length (" + to_string(_kvec.size()) + ") does not match n (" + to_string(_n) + ")" );
    }
    for ( int d = 0; d < _n; ++d ) {
      if ( _kvec[d] <= 0 ) {
        Error( "k_sizes contains non-positive dimension size" );
      }
    }
  } else {
    int k = config.GetInt( "k" );
    _kvec.assign( _n, k );
  }

  _size = 1;
  for ( int d = 0; d < _n; ++d ) {
    _size *= _kvec[d];
  }

  gKvec = _kvec;

  // Set gK for backward compatibility: uniform value if all dims equal, else -1
  bool uniform = true;
  for ( int d = 1; d < _n; ++d ) {
    if ( _kvec[d] != _kvec[0] ) {
      uniform = false;
      break;
    }
  }
  gK = uniform ? _kvec[0] : -1;

  _channels = 2*_n*_size;
  _nodes = _size;
  // _injection_ports already set in Network constructor from config
}

int KNCube::_DimStride( int dim ) const
{
  int stride = 1;
  for ( int d = 0; d < dim; ++d ) {
    stride *= _kvec[d];
  }
  return stride;
}

void KNCube::RegisterRoutingFunctions() {

}
void KNCube::_BuildNet( const Configuration &config )
{
  int left_node;
  int right_node;

  int right_input;
  int left_input;

  int right_output;
  int left_output;

  ostringstream router_name;

  //latency type, noc or conventional network
  bool use_noc_latency;
  use_noc_latency = (config.GetInt("use_noc_latency")==1);

  for ( int node = 0; node < _size; ++node ) {

    router_name << "router";

    if ( _size > 1 ) {
      for ( int dim = _n - 1; dim >= 0; --dim ) {
	router_name << "_" << ( node / _DimStride( dim ) ) % _kvec[dim];
      }
    }

    _routers[node] = Router::NewRouter( config, this, router_name.str( ),
					node, 2*_n + _injection_ports, 2*_n + _injection_ports );
    _timed_modules.push_back(_routers[node]);

    router_name.str("");

    for ( int dim = 0; dim < _n; ++dim ) {

      //find the neighbor 
      left_node  = _LeftNode( node, dim );
      right_node = _RightNode( node, dim );

      //
      // Current (N)ode
      // (L)eft node
      // (R)ight node
      //
      //   L--->N<---R
      //   L<---N--->R
      //

      // torus channel is longer due to wrap around
      int latency = _mesh ? 1 : 2 ;

      //get the input channel number
      right_input = _LeftChannel( right_node, dim );
      left_input  = _RightChannel( left_node, dim );

      //add the input channel
      _routers[node]->AddInputChannel( _chan[right_input], _chan_cred[right_input] );
      _routers[node]->AddInputChannel( _chan[left_input], _chan_cred[left_input] );

      //set input channel latency
      if(use_noc_latency){
	_chan[right_input]->SetLatency( latency );
	_chan[left_input]->SetLatency( latency );
	_chan_cred[right_input]->SetLatency( latency );
	_chan_cred[left_input]->SetLatency( latency );
      } else {
	_chan[left_input]->SetLatency( 1 );
	_chan_cred[right_input]->SetLatency( 1 );
	_chan_cred[left_input]->SetLatency( 1 );
	_chan[right_input]->SetLatency( 1 );
      }
      //get the output channel number
      right_output = _RightChannel( node, dim );
      left_output  = _LeftChannel( node, dim );
      
      //add the output channel
      _routers[node]->AddOutputChannel( _chan[right_output], _chan_cred[right_output] );
      _routers[node]->AddOutputChannel( _chan[left_output], _chan_cred[left_output] );

      //set output channel latency
      if(use_noc_latency){
	_chan[right_output]->SetLatency( latency );
	_chan[left_output]->SetLatency( latency );
	_chan_cred[right_output]->SetLatency( latency );
	_chan_cred[left_output]->SetLatency( latency );
      } else {
	_chan[right_output]->SetLatency( 1 );
	_chan[left_output]->SetLatency( 1 );
	_chan_cred[right_output]->SetLatency( 1 );
	_chan_cred[left_output]->SetLatency( 1 );

      }
    }
    //injection and ejection channels, always 1 latency
    for ( int p = 0; p < _injection_ports; ++p ) {
      int idx = node * _injection_ports + p;
      _routers[node]->AddInputChannel( _inject[idx], _inject_cred[idx] );
      _routers[node]->AddOutputChannel( _eject[idx], _eject_cred[idx] );
      _inject[idx]->SetLatency( 1 );
      _eject[idx]->SetLatency( 1 );
    }
  }
  // Set link timing after every router has connected its input channels;
  // a later router's input setup would otherwise overwrite its neighbor's output.
  if(config.GetStr("router") == "adaptive_vct") {
    int latency = config.GetInt("adaptive_link_latency");
    if(latency < 1) Error("adaptive_link_latency must be positive");
    for(int c = 0; c < _channels; ++c) {
      _chan[c]->SetLatency(latency);
      _chan_cred[c]->SetLatency(latency);
    }
  }
}

int KNCube::_LeftChannel( int node, int dim )
{
  // The base channel for a node is 2*_n*node
  int base = 2*_n*node;
  // The offset for a left channel is 2*dim + 1
  int off  = 2*dim + 1;

  return ( base + off );
}

int KNCube::_RightChannel( int node, int dim )
{
  // The base channel for a node is 2*_n*node
  int base = 2*_n*node;
  // The offset for a right channel is 2*dim 
  int off  = 2*dim;
  return ( base + off );
}

int KNCube::_LeftNode( int node, int dim )
{
  int stride = _DimStride( dim );
  int k = _kvec[dim];
  int loc_in_dim = ( node / stride ) % k;
  int left_node;
  // if at the left edge of the dimension, wraparound
  if ( loc_in_dim == 0 ) {
    left_node = node + (k-1)*stride;
  } else {
    left_node = node - stride;
  }

  return left_node;
}

int KNCube::_RightNode( int node, int dim )
{
  int stride = _DimStride( dim );
  int k = _kvec[dim];
  int loc_in_dim = ( node / stride ) % k;
  int right_node;
  // if at the right edge of the dimension, wraparound
  if ( loc_in_dim == ( k-1 ) ) {
    right_node = node - (k-1)*stride;
  } else {
    right_node = node + stride;
  }

  return right_node;
}

int KNCube::GetN( ) const
{
  return _n;
}

int KNCube::GetK( ) const
{
  return _kvec[0];
}

int KNCube::GetK( int dim ) const
{
  return _kvec[dim];
}

/*legacy, not sure how this fits into the new scheme of things*/
void KNCube::InsertRandomFaults( const Configuration &config )
{
  int num_fails = config.GetInt( "link_failures" );
  
  if ( _size && num_fails ) {
    vector<long> save_x;
    vector<double> save_u;
    SaveRandomState( save_x, save_u );
    int fail_seed;
    if ( config.GetStr( "fail_seed" ) == "time" ) {
      fail_seed = int( time( NULL ) );
      cout << "SEED: fail_seed=" << fail_seed << endl;
    } else {
      fail_seed = config.GetInt( "fail_seed" );
    }
    RandomSeed( fail_seed );

    vector<bool> fail_nodes(_size);

    for ( int i = 0; i < _size; ++i ) {
      int node = i;

      // edge test
      bool edge = false;
      for ( int n = 0; n < _n; ++n ) {
	if ( ( ( node % _kvec[n] ) == 0 ) ||
	     ( ( node % _kvec[n] ) == _kvec[n] - 1 ) ) {
	  edge = true;
	}
	node /= _kvec[n];
      }

      if ( edge ) {
	fail_nodes[i] = true;
      } else {
	fail_nodes[i] = false;
      }
    }

    for ( int i = 0; i < num_fails; ++i ) {
      int j = RandomInt( _size - 1 );
      bool available = false;
      int node = -1;
      int chan = -1;
      int t;

      for ( t = 0; ( t < _size ) && (!available); ++t ) {
	int node = ( j + t ) % _size;
       
	if ( !fail_nodes[node] ) {
	  // check neighbors
	  int c = RandomInt( 2*_n - 1 );

	  for ( int n = 0; ( n < 2*_n ) && (!available); ++n ) {
	    chan = ( n + c ) % 2*_n;

	    if ( chan % 1 ) {
	      available = fail_nodes[_LeftNode( node, chan/2 )];
	    } else {
	      available = fail_nodes[_RightNode( node, chan/2 )];
	    }
	  }
	}
	
	if ( !available ) {
	  cout << "skipping " << node << endl;
	}
      }

      if ( t == _size ) {
	Error( "Could not find another possible fault channel" );
      }

      assert(node != -1);
      assert(chan != -1);
      OutChannelFault( node, chan );
      fail_nodes[node] = true;

      for ( int n = 0; ( n < _n ) && available ; ++n ) {
	fail_nodes[_LeftNode( node, n )]  = true;
	fail_nodes[_RightNode( node, n )] = true;
      }

      cout << "failure at node " << node << ", channel " 
	   << chan << endl;
    }

    RestoreRandomState( save_x, save_u );
  }
}

double KNCube::Capacity( ) const
{
  int min_k = *min_element( _kvec.begin(), _kvec.end() );
  return (double)min_k / ( _mesh ? 8.0 : 4.0 );
}
