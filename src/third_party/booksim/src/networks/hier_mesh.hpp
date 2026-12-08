#ifndef _HIER_MESH_HPP_
#define _HIER_MESH_HPP_

#include "network.hpp"
#include <vector>

class HierMesh : public Network {

  int _n;                    // dimensions
  vector<int> _chip_sizes;   // chiplet grid sizes per dimension
  vector<int> _node_sizes;   // nodes per chiplet per dimension
  vector<int> _global_sizes; // total per dimension = chip*node
  int _interchip_latency;
  int _interchip_serdes;  // serialization ratio for inter-chiplet links

  void _ComputeSize( const Configuration &config );
  void _BuildNet( const Configuration &config );

  int _DimStride( int dim ) const;
  int _LeftChannel( int node, int dim );
  int _RightChannel( int node, int dim );
  int _LeftNode( int node, int dim );
  int _RightNode( int node, int dim );
  bool _CrossesChipBoundary( int node, int dim, bool right ) const;

public:
  HierMesh( const Configuration &config, const string &name );
  static void RegisterRoutingFunctions();

  double Capacity( ) const;
};

#endif
