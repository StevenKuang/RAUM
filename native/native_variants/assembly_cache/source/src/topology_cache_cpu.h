#pragma once
#include "exact_cache_common.h"
namespace exact_cache {
struct TopologyCPU {std::vector<int64_t> idx,ii_list,jj_list;};
inline void validate_topology(const Key& key){
 const auto& ii=key.arrays[0];const auto& jj=key.arrays[1];const auto& kk=key.arrays[2];
 const int64_t t0=key.scalars[0],t1=key.scalars[1],Qrows=key.scalars[5];
 if(ii.size()>INT32_MAX||t0<INT32_MIN||t0>INT32_MAX||t1<INT32_MIN||t1>INT32_MAX||t1-t0>INT32_MAX)throw std::invalid_argument("unsupported Schur index capacity");
 if(t1<=t0||ii.size()!=jj.size()||ii.size()!=kk.size())throw std::invalid_argument("unsupported Schur index/window shape");
 for(size_t n=0;n<jj.size();n++){const int j=jj[n],k=kk[n];if(kk[n]<0||kk[n]>=Qrows)throw std::invalid_argument("unsupported raw Schur kk index");if(j>=t1)throw std::invalid_argument("unsupported original Schur boundary: j>=t1");if(k<0||k>=Qrows)throw std::invalid_argument("unsupported Schur kk index");}
}
inline TopologyCPU build_topology(const Key& key){
 validate_topology(key);const int t0=key.scalars[0],t1=key.scalars[1],P=t1-t0;
 const auto& jj=key.arrays[1];const auto& kk=key.arrays[2];
 std::vector<std::vector<int64_t>> graph(P),index(P);
 for(size_t n=0;n<jj.size();n++){const int j=jj[n],k=kk[n];if(j>=t0&&j<=t1){const int t=j-t0;graph[t].push_back(k);index[t].push_back(n);}}
 TopologyCPU out;
 for(int i=0;i<P;i++){for(int j=0;j<P;j++){for(size_t k=0;k<graph[i].size();k++){for(size_t l=0;l<graph[j].size();l++){
  if(graph[i][k]==graph[j][l]){out.ii_list.push_back(i);out.jj_list.push_back(j);out.idx.push_back(index[i][k]);out.idx.push_back(index[j][l]);out.idx.push_back(graph[i][k]);}
 }}}}
 return out;
}
inline bool topology_bytes(const Key& key,const TopologyCPU& cpu,uint64_t& bytes){bytes=key.bytes();return bytes_add(bytes,cpu.idx.size(),16)&&bytes_add(bytes,cpu.ii_list.size()+cpu.jj_list.size(),16)&&bytes_add(bytes,key.arrays[2].size(),8);}
}
