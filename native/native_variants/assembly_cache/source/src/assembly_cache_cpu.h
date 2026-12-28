#pragma once
#include "native_cost_profile.h"
#include "exact_cache_common.h"
#include "triplet_reserve.h"
#include <Eigen/SparseCore>
#include <cstring>
namespace exact_cache {
using Triplet=Eigen::Triplet<double>;
struct AssemblyEntry {Key key;uint64_t lookup_hash=0,logical_bytes=0;Eigen::SparseMatrix<double> pattern;std::vector<int32_t> slots;};
class AssemblyCache {
 LRU<AssemblyEntry> store;
public:
 Counters stats;std::vector<Record> records;
 void reset(){store.clear(stats);records.clear();}
 template<class Value>Eigen::SparseMatrix<double> run(const Key& key,int64_t N,int64_t M,Value value,bool enabled,const Limits& limits){
  const int dim=dimension(N,M);const auto& ii=key.arrays[0];const auto& jj=key.arrays[1];
  if(ii.size()!=jj.size())throw std::invalid_argument("assembly index lengths differ");
  for(size_t n=0;n<ii.size();n++){const int i=ii[n],j=jj[n];if(i>=0&&j>=0&&(i>=N||j>=N))throw std::invalid_argument("unsupported out-of-range assembly coordinate");}
  ++stats.calls;const uint64_t actual=key.hash(),lookup=limits.collision?0:actual;
  Record record={"assembly","control",digest(actual),digest(lookup),category(),role(),dim,M,native.iteration};
  std::shared_ptr<const AssemblyEntry> entry;
  if(enabled){++stats.lookups;entry=store.find(key,lookup);if(entry){++stats.hits;record.path="hit";}else{++stats.misses;record.path="miss";}}
  if(entry){
   Eigen::SparseMatrix<double> A(entry->pattern);std::vector<unsigned char> seen(A.nonZeros(),0);int64_t visited_count=0;
   for(size_t n=0;n<ii.size();n++){const int i=ii[n],j=jj[n];if(i>=0&&j>=0){for(int k=0;k<M;k++){for(int l=0;l<M;l++){
    int row=int(M*i+k),col=int(M*j+l);int slot=entry->slots[uint64_t(row)*dim+col];
    if(slot<0||slot>=A.nonZeros())throw std::runtime_error("assembly cache stored-slot invariant failed");
    double val=value(n,k,l);
    if(!seen[slot]){A.valuePtr()[slot]=val;seen[slot]=1;++visited_count;}else A.valuePtr()[slot]=A.valuePtr()[slot]+val;
   }}}}
   if(visited_count!=A.nonZeros())throw std::runtime_error("assembly cache unvisited stored slot");
   records.push_back(record);return A;
  }
  ++stats.reference_calls;
  Eigen::SparseMatrix<double> A(dim,dim);
  std::vector<Triplet> tripletList;
  std::size_t reserve_valid_blocks=0;
  for(size_t n=0;n<ii.size();n++){const int i=ii[n],j=jj[n];if(i>=0&&j>=0)++reserve_valid_blocks;}
  tripletList.reserve(triplet_reserve::checked_capacity(reserve_valid_blocks,static_cast<std::size_t>(M),tripletList.max_size()));
  for(size_t n=0;n<ii.size();n++){const int i=ii[n],j=jj[n];if(i>=0&&j>=0){for(int k=0;k<M;k++){for(int l=0;l<M;l++){
   double val=value(n,k,l);tripletList.push_back(Triplet(M*i+k,M*j+l,val));
  }}}}
  A.setFromTriplets(tripletList.begin(),tripletList.end());
  if(enabled){
   uint64_t bytes=key.bytes();bool safe=bytes_add(bytes,uint64_t(dim)+1,4)&&bytes_add(bytes,A.nonZeros(),12)&&bytes_add(bytes,uint64_t(dim)*dim,4);
   if(!safe||limits.entries==0||bytes>limits.bytes){++stats.bypasses;record.path="bypass";}
   else{
    auto built=std::make_shared<AssemblyEntry>();built->key=key;built->lookup_hash=lookup;built->logical_bytes=bytes;built->pattern=A;
    for(int64_t i=0;i<built->pattern.nonZeros();i++)built->pattern.valuePtr()[i]=0.0; // immutable structural template only
    built->slots.assign(uint64_t(dim)*dim,-1);
    for(int col=0;col<dim;col++)for(int slot=A.outerIndexPtr()[col];slot<A.outerIndexPtr()[col+1];slot++)built->slots[uint64_t(A.innerIndexPtr()[slot])*dim+col]=slot;
    ++stats.builds;store.insert(built,limits,stats);
   }
  }
  records.push_back(record);return A;
 }
};
}
