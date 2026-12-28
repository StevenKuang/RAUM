#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <list>
#include <memory>
#include <sstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>
namespace exact_cache {
constexpr uint64_t DEFAULT_BYTES=64ULL*1024*1024;
struct Limits {uint64_t entries=8,bytes=DEFAULT_BYTES;bool collision=false;};
struct Key {std::vector<int64_t> scalars;std::vector<std::vector<int64_t>> arrays;
 bool operator==(const Key& other)const{return scalars==other.scalars&&arrays==other.arrays;}
 uint64_t hash()const{uint64_t h=1469598103934665603ULL;auto add=[&](uint64_t x){for(int i=0;i<8;i++){h^=(x>>(8*i))&255;h*=1099511628211ULL;}};add(scalars.size());for(auto x:scalars)add(x);add(arrays.size());for(auto&a:arrays){add(a.size());for(auto x:a)add(x);}return h;}
 uint64_t bytes()const{uint64_t total=scalars.size();for(auto&a:arrays){if(a.size()>UINT64_MAX-total)throw std::overflow_error("cache key size overflow");total+=a.size();}if(total>(UINT64_MAX-8)/8)throw std::overflow_error("cache key byte overflow");return total*8+8;}
};
inline std::string digest(uint64_t hash){std::ostringstream s;s<<std::hex<<std::setw(16)<<std::setfill('0')<<hash;return s.str();}
inline bool bytes_add(uint64_t& total,uint64_t count,uint64_t width){if(count>UINT64_MAX/width||count*width>UINT64_MAX-total)return false;total+=count*width;return true;}
struct Counters {uint64_t calls=0,lookups=0,hits=0,misses=0,builds=0,evictions=0,bypasses=0,reference_calls=0,retained_bytes=0,peak_bytes=0,entries=0;};
struct Record {std::string stage,path,key_digest,lookup_hash,category,role;int64_t dimension=0,M=0,iteration=-1;};
template<class Entry>class LRU {
 std::list<std::shared_ptr<const Entry>> entries;
public:
 void clear(Counters& stats){entries.clear();stats=Counters();}
 std::shared_ptr<const Entry> find(const Key& key,uint64_t hash){for(auto it=entries.begin();it!=entries.end();++it)if((*it)->lookup_hash==hash&&(*it)->key==key){auto value=*it;entries.splice(entries.begin(),entries,it);return value;}return {};}
 void insert(std::shared_ptr<const Entry> entry,const Limits& limits,Counters& stats){while(!entries.empty()&&(entries.size()>=limits.entries||stats.retained_bytes>limits.bytes-entry->logical_bytes)){stats.retained_bytes-=entries.back()->logical_bytes;entries.pop_back();++stats.evictions;}entries.push_front(std::move(entry));stats.retained_bytes+=entries.front()->logical_bytes;stats.peak_bytes=std::max(stats.peak_bytes,stats.retained_bytes);stats.entries=entries.size();}
};
struct NativeContext {int category=0,role=0,iteration=-1;};
inline thread_local NativeContext native;
inline const char* category(){return native.category==1?"visual":native.category==2?"regular_inertial":native.category==3?"pgba":"cpu_replay_or_unknown";}
inline const char* role(){return native.role==1?"schur":"normal";}
struct NativeGuard {NativeContext previous;NativeGuard(int category):previous(native){native={category,0,-1};}~NativeGuard(){native=previous;}};
struct RoleGuard {int previous;RoleGuard(int role):previous(native.role){native.role=role;}~RoleGuard(){native.role=previous;}};
inline int dimension(int64_t N,int64_t M){if(N<0||M<=0||M>INT32_MAX)throw std::invalid_argument("unsupported assembly dimensions");if(N>INT32_MAX/M)throw std::overflow_error("matrix dimension overflow: N*M exceeds int32 capacity");return int(N*M);}
}
