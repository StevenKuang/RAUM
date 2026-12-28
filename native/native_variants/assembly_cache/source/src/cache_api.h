#pragma once
#include "torch_kernels.h"
#include "exact_cache_common.h"
#include "topology_cache_cpu.h"
#include <string>
namespace native_cache {
struct CaptureContext {bool active=false;int64_t request=-1,source=-1,call=-1,t0=-1,t1=-1;};
struct AssemblyCapture {torch::Tensor As,ii,jj,outer,inner,values;CaptureContext context;int64_t N=0,M=0,iteration=-1;std::string role;};
struct TopologyPayload {exact_cache::Key key;exact_cache::TopologyCPU cpu;torch::Tensor ix_cuda,jx_cuda,ii_cpu,jj_cpu;uint64_t lookup_hash=0,logical_bytes=0;};
struct SolverStatus {int64_t dimension,M,iteration;int info;std::string category;};
struct ShadowCheck {CaptureContext context;int64_t dimension=0,M=0,iteration=-1,pair_count=0;bool cpu_indices=false,gpu_indices=false,S_equal=false,v_equal=false,csc_equal=false;std::string cold_path,warm_path,key_digest,S_digest,v_digest;double cold_wall_s=0,warm_wall_s=0;};
extern thread_local exact_cache::Limits limits;
extern thread_local std::string variant;
extern thread_local uint64_t generation;
void set_variant(const std::string& value);void reset_caches();void configure_debug(int64_t entries,int64_t bytes,bool collision);
exact_cache::Counters assembly_stats();std::vector<exact_cache::Record> assembly_records();
exact_cache::Counters topology_stats();std::vector<exact_cache::Record> topology_records();void reset_topology();
std::vector<int64_t> diagnostic_counts();std::vector<torch::Tensor> captured_schur_csc(int64_t dim);
std::vector<SolverStatus> solver_stats();void record_solver(int info,int64_t N,int64_t M);
std::vector<torch::Tensor> replay_assembly(torch::Tensor As,torch::Tensor ii,torch::Tensor jj,int64_t N,int64_t M);
void set_capture_dimensions(const std::vector<int64_t>& dimensions);void set_capture_context(int64_t request,int64_t source,int64_t call,int64_t t0,int64_t t1);void clear_capture_context();
bool wants_schur_check(int64_t dimension);CaptureContext capture_context();
std::vector<AssemblyCapture> take_captures();std::vector<ShadowCheck> take_checks();void add_check(ShadowCheck check);
std::shared_ptr<const TopologyPayload> topology(const exact_cache::Key& key,bool shadow,std::string& path);
void reset_shadow_topology();
void schur_shadow(torch::Tensor E,torch::Tensor Q,torch::Tensor w,const std::shared_ptr<const TopologyPayload>& baseline,torch::Tensor S,torch::Tensor v,int P,int D);
}
