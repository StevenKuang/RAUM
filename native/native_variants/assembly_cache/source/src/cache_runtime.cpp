#include "native_cost_profile.h"
#include "cache_assembly_api.h"
#include "assembly_cache_cpu.h"
#include <ATen/ops/empty.h>
#include <ATen/ops/from_blob.h>
#include <set>
#include <cstring>
namespace native_cache {
thread_local exact_cache::Limits limits;
thread_local std::string variant="control";
thread_local uint64_t generation=0;
namespace {
thread_local exact_cache::AssemblyCache assembly;
thread_local CaptureContext context;
thread_local std::set<int64_t> wanted;
thread_local std::set<std::pair<int64_t,int>> seen;
thread_local std::set<int64_t> checked;
thread_local std::vector<AssemblyCapture> captures;
thread_local std::vector<ShadowCheck> checks;
thread_local std::vector<SolverStatus> solvers;
thread_local int64_t shadow_cases=0,extra_launches=0,shadow_assemblies=0;
template<class T>torch::Tensor owned(const T* data,int64_t count,at::ScalarType dtype){auto out=torch::empty({count},torch::TensorOptions().dtype(dtype));if(count)std::memcpy(out.data_ptr<T>(),data,count*sizeof(T));return out;}
std::vector<torch::Tensor> csc(const Eigen::SparseMatrix<double>& A){return {owned(A.outerIndexPtr(),A.rows()+1,torch::kInt32),owned(A.innerIndexPtr(),A.nonZeros(),torch::kInt32),owned(A.valuePtr(),A.nonZeros(),torch::kFloat64)};}
}
void reset_caches(){assembly.reset();reset_topology();solvers.clear();shadow_cases=extra_launches=shadow_assemblies=0;++generation;}
void set_variant(const std::string& value){TORCH_CHECK(value=="control"||value=="assembly"||value=="schur","unsupported cache variant");variant=value;limits=exact_cache::Limits();reset_caches();}
void configure_debug(int64_t entries,int64_t bytes,bool collision){TORCH_CHECK(entries>=0&&entries<=8&&bytes>=0&&bytes<=exact_cache::DEFAULT_BYTES,"debug limits exceed frozen bounds");limits={uint64_t(entries),uint64_t(bytes),collision};reset_caches();}
exact_cache::Counters assembly_stats(){return assembly.stats;}
std::vector<exact_cache::Record> assembly_records(){return assembly.records;}
std::vector<int64_t> diagnostic_counts(){return {shadow_cases,extra_launches,shadow_assemblies};}
std::vector<SolverStatus> solver_stats(){return solvers;}
void record_solver(int info,int64_t N,int64_t M){solvers.push_back({N*M,M,exact_cache::native.iteration,info,exact_cache::category()});}
Eigen::SparseMatrix<double> assemble(torch::Tensor As,torch::Tensor ii,torch::Tensor jj,int64_t N,int64_t M,bool shadow){
 exact_cache::dimension(N,M); // checked before Eigen allocation, including public CPU overflow fixture
 TORCH_CHECK(As.device().is_cpu()&&As.scalar_type()==torch::kFloat64&&As.dim()==3&&As.size(1)==M&&As.size(2)==M,"As must be CPU FP64 blocks n,M,M");
 TORCH_CHECK(ii.device().is_cpu()&&jj.device().is_cpu()&&ii.scalar_type()==torch::kInt64&&jj.scalar_type()==torch::kInt64&&ii.dim()==1&&jj.dim()==1&&ii.numel()==jj.numel()&&ii.numel()<=INT32_MAX&&As.size(0)==ii.numel(),"assembly indices must be CPU int64 matching block count");
 ii=ii.contiguous();jj=jj.contiguous();auto access=As.accessor<double,3>();
 exact_cache::Key key;key.scalars={N,M,As.size(0),As.size(1),As.size(2)};
 key.arrays.emplace_back(ii.data_ptr<int64_t>(),ii.data_ptr<int64_t>()+ii.numel());key.arrays.emplace_back(jj.data_ptr<int64_t>(),jj.data_ptr<int64_t>()+jj.numel());
 Eigen::SparseMatrix<double> A;
 if(shadow){exact_cache::AssemblyCache temporary;A=temporary.run(key,N,M,[&](int64_t n,int k,int l){return access[n][k][l];},false,limits);}
 else A=assembly.run(key,N,M,[&](int64_t n,int k,int l){return access[n][k][l];},variant=="assembly",limits);
 const int64_t dim=N*M;const int role=exact_cache::native.role;
 if(!shadow&&context.active&&exact_cache::native.category==2&&M==15&&wanted.count(dim)&&!seen.count({dim,role})){
  auto out=csc(A);captures.push_back({As.clone(),ii.clone(),jj.clone(),out[0],out[1],out[2],context,N,M,exact_cache::native.iteration,exact_cache::role()});seen.insert({dim,role});
 }
 return A;
}
std::vector<torch::Tensor> replay_assembly(torch::Tensor As,torch::Tensor ii,torch::Tensor jj,int64_t N,int64_t M){return csc(assemble(As,ii,jj,N,M));}
void set_capture_dimensions(const std::vector<int64_t>& dims){TORCH_CHECK(dims.size()==3,"exactly three declared dimensions required");wanted.clear();seen.clear();checked.clear();captures.clear();checks.clear();for(auto d:dims){TORCH_CHECK(d>0,"capture dimension must be positive");wanted.insert(d);}TORCH_CHECK(wanted.size()==3,"duplicate capture dimension");context=CaptureContext();}
void set_capture_context(int64_t request,int64_t source,int64_t call,int64_t t0,int64_t t1){context={true,request,source,call,t0,t1};}
void clear_capture_context(){context=CaptureContext();}
CaptureContext capture_context(){return context;}
bool wants_schur_check(int64_t dimension){return context.active&&exact_cache::native.category==2&&wanted.count(dimension)&&!checked.count(dimension);}
void add_check(ShadowCheck check){++shadow_cases;extra_launches+=4;shadow_assemblies+=2;checked.insert(check.dimension);checks.push_back(std::move(check));}
std::vector<torch::Tensor> captured_schur_csc(int64_t dim){for(auto&c:captures)if(c.N*c.M==dim&&c.role=="schur")return {c.outer,c.inner,c.values};throw std::runtime_error("missing actual baseline Schur assembly capture");}
std::vector<torch::Tensor> assembly_shadow_csc(torch::Tensor As,torch::Tensor ii,torch::Tensor jj,int64_t N,int64_t M){return csc(assemble(As,ii,jj,N,M,true));}
std::vector<AssemblyCapture> take_captures(){auto out=std::move(captures);captures.clear();return out;}
std::vector<ShadowCheck> take_checks(){auto out=std::move(checks);checks.clear();return out;}
}
