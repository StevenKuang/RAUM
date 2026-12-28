#include "cache_api.h"
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
namespace py=pybind11;
namespace {
py::dict counters(exact_cache::Counters s){py::dict d;d["calls"]=s.calls;d["lookups"]=s.lookups;d["hits"]=s.hits;d["misses"]=s.misses;d["builds"]=s.builds;d["evictions"]=s.evictions;d["bypasses"]=s.bypasses;d["reference_calls"]=s.reference_calls;d["retained_bytes"]=s.retained_bytes;d["peak_bytes"]=s.peak_bytes;d["entries"]=s.entries;return d;}
py::dict context(native_cache::CaptureContext c){py::dict d;d["request_index"]=c.request;d["source_index"]=c.source;d["native_call_index"]=c.call;d["t0"]=c.t0;d["t1"]=c.t1;return d;}
}
void bind_exact_cache(py::module_& m){
 m.def("set_cache_variant",&native_cache::set_variant);m.def("get_cache_variant",[]{return native_cache::variant;});m.def("reset_caches",&native_cache::reset_caches);
 m.def("configure_cache_debug",&native_cache::configure_debug);
 m.def("replay_assembly_cpu",[](torch::Tensor As,torch::Tensor ii,torch::Tensor jj,int64_t N,int64_t M){auto result=native_cache::replay_assembly(As,ii,jj,N,M);py::dict d;d["outer_cpu_i32"]=result[0];d["inner_cpu_i32"]=result[1];d["values_cpu_fp64"]=result[2];return d;});
 m.def("get_cache_stats",[]{py::dict d;d["schema"]="raum_cache_stats_v1";d["variant"]=native_cache::variant;d["generation"]=native_cache::generation;
  py::dict limits;limits["max_entries"]=native_cache::limits.entries;limits["max_bytes"]=native_cache::limits.bytes;limits["force_hash_collision"]=native_cache::limits.collision;d["limits"]=limits;
  d["assembly"]=counters(native_cache::assembly_stats());d["schur"]=counters(native_cache::topology_stats());
  py::list records;for(auto& list: {native_cache::assembly_records(),native_cache::topology_records()})for(auto&r:list){py::dict x;x["stage"]=r.stage;x["path"]=r.path;x["key_digest"]=r.key_digest;x["lookup_hash"]=r.lookup_hash;x["category"]=r.category;x["role"]=r.role;x["dimension"]=r.dimension;x["M"]=r.M;if(r.iteration<0)x["iteration"]=py::none();else x["iteration"]=r.iteration;records.append(x);}d["records"]=records;
  auto statuses=native_cache::solver_stats();int success=0;py::list info;for(auto&s:statuses){py::dict q;q["dimension"]=s.dimension;q["M"]=s.M;q["compute_info_raw"]=s.info;q["category"]=s.category;q["iteration"]=s.iteration;info.append(q);if(s.info==0)++success;}py::dict solver;solver["calls"]=statuses.size();solver["successes"]=success;solver["fallbacks"]=statuses.size()-success;solver["statuses"]=info;d["solver"]=solver;auto diag=native_cache::diagnostic_counts();py::dict diagnostic;diagnostic["shadow_cases"]=diag[0];diagnostic["extra_kernel_launches"]=diag[1];diagnostic["shadow_assembly_calls"]=diag[2];d["diagnostic"]=diagnostic;return d;});
 m.def("set_capture_dimensions",&native_cache::set_capture_dimensions);m.def("set_capture_context",&native_cache::set_capture_context);m.def("clear_capture_context",&native_cache::clear_capture_context);
 m.def("take_cache_captures",[]{py::list out;for(auto& c:native_cache::take_captures()){py::dict d=context(c.context);d["N"]=c.N;d["M"]=c.M;d["dimension"]=c.N*c.M;d["iteration"]=c.iteration;d["role"]=c.role;d["category"]="regular_inertial";d["capture_rule"]="first_regular_occurrence_per_dimension_and_role";
 d["As_cpu_fp64"]=c.As;d["ii_cpu_i64"]=c.ii;d["jj_cpu_i64"]=c.jj;d["outer_cpu_i32"]=c.outer;d["inner_cpu_i32"]=c.inner;d["values_cpu_fp64"]=c.values;out.append(d);}return out;});
 m.def("take_schur_checks",[]{py::list out;for(auto&c:native_cache::take_checks()){py::dict d=context(c.context);d["schema"]="raum_schur_shadow_check_v1";d["dimension"]=c.dimension;d["M"]=c.M;d["iteration"]=c.iteration;d["pair_count"]=c.pair_count;d["key_digest"]=c.key_digest;d["cpu_indices_equal"]=c.cpu_indices;d["gpu_indices_equal"]=c.gpu_indices;d["S_bitwise_equal"]=c.S_equal;d["v_bitwise_equal"]=c.v_equal;d["CSC_bitwise_equal"]=c.csc_equal;d["cold_path"]=c.cold_path;d["warm_path"]=c.warm_path;d["cold_wall_s"]=c.cold_wall_s;d["warm_wall_s"]=c.warm_wall_s;d["baseline_device_wall_s"]=py::none();d["extra_kernel_launches"]=4;d["shadow_assembly_calls"]=2;d["S_digest"]=c.S_digest;d["v_digest"]=c.v_digest;d["baseline_output_retained"]=true;d["E_Q_w_archived"]=false;out.append(d);}return out;});
}
