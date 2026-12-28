#pragma once
#include <chrono>
#include <vector>
#include <memory>
#include <sstream>
#include <iomanip>
#include <stdexcept>
#include <cuda_runtime_api.h>
namespace native_cost {
inline double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Event {
 long id, parent; int iteration=-1; std::string stage, category;
 double begin=0,end=0,work_begin=0,work_end=0,pre=0,post=0,children=0;
 bool gpu=false; int sync_count=0,sync_status=0,eigen_info=-1,solve_info=-1;
 long dim=-1,nnz=-1,bytes=-1;
};
inline thread_local bool enabled=false, solve_active=false;
inline thread_local int current_iteration=-1;
inline thread_local std::vector<Event> events;
inline thread_local std::vector<long> stack;
struct Scope {
 long id=-1; bool finished=false;
 Scope(const char* stage,const char* category,bool gpu=false,bool condition=true) {
  if(!enabled || !condition) return;
  Event e; e.id=events.size(); e.parent=stack.empty()?-1:stack.back();
  e.stage=stage; e.category=category; e.gpu=gpu; e.iteration=current_iteration;
  e.begin=now(); id=e.id; events.push_back(e); stack.push_back(id);
  if(gpu) { auto t=now(); int status=(int)cudaDeviceSynchronize(); events[id].pre=now()-t; events[id].sync_count++; events[id].sync_status=status; }
  events[id].work_begin=now();
 }
 void finish() {
  if(id<0 || finished) return;
  events[id].work_end=now();
  if(events[id].gpu) { auto t=now(); int status=(int)cudaDeviceSynchronize(); events[id].post=now()-t; events[id].sync_count++; if(status) events[id].sync_status=status; }
  events[id].end=now();
  if(stack.empty() || stack.back()!=id) throw std::runtime_error("unbalanced native cost scopes");
  stack.pop_back(); if(events[id].parent>=0) events[events[id].parent].children+=events[id].end-events[id].begin;
  finished=true;
 }
 void dimensions(long dim,long nnz) {if(id>=0) {events[id].dim=dim;events[id].nnz=nnz;}}
 void transfer(long bytes) {if(id>=0) events[id].bytes=bytes;}
 void status(int compute,int solve=-1) {if(id>=0) {events[id].eigen_info=compute;events[id].solve_info=solve;}}
 ~Scope() noexcept {try {finish();} catch(...) { if(id>=0) events[id].sync_status=-100; }}
};
struct SolveGuard {bool previous; SolveGuard():previous(solve_active) {solve_active=true;} ~SolveGuard(){solve_active=previous;}};
inline thread_local std::unique_ptr<Scope> root;
inline void begin() {
 if(enabled) throw std::runtime_error("nested profile_begin");
 events.clear();stack.clear();current_iteration=-1;enabled=true;
 root=std::make_unique<Scope>("native_call","native",true);
}
inline void nullable(std::ostringstream& s,long value) {if(value<0)s<<"null";else s<<value;}
inline std::string end() {
 if(!root) throw std::runtime_error("profile_end without begin");
 root->finish(); root.reset(); enabled=false;
 if(!stack.empty()) throw std::runtime_error("unbalanced native cost tree");
 std::ostringstream s;s<<std::setprecision(17)<<"[";
 for(size_t i=0;i<events.size();i++) { auto&e=events[i];if(i)s<<",";
 s<<"{\"event_id\":"<<e.id<<",\"parent_id\":";nullable(s,e.parent);
 s<<",\"stage\":\""<<e.stage<<"\",\"category\":\""<<e.category<<"\",\"iteration\":";nullable(s,e.iteration);
 s<<",\"begin_s\":"<<e.begin<<",\"end_s\":"<<e.end<<",\"work_begin_s\":"<<e.work_begin<<",\"work_end_s\":"<<e.work_end
 <<",\"inclusive_wall_s\":"<<e.end-e.begin<<",\"exclusive_wall_s\":"<<e.end-e.begin-e.children
 <<",\"pre_sync_wall_s\":"<<e.pre<<",\"post_sync_wall_s\":"<<e.post<<",\"sync_count\":"<<e.sync_count
 <<",\"sync_status\":"<<e.sync_status<<",\"completed_cuda_boundary\":"<<(e.gpu?"true":"false")<<",\"eigen_info\":";nullable(s,e.eigen_info);
 s<<",\"solve_info\":";nullable(s,e.solve_info);s<<",\"matrix_dim\":";nullable(s,e.dim);s<<",\"matrix_nonzeros\":";nullable(s,e.nnz);s<<",\"transfer_bytes\":";nullable(s,e.bytes);s<<"}";
 } s<<"]";return s.str();
}
}
