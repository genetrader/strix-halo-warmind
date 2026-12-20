// Warmind 1214 DSpark helper. Modified for the three-node Strix Halo runtime.
#include <hip/hip_runtime.h>
#include "strix/hip_ds41_formats.hpp"
#include "strix/hip_ds41_prefill.hpp"
#include "strix/ds41_prefill.hpp"
#include <vector>
#include <fstream>
#include <stdexcept>
#include <string>
#include <cstdio>
#include <cmath>
namespace {
using namespace strix::ds41;
using U=unsigned;
constexpr U H=5120,I=2304,K=6,E=384,W=512;
constexpr size_t B=size_t(H)*I/32*17;
void ck(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
template<class T>T* alloc203(size_t n){
 T* p;ck(hipMalloc(&p,n*sizeof(T)));return p;
}
unsigned char* bank(const std::string& kind){
 auto p=alloc203<unsigned char>(E*B);
 std::vector<unsigned char> tmp(4*B);
 for(int part=0;part<2;part++){
  std::ifstream f("part"+std::to_string(part)+"/blk.39.ffn_"+kind+"_exps.weight",std::ios::binary);
  for(size_t j=0;j<192;j+=4){
   if(!f.read((char*)tmp.data(),tmp.size()))throw std::runtime_error("missing expert bank");
   ck(hipMemcpy(p+(part*192+j)*B,tmp.data(),tmp.size(),hipMemcpyHostToDevice));
  }
  if(f.peek()!=EOF)throw std::runtime_error("bank size");
 }
 return p;
}
struct Expert203{
 unsigned char *gate=bank("gate"),*up=bank("up"),*down=bank("down");
 U *pool=alloc203<U>(12*8192);
 signed char *act=alloc203<signed char>(W*K*I);
 float *sc=alloc203<float>(W*K*I/32);
 int *sums=alloc203<int>(W*K*I/32);
 float *raw=alloc203<float>(W*K*H),*out=alloc203<float>(2*W*H);
 unsigned char *in=alloc203<unsigned char>(W*(H+H/8+8*K));
 void run(U R,const void* data,float* reply,float limit){
  if(R<1||R>W||!std::isfinite(limit))throw std::runtime_error("expert dimensions");
  ck(hipMemcpy(in,data,R*(H+H/8+8*K),hipMemcpyHostToDevice));
  auto ids=(U*)in;auto wt=(float*)(ids+R*K);auto dl=wt+R*K;auto x=(signed char*)(dl+R*H/32);
  auto setup=[&](auto& a,auto& v){
   a.gate=gate;a.up=up;a.row_bytes=B/I;a.expert_stride_bytes=B;a.hidden=H;a.inter=I;
   a.codes=x;a.deltas=dl;a.limit=limit;a.act_codes=act;a.act_deltas=sc;a.act_sums=sums;
   v.weights=down;v.expert_stride_bytes=B;v.row_bytes=B/H;v.width=I;v.outputs=H;v.codes=act;v.deltas=sc;v.out=raw;
  };
  auto fmt=WeightFormat::mxfp4;
  auto order=pool+90112,counts=pool+86016;
  GateUpView a{};RoutesProductView v{};setup(a,v);
  if(R<=8){
   BuildRoutesView b{};b.ids=ids;b.rows=R;b.top_k=K;b.split=160;b.first=0;b.end=384;
   b.experts=pool;b.begins=pool+8192;b.rows_out=pool+16384;b.slots=pool+24576;b.order=order;b.low_counts=counts;b.counts=pool+32768;
   enqueue_build_routes(b,nullptr);
   a.routes={b.experts,b.begins,b.rows_out,b.slots,R*K,R,b.counts};
   v.routes=a.routes;v.routes.inputs=b.slots;
   enqueue_gate_up(fmt,a,nullptr);enqueue_routes_product(fmt,v,nullptr);
  }else{
   PrefillExpertAssignmentsBuffers b{};
   b.counts=pool;b.begins=pool+8192;b.entry_rows=pool+16384;b.entry_slots=pool+24576;
   b.batch_expert=pool+32768;b.batch_begin=pool+40960;b.batch_count=pool+49152;b.batch_total=pool+57344;
   b.sparse_expert=pool+65536;b.sparse_begin=pool+73728;b.sparse_total=pool+81920;b.sparse_max=4;
   b.order=order;b.low_counts=counts;
   enqueue_build_prefill_expert_assignments(ids,R,K,E,160,16,b,nullptr,0,E);
   a.routes={b.sparse_expert,b.sparse_begin,b.entry_rows,b.entry_slots,prefill_max_batches(R,K,E,8U),8U,b.sparse_total};
   v.routes=a.routes;v.routes.inputs=b.entry_slots;
   enqueue_gate_up(fmt,a,nullptr);enqueue_routes_product(fmt,v,nullptr);
   PrefillGateUpView u{};PrefillDownView d{};setup(u,d);
   u.routes=d.routes=prefill_expert_assignments_view(b,R,K,E,16);
   enqueue_prefill_gate_up(fmt,u,nullptr);enqueue_prefill_down(fmt,d,nullptr);
  }
  for(U h=0;h<2;h++){
   HalfSumView s{};s.raw=raw;s.weights=wt;s.order=order;s.low_counts=counts;
   s.rows=R;s.top_k=K;s.hidden=H;s.half=h;s.out=out+h*R*H;
   enqueue_half_sum(s,nullptr);
  }
  ck(hipMemcpy(reply,out,2*R*H*4,hipMemcpyDeviceToHost));
 }
};
Expert203* instance=nullptr;
}
void init203(){instance=new Expert203();}
void expert203(unsigned r,const void* in,float* out,float limit){instance->run(r,in,out,limit);}
