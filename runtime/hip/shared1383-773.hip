// Warmind trial 1454 source. Modified to read link configuration from the environment. See README.md.
#include "link_config.hpp"
#include <fcntl.h>
#include <sys/mman.h>
#include <condition_variable>
#include <mutex>
#include <malloc.h>

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
namespace share1183 {
constexpr unsigned N=114;
struct Record {
 uint64_t bytes;
 hipIpcMemHandle_t handle;
};
struct Manifest {
 uint64_t magic=0x574d313231345450ULL;
 unsigned rank=99;
 unsigned version=1;
 Record rec[N]{};
};
inline unsigned index(unsigned layer,unsigned projection){
 return (layer-2)*3+projection;
}
inline uint64_t expected(unsigned rank,unsigned projection){
 return projection==2?(rank==1?601620480ULL:902430720ULL):802160640ULL;
}
inline bool publish(Manifest& m,unsigned layer,unsigned k,unsigned char* p,uint64_t bytes){
 if(m.rank>2||layer<2||layer>=40||k>=3||!p||!bytes)return false;
 auto& r=m.rec[index(layer,k)];
 if(r.bytes||hipIpcGetMemHandle(&r.handle,p)!=hipSuccess)return false;
 r.bytes=bytes;
 return true;
}
struct Imports {
 Manifest m{};
 unsigned char* ptr[N]{};
 bool valid=false;
 bool read(FILE* f,unsigned rank,unsigned fullLayers=38){
  if(valid||!f||rank>2||fullLayers>38||fread(&m,sizeof(m),1,f)!=1||
    m.magic!=Manifest{}.magic||m.version!=1||m.rank!=rank)return false;
  for(unsigned i=0;i<N;i++)
   if(m.rec[i].bytes!=(i<fullLayers*3?expected(rank,i%3):262144ULL))return false;
  return valid=true;
 }
 unsigned char* get(unsigned layer,unsigned k,uint64_t bytes){
  if(!valid||layer<2||layer>=40||k>=3)return nullptr;
  auto i=index(layer,k);
  auto& r=m.rec[i];
  if(bytes!=r.bytes)return nullptr;
  if(!ptr[i]&&hipIpcOpenMemHandle(reinterpret_cast<void**>(&ptr[i]),r.handle,hipIpcMemLazyEnablePeerAccess)!=hipSuccess)return nullptr;
  return ptr[i];
 }
 bool close(){
  bool ok=true;
  for(auto& p:ptr)if(p){
   if(hipIpcCloseMemHandle(p)!=hipSuccess)ok=false;
   p=nullptr;
  }
  valid=false;
  return ok;
 }
};
}

#include <bit>
#include <memory>
#include "strix/ds41_prefill.hpp"
#include <hip/hip_runtime.h>
#include "strix/hip_ds41_prefill.hpp"
#include "strix/hip_ds41_formats.hpp"
#include <vector>
#include <cstring>
#include <cstdio>
#include <random>
using namespace strix::ds41;
#define OK(x) do{auto err=(x);if(err!=hipSuccess){fprintf(stderr,"%s: %s\n",#x,hipGetErrorString(err));exit(1);}}while(0)

#include <unordered_set>
static std::unordered_set<void*> live773;
#include <unordered_map>
#include <vector>
static std::unordered_map<void*,size_t> sizes773;
static std::unordered_map<size_t,std::vector<void*>> pool773;
static size_t spare773=0, hitsPool773=0, saved773=0, fresh773=0;
template<class T>static void obtain773(T*&p,size_t n){
 auto it=pool773.find(n);
 if(it!=pool773.end()&&!it->second.empty()){
  p=static_cast<T*>(it->second.back());it->second.pop_back();
  spare773-=n;hitsPool773++;saved773+=n;
 }else{OK(hipMalloc(&p,n));fresh773++;}
 if(!p||!sizes773.emplace(p,n).second)exit(243);
}
static hipError_t drop773(void *p){
 if(p && (live773.erase(p)!=1||sizes773.erase(p)!=1))exit(243);
 return hipFree(p);
}
static void recycle773(void* p){
 size_t n=sizes773.at(p);
 if(!n||n+spare773>(size_t(4)<<30)){OK(drop773(p));return;}
 if(!live773.erase(p)||!sizes773.erase(p))exit(243);
 pool773[n].push_back(p);spare773+=n;
}
static void drain773(){
 for(auto& bin:pool773)for(void* p:bin.second){OK(hipFree(p));spare773-=bin.first;}
 pool773.clear();
 if(spare773||!sizes773.empty())exit(243);
}
#define hipFree drop773
template<class T>T* alloc(size_t n){T*p;obtain773(p,n*sizeof(T));live773.insert(p);OK(hipMemset(p,0,n*sizeof(T)));return p;}
template<class T>T* gpu(const std::vector<T>& v){auto p=alloc<T>(v.size());OK(hipMemcpy(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));return p;}

#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <sys/resource.h>
#include <unistd.h>
#include <thread>
#include <chrono>
#include <algorithm>
#include <string>
using namespace std;
struct Pick446 {float score; unsigned id;};
static_assert(sizeof(Pick446)==8);
__device__ __host__ inline Pick446 better446(Pick446 a,Pick446 b){
 return (b.score>a.score||(b.score==a.score&&b.id<a.id))?b:a;
}
template<bool final>
__global__ void greedy446(const float* scores,const Pick446* parts,Pick446* out,unsigned cols,unsigned base){
 __shared__ Pick446 best[256];
 unsigned t=threadIdx.x;
 Pick446 v={-__builtin_inff(),~0u};
 for(unsigned i=256*blockIdx.x+t;i<cols;i+=256*gridDim.x){
  Pick446 q;
  if constexpr(final)q=parts[blockIdx.y*cols+i];
  else q={scores[blockIdx.y*cols+i],base+i};
  v=better446(v,q);
 }
 best[t]=v;__syncthreads();
 for(unsigned delta=128;delta;delta>>=1){
  if(t<delta)best[t]=better446(best[t],best[t+delta]);
  __syncthreads();
 }
 if(!t)out[blockIdx.y*gridDim.x+blockIdx.x]=best[0];
}
template<int N,int U>
__global__ void wm_opt(const unsigned short* weights, const float* x, float* out,
                        unsigned, unsigned, unsigned count, unsigned stride) {
    const unsigned word=blockIdx.x*4U+threadIdx.x/32U;
    if(word>=count) return;
    const unsigned lane=threadIdx.x%32U;
    constexpr unsigned width=5120,rows=N; float acc[N]={};
    #pragma unroll U
    for(unsigned k=lane;k<width;k+=32U){
        const float val=__uint_as_float(static_cast<unsigned>(weights[word*width+k])<<16U);
        #pragma unroll
        for(unsigned j=0;j<N;++j) if(j<rows) acc[j]=fmaf(val,x[j*width+k],acc[j]);
    }
    #pragma unroll
    for(unsigned j=0;j<N;++j) if(j<rows){
        for(unsigned off=16;off;off>>=1) acc[j]+=__shfl_down(acc[j],off,32);
        if(!lane) out[j*stride+word]=acc[j];
    }
}
#include "engram/hip/inject_kernel.hpp"
#include <future>
#include <atomic>
#include <cerrno>
__global__ void partial435(const float* a,const float* b,const float* kv,const float* q,const float* k,float* out,unsigned R,unsigned D){
 unsigned t=blockIdx.x,c=threadIdx.x/32,l=threadIdx.x%32,n=D/640;
 const float* h=(t<R?a:b)+t%R*4*D;
 kv+=t*5*D;
 float hh=0,kk=0,dk=0;
 for(unsigned i=c*640+l;i<(c+1)*640;i+=32){
  hh=hh+h[i]*h[i];kk=kk+kv[i]*kv[i];dk=dk+(h[i]*(q[i]*k[i]))*kv[i];
 }
 using strix::engram::hip::inject_butterfly;
 hh=inject_butterfly(hh);kk=inject_butterfly(kk);dk=inject_butterfly(dk);
 if(!l){float* p=out+(t*4*n+c)*3;p[0]=hh;p[1]=kk;p[2]=dk;}
}
__global__ void finish435(float* a,float* b,const float* kv,const float* x,const float* y,const float* z,unsigned R,unsigned D,float inv){
 unsigned t=blockIdx.x,cp=threadIdx.x;
 __shared__ float gate[4];
 if(cp<4){
  float hh=0,kk=0,dk=0;
  for(int j=0;j<8;j++){
   const float* p=j<3?x+((t*4+cp)*3+j)*3:j<5?y+((t*4+cp)*2+j-3)*3:z+((t*4+cp)*3+j-5)*3;
   hh+=p[0];kk+=p[1];dk+=p[2];
  }
  float rh=strix::numeric::declared_rsqrt(hh/5120.f+1e-20f);
  float rk=strix::numeric::declared_rsqrt(kk/5120.f+1e-20f);
  gate[cp]=strix::numeric::engram_gate_of((dk*(rh*rk))*inv);
 }
 __syncthreads();
 float* h=(t<R?a:b)+t%R*4*D;
 for(unsigned i=cp;i<4*D;i+=blockDim.x)h[i]=h[i]+gate[i/D]*kv[(t*5+4)*D+i%D];
}
#include "strix/deepseek41_model.hpp"
#include "strix/ds41_engram.hpp"
#include "strix/ds41_packed.hpp"
#include "strix/hip_ds41_f16_rows.hpp"
#include "strix/hip_ds41_layer.hpp"
#include "source430.hpp"
#include "tp3_plan365.hpp"
#include <openssl/sha.h>
unsigned consumer377=0;
static bool checkpointsOnly773=false;
template<typename T>void digest(T* src,unsigned rows,unsigned width,unsigned start,unsigned count,const char* name){
 if(checkpointsOnly773&&strcmp(name,"logits")&&strcmp(name,"headInput"))return;
 unsigned stride=width/count;
 unsigned nr=max(1u,1048576u/(stride*unsigned(sizeof(T))));
 vector<T> buf(min(nr,rows)*stride);
 for(unsigned i=0;i<count;i++){
  SHA256_CTX ctx; SHA256_Init(&ctx);
  for(unsigned r=0;r<rows;r+=nr){
   unsigned len=min(nr,rows-r);
   OK(hipMemcpy2D(buf.data(),stride*sizeof(T),src+r*width+i*stride,width*sizeof(T),stride*sizeof(T),len,hipMemcpyDeviceToHost));
   if constexpr(is_same_v<T,float>)for(unsigned j=0;j<len*stride;j++)if(!isfinite(buf[j]))exit(7);
   SHA256_Update(&ctx,buf.data(),len*stride*sizeof(T));
  }
  unsigned char hash[32];SHA256_Final(hash,&ctx);
  if(consumer377>3)printf("L%u_",consumer377);
  printf("%s %u ",name,start+i);for(auto x:hash)printf("%02x",x);puts("");
 }
}

thread_local unsigned wm_band35=8;
__global__ void queues386(PrefillExpertAssignmentsBuffers a,PrefillExpertAssignmentsBuffers q,unsigned first,unsigned n){
 unsigned t=blockIdx.x*blockDim.x+threadIdx.x;
 if(t<n){
  q.entry_rows[t]=a.entry_rows[t+first];
  q.entry_slots[t]=t;
 }
 if(t>=*a.batch_total)return;
 unsigned lo=0,hi=*a.batch_total;
 while(lo<hi){
  unsigned k=(lo+hi)/2;
  if(a.batch_begin[k]+a.batch_count[k]<=first)lo=k+1;
  else hi=k;
 }
 unsigned start=a.batch_begin[t],end=start+a.batch_count[t];
 if(end<=first||start>=first+n)return;
 unsigned idx=t-lo;
 q.batch_begin[idx]=max(start,first)-first;
 q.batch_count[idx]=min(end,first+n)-max(start,first);
 q.batch_expert[idx]=a.batch_expert[t];
 if(end>=first+n)*q.batch_total=idx+1;
}
__global__ void restore386(const unsigned* slots,const uint4* src,uint4* dst,unsigned words){
 unsigned t=blockIdx.x;
 for(unsigned i=threadIdx.x;i<words;i+=blockDim.x)dst[slots[t]*words+i]=src[t*words+i];
}

__global__ void invert387(unsigned n,const unsigned* slots,const float* w,unsigned* inverse,float* sorted){
 unsigned t=blockIdx.x*256+threadIdx.x;if(t<n){unsigned k=slots[t];inverse[k]=t;sorted[t]=w[k];}
}
__global__ void order387(unsigned n,unsigned* order,const unsigned* inverse){
 unsigned t=blockIdx.x*256+threadIdx.x;if(t<n)order[t]=inverse[order[t]];
}
// Return mapped buffers to the pool only after the whole block has synchronized.
struct Mapped773 { unsigned char *cpu,*gpu;size_t bytes; };
static std::unordered_map<size_t,std::vector<Mapped773>> buffers773;
static std::vector<Mapped773> pending773;
static bool reusePackets773=false;
static size_t savedPackets773=0,hitsPackets773=0,newPackets773=0,activePackets773=0;
static double hostMs773=0;
static void return773(){
 if(activePackets773)exit(151);
 for(auto v:pending773){
  if(savedPackets773+v.bytes>(size_t(512)<<20)){ OK(hipHostFree(v.cpu));continue; }
  buffers773[v.bytes].push_back(v);savedPackets773+=v.bytes;
 }
 pending773.clear();
}
static void clear773(){
 for(auto &bin:buffers773)for(auto v:bin.second){OK(hipHostFree(v.cpu));savedPackets773-=v.bytes;}
 buffers773.clear();
 if(savedPackets773||activePackets773||!pending773.empty())exit(152);
}
struct Packet327 {
 unsigned char *cpu=nullptr,*gpu=nullptr;size_t n=0,cap773=0;
 Packet327()=default;
 Packet327(const Packet327&)=delete;
 Packet327& operator=(const Packet327&)=delete;
 void resize(size_t len){
  auto t=chrono::steady_clock::now();
  if(cpu||!len)exit(153);
  n=cap773=len;
  auto &bin=buffers773[len];
  if(reusePackets773&&!bin.empty()){
   auto v=bin.back();bin.pop_back();cpu=v.cpu;gpu=v.gpu;
   savedPackets773-=len;hitsPackets773++;
   memset(cpu,0,len);
  }else{
   OK(hipHostMalloc((void**)&cpu,n,hipHostMallocMapped));
   OK(hipHostGetDevicePointer((void**)&gpu,cpu,0));
   newPackets773++;
  }
  activePackets773++;
  hostMs773+=chrono::duration<double,milli>(chrono::steady_clock::now()-t).count();
 }
 unsigned char* data(){return cpu;}
 size_t size()const{return n;}
 ~Packet327(){
  if(!cpu)return;
  auto t=chrono::steady_clock::now();
  if(reusePackets773)pending773.push_back({cpu,gpu,cap773});
  else OK(hipHostFree(cpu));
  activePackets773--;
  hostMs773+=chrono::duration<double,milli>(chrono::steady_clock::now()-t).count();
 }
};

__global__ void cat331(const uint4* x,const uint4* y,const uint4* z,uint4* out,unsigned w0,unsigned w1,unsigned w2){
 unsigned r=blockIdx.x;
 for(unsigned i=threadIdx.x;i<w0+w1+w2;i+=blockDim.x)
  out[r*(w0+w1+w2)+i]=i<w0?x[r*w0+i]:i<w0+w1?y[r*w1+i-w0]:z[r*w2+i-w0-w1];
}
#include "strix/ds41_native_fp8.hpp"
#include "strix/hip_ds41_attention.hpp"
#include "hc773.inc"
template<unsigned E,unsigned Variant,unsigned Mode>
__global__ void packed1271(Q8A8View v,unsigned rb,unsigned ob,unsigned shift) {
    __shared__ float sh[8][2*E][32];
    unsigned l=threadIdx.x%32, w=threadIdx.x/32, h=l/16, col=l%16;
    static_assert(E==8);
    w=__builtin_amdgcn_readfirstlane(w);
    unsigned tile=blockIdx.z*ob+(blockIdx.x>>shift);
    unsigned o=tile*16+col, base=(blockIdx.y*rb+(blockIdx.x&(rb-1)))*(4*E);
    unsigned ar=base+col, groups=v.width/32, full=Mode==1?1280:Mode==2?8192:4096;
    unsigned off=Mode==4096?(tile/64)*4096:0;
    float sum[4][2*E]={};
#pragma unroll 1
    for(unsigned s=0;s<groups;s+=32){
#pragma unroll 8
        for(unsigned j=0;j<4;++j){
            unsigned g=s+w+8*j;
            if(g>=groups)continue;
            unsigned ro=v.first+o;
            unsigned raw=v.scales[(ro/32)*(Mode/32)+v.k_offset/32+g];
            raw=__builtin_amdgcn_readfirstlane(raw);
            float scale=fp8_scale((raw&15U)+108U);
            const unsigned flags=(raw>>(4U+2U*(tile&1U)))&3U;
            auto ptr=reinterpret_cast<const v4i*>(v.weight)+(tile*(Mode/32)+v.k_offset/32+g)*96+col;
            unsigned xr=ar;
            auto x=reinterpret_cast<const v4i*>(v.codes+size_t(xr)*v.x_stride+off+32*g);
            auto x2=x+v.x_stride;
            // Each half-wave supplies its own even or odd activation rows.
            unsigned src1271=base+2*(col%8)+h+(col/8)*16;
            float dl=scale*v.deltas[(size_t(src1271)*v.x_stride+off)/32+g];
            v8i p{},q{},z{},p2{},q2{},z2{};
#pragma unroll
            for(unsigned b=0;b<2;++b){
                auto a=ptr[16*b],m=ptr[32+16*b];
                p=STRIX_HIP_WMMA_IU8(true,x[b],false,a,p,false);
                q=STRIX_HIP_WMMA_IU8(true,x[b],true,m,q,false);

                p2=STRIX_HIP_WMMA_IU8(true,x2[b],false,a,p2,false);
                q2=STRIX_HIP_WMMA_IU8(true,x2[b],true,m,q2,false);
                if(Variant==1 ? (flags & (1U<<b)) : flags){
                    auto t=ptr[64+16*b];
                    z=STRIX_HIP_WMMA_IU8(true,x[b],true,t,z,false);
                    z2=STRIX_HIP_WMMA_IU8(true,x2[b],true,t,z2,false);
                }
            }
            { constexpr unsigned e=0;
              int dot=8*(p[e]+256*q[e])+z[e];
              sum[j][0]+=float(dot)*__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(dl),0x150+0,15,15,true)); }
            { constexpr unsigned e=0;
              int dot=8*(p2[e]+256*q2[e])+z2[e];
              sum[j][8]+=float(dot)*__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(dl),0x150+8,15,15,true)); }
            { constexpr unsigned e=1;
              int dot=8*(p[e]+256*q[e])+z[e];
              sum[j][1]+=float(dot)*__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(dl),0x150+1,15,15,true)); }
            { constexpr unsigned e=1;
              int dot=8*(p2[e]+256*q2[e])+z2[e];
              sum[j][9]+=float(dot)*__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(dl),0x150+9,15,15,true)); }
            { constexpr unsigned e=2;
              int dot=8*(p[e]+256*q[e])+z[e];
              sum[j][2]+=float(dot)*__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(dl),0x150+2,15,15,true)); }
            { constexpr unsigned e=2;
              int dot=8*(p2[e]+256*q2[e])+z2[e];
              sum[j][10]+=float(dot)*__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(dl),0x150+10,15,15,true)); }
            { constexpr unsigned e=3;
              int dot=8*(p[e]+256*q[e])+z[e];
              sum[j][3]+=float(dot)*__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(dl),0x150+3,15,15,true)); }
            { constexpr unsigned e=3;
              int dot=8*(p2[e]+256*q2[e])+z2[e];
              sum[j][11]+=float(dot)*__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(dl),0x150+11,15,15,true)); }
            { constexpr unsigned e=4;
              int dot=8*(p[e]+256*q[e])+z[e];
              sum[j][4]+=float(dot)*__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(dl),0x150+4,15,15,true)); }
            { constexpr unsigned e=4;
              int dot=8*(p2[e]+256*q2[e])+z2[e];
              sum[j][12]+=float(dot)*__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(dl),0x150+12,15,15,true)); }
            { constexpr unsigned e=5;
              int dot=8*(p[e]+256*q[e])+z[e];
              sum[j][5]+=float(dot)*__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(dl),0x150+5,15,15,true)); }
            { constexpr unsigned e=5;
              int dot=8*(p2[e]+256*q2[e])+z2[e];
              sum[j][13]+=float(dot)*__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(dl),0x150+13,15,15,true)); }
            { constexpr unsigned e=6;
              int dot=8*(p[e]+256*q[e])+z[e];
              sum[j][6]+=float(dot)*__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(dl),0x150+6,15,15,true)); }
            { constexpr unsigned e=6;
              int dot=8*(p2[e]+256*q2[e])+z2[e];
              sum[j][14]+=float(dot)*__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(dl),0x150+14,15,15,true)); }
            { constexpr unsigned e=7;
              int dot=8*(p[e]+256*q[e])+z[e];
              sum[j][7]+=float(dot)*__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(dl),0x150+7,15,15,true)); }
            { constexpr unsigned e=7;
              int dot=8*(p2[e]+256*q2[e])+z2[e];
              sum[j][15]+=float(dot)*__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(dl),0x150+15,15,15,true)); }

        }
    }
#pragma unroll
    for(unsigned e=0;e<2*E;++e){
        sh[w][e][l]=(sum[0][e]+sum[2][e])+(sum[1][e]+sum[3][e]);
    }
    __syncthreads();
    for(unsigned e=w;e<2*E;e+=8){
        unsigned r=base+2*e+h;
        if(r<v.rows){
            float f=((sh[0][e][l]+sh[4][e][l])+(sh[2][e][l]+sh[6][e][l]))+
                    ((sh[1][e][l]+sh[5][e][l])+(sh[3][e][l]+sh[7][e][l]));
            auto dst=v.out+size_t(r)*v.out_stride+o;
            *dst=v.accumulate?*dst+f:f;
        }
    }
}

__global__ void scale379(NormView v,float* out){
 __shared__ float sums[8];
 unsigned r=blockIdx.x,c=threadIdx.x/32,l=threadIdx.x%32;
 float x=0;
 #pragma unroll
 for(unsigned k=0;k<20;k++){
  float a=v.x[r*5120+c*640+k*32+l];
  x=x+a*a;
 }
 x=butterfly(x);if(!l)sums[c]=x;
 __syncthreads();
 if(!threadIdx.x){
  float total=0;
  for(int k=0;k<8;k++)total+=sums[k];
  out[r]=declared_rsqrt(total/5120.f+v.eps);
 }
}
// 24 mix words, 800 code words, 100 scales, 12 routing words, 1 normalization factor.
template<bool pack> __global__ void wire379(unsigned* full,unsigned* wire,unsigned rows,unsigned first,const float* scale){
 unsigned r=blockIdx.x;
 for(unsigned i=threadIdx.x;i<936;i+=blockDim.x){
  unsigned pos=i<24?r*24+i:i<824?rows*24+r*1280+first/4+i-24:
               i<924?rows*1304+r*160+first/32+i-824:
               i<930?rows*1464+r*6+i-924:rows*1470+r*6+i-930;
  if constexpr(pack)wire[r*937+i]=full[pos];
  else full[pos]=wire[r*937+i];
 }
 if constexpr(pack)if(!threadIdx.x)wire[r*937+936]=__float_as_uint(scale[r]);
}
__global__ void local379(NormView v,const float* src,const unsigned* wire,unsigned start,unsigned live){
 unsigned r=blockIdx.x;
 float rr=__uint_as_float(wire[r*937+936]);
 for(unsigned j=threadIdx.x;j<1920;j+=blockDim.x){
  unsigned i=start+j;
  norm_emit(v,nullptr,v.codes,v.deltas,v.sums,r,i,i/32,r<live?src[r*1920+j]:0.f,rr);
 }
}

__global__ void partial340(NormView v,float* dst){
 unsigned r=blockIdx.x,c=threadIdx.x/32,l=threadIdx.x%32;
 float acc=0,pre[4];collapse_pre(v.mixes,r,pre);
 for(unsigned k=0;k<20;k++){
  float y=norm_input(nullptr,0,v.hc_stream,v.n,r,c*640+k*32+l,pre);
  acc=acc+y*y;
 }
 acc=butterfly(acc);if(!l)dst[r*(v.n/640)+c]=acc;
}
__global__ void emit340(NormView v,const float* sums340){
 unsigned r=blockIdx.x,c=threadIdx.x/32,l=threadIdx.x%32;
 float total=0,pre[4];collapse_pre(v.mixes,r,pre);
 for(unsigned j=0;j<8;j++)total+=sums340[r*8+j];
 float rr=declared_rsqrt(total/5120.f+v.eps);
 for(unsigned k=0;k<20;k++){
  unsigned i=c*640+k*32+l;
  float y=norm_input(nullptr,0,v.hc_stream,v.n,r,i,pre);
  norm_emit(v,v.out,v.codes,v.deltas,v.sums,r,i,i/32,y,rr);
 }
}
template<class T>__global__ void cat340(const T* a,const T* b,const T* c,T* x,unsigned unit){
 unsigned r=blockIdx.x;
 for(unsigned i=threadIdx.x;i<8*unit;i+=blockDim.x)
 x[r*8*unit+i]=i<3*unit?a[r*3*unit+i]:i<5*unit?b[r*2*unit+i-3*unit]:c[r*3*unit+i-5*unit];
}

__global__ void sums340(int8_t* x,int* sums,unsigned n){
 unsigned i=blockIdx.x*256+threadIdx.x;if(i>=n)return;
 int a=x[i];
 for(int k=16;k;k>>=1)a+=__shfl_xor(a,k,32);
 if(!(i%32))sums[i/32]=a;
}
__global__ void join326(float* lo,const float* hi,unsigned n){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n)lo[i]=lo[i]+hi[i];
}

__global__ void gather327(const uint4* src,const uint4* mid,uint4* c,uint4* d,unsigned R,unsigned half,unsigned left,unsigned right){
 unsigned r=blockIdx.x,i=threadIdx.x;
 unsigned leaf=half?right:left,hub=8-left-right;
 unsigned group=i/64+4*half;
 bool owned=half?group>=8-right:group<left;
 unsigned lo=(group-(half?8-right:0)),mi=group-left;
 c[r*256+i]=owned?src[(r*leaf+lo)*64+i%64]:mid[(r*hub+mi)*64+i%64];
 if(i<32){
  group=i/8+4*half;
  owned=half?group>=8-right:group<left;
  lo=group-(half?8-right:0);mi=group-left;
  d[r*32+i]=owned?src[R*leaf*64+(r*leaf+lo)*8+i%8]:mid[R*hub*64+(r*hub+mi)*8+i%8];
 }
}

static unsigned char* expert773[40][3]{};
static std::unordered_set<void*> retained773;
static size_t bytes773=0;
static unsigned hits773=0;
#include <thread>
#include <functional>
#include <mutex>
#include <condition_variable>
#include <cstdlib>
struct Lane773 {
 std::mutex m;
 std::condition_variable ready,done;
 bool running=false,closing=false;
 std::function<void()> job;
 std::thread worker;
 void run(){
  std::unique_lock<std::mutex> lock(m);
  for(;;){
   ready.wait(lock,[&]{return running||closing;});
   if(closing)return;
   auto fn=std::move(job);
   lock.unlock();fn();fn=nullptr;lock.lock();
   running=false;done.notify_one();
  }
 }
 void start(std::function<void()> fn){
  std::lock_guard<std::mutex> lock(m);
  if(running||closing)std::abort();
  if(!worker.joinable())worker=std::thread([this]{run();});
  job=std::move(fn);running=true;ready.notify_one();
 }
 void wait(){
  std::unique_lock<std::mutex> lock(m);
  done.wait(lock,[&]{return !running;});
 }
 ~Lane773(){
  if(worker.joinable()){
   wait();
   {std::lock_guard<std::mutex> lock(m);closing=true;ready.notify_one();}
   worker.join();
  }
 }
};
struct Task773 {
 std::thread direct;
 Lane773* lane;
 Task773(Lane773* l,std::function<void()> fn):lane(l){
  if(lane)lane->start(std::move(fn));else direct=std::thread(std::move(fn));
 }
 bool joinable()const{return lane||direct.joinable();}
 void join(){
  if(lane){lane->wait();lane=nullptr;}else direct.join();
 }
 ~Task773(){if(joinable())std::abort();}
};

// Send each complete span only after its reader publishes it.
// A single writer owns each socket until the full exchange completes.
template<class Local>
static void forward773(int* sockets,unsigned char* left,unsigned char* right,
                       size_t bytes,Lane773* lanes,Local local){
 struct Progress{
  std::mutex lock;
  std::condition_variable changed;
  size_t received=0;
 } progress[2];
 unsigned char* payload[2]={left,right};
 auto readSide=[&](int from){
  auto& p=progress[from];
  size_t pos=0;
  while(pos<bytes){
   const size_t end=std::min(bytes,pos+size_t(131072));
   while(pos<end){
    auto n=recv(sockets[from],payload[from]+pos,end-pos,0);
    if(n<0&&errno==EINTR)continue;
    if(n<=0)std::_Exit(26);
    pos+=size_t(n);
   }
   {std::lock_guard<std::mutex> guard(p.lock);p.received=pos;}
   p.changed.notify_one();
  }
 };
 auto writeSide=[&](int to){
  local(to);
  int from=1-to;
  auto& p=progress[from];
  size_t pos=0;
  while(pos<bytes){
   std::unique_lock<std::mutex> guard(p.lock);
   p.changed.wait(guard,[&]{return p.received>pos;});
   const size_t end=p.received;
   guard.unlock();
   while(pos<end){
    auto n=send(sockets[to],payload[from]+pos,end-pos,MSG_NOSIGNAL);
    if(n<0&&errno==EINTR)continue;
    if(n<=0)std::_Exit(26);
    pos+=size_t(n);
   }
  }
 };
 Task773 tx0(lanes,[&]{writeSide(0);});
 Task773 tx1(lanes?lanes+1:nullptr,[&]{writeSide(1);});
 Task773 rx0(lanes?lanes+2:nullptr,[&]{readSide(0);});
 readSide(1);
 rx0.join();tx0.join();tx1.join();
}

#include <map>
#include <sys/stat.h>
static std::map<string,Q8A8View> projected773;
static size_t packedBytes773=0;
static unsigned packedHits773=0;
static float *eq773=nullptr,*ek773=nullptr;
static uint8_t* ew773=nullptr;
static int fd[2]={-1,-1};
__global__ void natural773(unsigned* ids,unsigned* counts,unsigned start,unsigned ratio){
 unsigned i=blockIdx.x,k=threadIdx.x,n=(start+i+1)/ratio;
 if(!k)counts[i]=n;
 ids[i*512+k]=k<n?k:~0u;
}
static unsigned stops1315[2]={0,0},expectedSkip1312=0;

namespace projection1379 {
constexpr unsigned wave=32;
__device__ inline float f16_to_float(uint16_t x){return float(__builtin_bit_cast(_Float16,x));}
__device__ inline float butterfly(float v){for(int d=16;d;d>>=1)v=v+__shfl_xor(v,d,32);return v;}
constexpr unsigned f16t_slab = 128;
// In LDS, element i = 32 s + l of a slab sits at (s / V) * 32 V + l V + s % V: lane l reads V consecutive s values with
// one V-wide load (V 1, 2 or 4), consecutive lanes at consecutive addresses.
template <unsigned V>
__device__ __forceinline__ unsigned f16t_slot(unsigned i) {
    const unsigned s = i / wave, l = i % wave;
    return (s / V) * wave * V + l * V + s % V;
}
template <unsigned RB, unsigned OB, unsigned GROUP, unsigned WR, bool FUSED>
__device__ __forceinline__ void f16_tiled_pf_body(const F16RowsView& v, unsigned row_tiles, unsigned output_tiles,
                                                  const unsigned* wide_flag) {
    if (wide_flag && (*wide_flag != 0U) == FUSED) return;
    constexpr unsigned S = f16t_slab, WO = 16U, T = RB / WR * (OB / WO) * 32U;
    constexpr unsigned NX = (RB * S / 4U + T - 1U) / T, NW = (OB * S / 8U + T - 1U) / T;
    static_assert(RB % WR == 0 && OB % WO == 0 && T <= 1024U && (RB + OB) * S * sizeof(float) <= 65536U);
    __shared__ float xs[RB][S];
    __shared__ float ws[OB][S];
    const unsigned b = blockIdx.x, g = b / (GROUP * output_tiles);
    const unsigned rem = b - g * GROUP * output_tiles;
    const unsigned in_group = row_tiles - g * GROUP < GROUP ? row_tiles - g * GROUP : GROUP;
    const unsigned r0 = (g * GROUP + rem % in_group) * RB, o0 = (rem / in_group) * OB;
    const unsigned tid = threadIdx.x, l = tid % wave, w = tid / wave;
    const unsigned wr = (w % (RB / WR)) * WR, wo = (w / (RB / WR)) * WO;
    float acc[WR][WO];
#pragma unroll
    for (unsigned r = 0; r < WR; ++r)
#pragma unroll
        for (unsigned j = 0; j < WO; ++j) acc[r][j] = 0.0F;
    float4 px[NX];
    uint4 pw[NW];
    const auto fetch = [&](unsigned k0) {  // raw words of slab k0 (clamped rows/outputs, as f16_tiled_kernel)
#pragma unroll
        for (unsigned n = 0; n < NX; ++n) {
            const unsigned q = tid + n * T;
            if (q < RB * S / 4U) {
                const unsigned r = q / (S / 4U), c = q % (S / 4U);
                const unsigned row = r0 + r < v.rows ? r0 + r : v.rows - 1U;
                px[n] = *reinterpret_cast<const float4*>(v.x + static_cast<std::size_t>(row) * v.x_stride + k0 + c * 4U);
            }
        }
#pragma unroll
        for (unsigned n = 0; n < NW; ++n) {
            const unsigned q = tid + n * T;
            if (q < OB * S / 8U) {
                const unsigned o = q / (S / 8U), c = q % (S / 8U);
                const unsigned out = o0 + o < v.count ? o0 + o : v.count - 1U;
                pw[n] = *reinterpret_cast<const uint4*>(v.weight + static_cast<std::size_t>(v.first + out) * v.width + k0 + c * 8U);
            }
        }
    };
    const auto publish = [&]() {  // the same values and LDS slots as f16_tiled_kernel<.., V = 2>
#pragma unroll
        for (unsigned n = 0; n < NX; ++n) {
            const unsigned q = tid + n * T;
            if (q < RB * S / 4U) {
                const unsigned r = q / (S / 4U), c = q % (S / 4U);
                xs[r][f16t_slot<2>(c * 4U)] = px[n].x;
                xs[r][f16t_slot<2>(c * 4U + 1U)] = px[n].y;
                xs[r][f16t_slot<2>(c * 4U + 2U)] = px[n].z;
                xs[r][f16t_slot<2>(c * 4U + 3U)] = px[n].w;
            }
        }
#pragma unroll
        for (unsigned n = 0; n < NW; ++n) {
            const unsigned q = tid + n * T;
            if (q < OB * S / 8U) {
                const unsigned o = q / (S / 8U), c = q % (S / 8U);
                const unsigned words[4] = {pw[n].x, pw[n].y, pw[n].z, pw[n].w};
#pragma unroll
                for (unsigned k = 0; k < 4; ++k) {
                    ws[o][f16t_slot<2>(c * 8U + 2U * k)] = f16_to_float(static_cast<std::uint16_t>(words[k] & 0xFFFFU));
                    ws[o][f16t_slot<2>(c * 8U + 2U * k + 1U)] = f16_to_float(static_cast<std::uint16_t>(words[k] >> 16U));
                }
            }
        }
    };
    fetch(0);
    for (unsigned k0 = 0; k0 < v.width; k0 += S) {
        publish();
        __syncthreads();  // current slab visible
        if (k0 + S < v.width) fetch(k0 + S);  // consumed only by the next publish
#pragma unroll
        for (unsigned sb = 0; sb < S / wave / 2U; ++sb) {  // steps s = 2 sb, 2 sb + 1, ascending
            float xv[2][WR], wv[WO][2];
#pragma unroll
            for (unsigned r = 0; r < WR; ++r)
#pragma unroll
                for (unsigned t = 0; t < 2; ++t) xv[t][r] = xs[wr + r][sb * wave * 2U + l * 2U + t];
#pragma unroll
            for (unsigned j = 0; j < WO; ++j)
#pragma unroll
                for (unsigned t = 0; t < 2; ++t) wv[j][t] = ws[wo + j][sb * wave * 2U + l * 2U + t];
#pragma unroll
            for (unsigned t = 0; t < 2; ++t)
#pragma unroll
                for (unsigned r = 0; r < WR; ++r)
#pragma unroll
                    for (unsigned j = 0; j < WO; ++j) {
                        if constexpr (FUSED) acc[r][j] = __builtin_fmaf(wv[j][t], xv[t][r], acc[r][j]);
                        else acc[r][j] = acc[r][j] + wv[j][t] * xv[t][r];
                    }
        }
        __syncthreads();  // all readers finish before the next publish
    }
#pragma unroll
    for (unsigned r = 0; r < WR; ++r)
#pragma unroll
        for (unsigned j = 0; j < WO; ++j) {
            const float t = butterfly(acc[r][j]);
            const unsigned row = r0 + wr + r, o = o0 + wo + j;
            if (l == j && row < v.rows && o < v.count) v.out[static_cast<std::size_t>(row) * v.out_stride + o] = t;
        }
}
template <unsigned RB, unsigned OB, unsigned GROUP, unsigned WR, bool FUSED>
__global__ __launch_bounds__(RB / WR * (OB / 16U) * 32U) void f16_tiled_pf_kernel(F16RowsView v, unsigned row_tiles, unsigned output_tiles,
                                                                                        const unsigned* wide_flag) {
    f16_tiled_pf_body<RB, OB, GROUP, WR, FUSED>(v, row_tiles, output_tiles, wide_flag);
}


void more1382(F16RowsView a,F16RowsView* b,unsigned frame,unsigned layer,unsigned j,unsigned kind){
 if(layer>=40||kind>2||!a.rows||a.rows%32||a.rows>512||bool(b)!=(kind!=2))exit(238);
 auto launch=[](F16RowsView v){
  if(v.first||v.x_stride!=v.width||v.out_stride!=v.count||v.width%128||v.count%32)exit(238);
  unsigned nr=v.rows/32,nc=v.count/32;
  f16_tiled_pf_kernel<32,32,8,4,false><<<nr*nc,512>>>(v,nr,nc,nullptr);
  OK(hipGetLastError());
 };
 if(kind==1){
  if(a.width!=1280||a.count!=4096||b->width!=5120||b->count!=32)exit(238);
 }else if(a.width!=5120||a.count!=512||(b&&(b->width!=5120||b->count!=512)))exit(238);
 if(b&&a.rows!=b->rows)exit(238);
 launch(a);if(b)launch(*b);
 fprintf(stderr,"MORE1382 %u %u %u %u %u\n",frame,layer,j,a.rows,kind);
 static bool checked[40][17][3]={};
 if(!checked[layer][a.rows/32][kind]){
  size_t n=a.rows*a.count*4,m=b?b->rows*b->count*4:0;
  auto snap=[&](){
   vector<unsigned char> out(n+m);
   OK(hipMemcpy(out.data(),a.out,n,hipMemcpyDeviceToHost));
   if(b)OK(hipMemcpy(out.data()+n,b->out,m,hipMemcpyDeviceToHost));
   return out;
  };
  auto got=snap();
  OK(hipMemset(a.out,255,n));
  if(b){OK(hipMemset(b->out,255,m));enqueue_f16_rows_pair(a,*b,nullptr);}
  else enqueue_f16_rows(a,nullptr);
  if(got!=snap()){fprintf(stderr,"MISMATCH1382 %u %u %u\n",layer,a.rows,kind);exit(239);}
  checked[layer][a.rows/32][kind]=true;
  fprintf(stderr,"GOLD1382 %u %u %u\n",layer,a.rows,kind);
 }
}
void project(F16RowsView a,F16RowsView b,unsigned frame,unsigned layer,unsigned j){
 if(a.rows!=b.rows || a.width!=1280||a.count!=4096||b.width!=5120||b.count!=32||a.rows%32||!a.rows||a.rows>512)exit(238);
 for(auto v:{a,b}){
  if(v.first||v.x_stride!=v.width||v.out_stride!=v.count)exit(238);
  unsigned nr=v.rows/32,nc=v.count/32;
  f16_tiled_pf_kernel<32,32,8,4,false><<<nr*nc,512>>>(v,nr,nc,nullptr);
  OK(hipGetLastError());
 }
 fprintf(stderr,"PF1379 %u %u %u %u\n",frame,layer,j,a.rows);
 static bool checked[40][17]={};
 if(!checked[layer][a.rows/32]){
  auto snapshot=[&](){
   vector<unsigned char> data(a.rows*(4096+32)*4);
   OK(hipMemcpy(data.data(),a.out,a.rows*4096*4,hipMemcpyDeviceToHost));
   OK(hipMemcpy(data.data()+a.rows*4096*4,b.out,b.rows*32*4,hipMemcpyDeviceToHost));
   return data;
  };
  auto got=snapshot();
  OK(hipMemset(a.out,255,a.rows*4096*4));OK(hipMemset(b.out,255,b.rows*32*4));
  enqueue_f16_rows_pair(a,b,nullptr);
  if(got!=snapshot()){fprintf(stderr,"MISMATCH1379 %u %u\n",layer,a.rows);exit(239);}
  checked[layer][a.rows/32]=true;
  fprintf(stderr,"GOLD1379 %u %u\n",layer,a.rows);
 }
}
}

int block773(int argc,char**argv,unsigned frame1237,unsigned seq){


 if(!seq)fprintf(stderr,"CYCLE1237 %u %zu\n",frame1237,bytes773);
 consumer377=0;
 const auto startIO773=chrono::steady_clock::now();
 auto trace1220=[&](const char* label){
  auto stamp=chrono::steady_clock::now();
  fprintf(stderr,"EDGE1220 %u %s %.6f\n",seq,label,chrono::duration<double,std::milli>(stamp-startIO773).count());
 };

 static const std::unordered_set<std::string> names1222={"../expert335/site363_343","../expert335/site363_344","../expert335/site361","../expert335/site363_361","../expert335/site363_350","../expert335/site405_single","../expert335/index427","../expert335/site403_comp363","../expert335/site392_comp363","../expert335/site403_site361","../expert335/site392_site361","../expert335/index432_24","../expert335/index432_28","../expert335/index432_32","../expert335/index432_36","../expert335/site377_8_343","../expert335/site377_8_344","../expert335/site377_8_350","../expert335/site377_14_343","../expert335/site377_14_344","../expert335/site377_14_350","../expert335/site377_20_343","../expert335/site377_20_344","../expert335/site377_20_350","../expert335/site377_24_343","../expert335/site377_24_344","../expert335/site377_24_350","../expert335/site377_28_343","../expert335/site377_28_344","../expert335/site377_28_350","../expert335/site377_32_343","../expert335/site377_32_344","../expert335/site377_32_350","../expert335/site377_36_343","../expert335/site377_36_344","../expert335/site377_36_350"};
 static std::unordered_map<std::string,std::vector<unsigned char>> cache1222;
 static size_t bytes1222=0;
 size_t reads1222=0,hits1222=0;
 double latency1222=0;
 auto open1222=[&](const char* path,const char* mode)->FILE*{
  if(!names1222.count(path))return fopen(path,mode);
  if(strcmp(mode,"rb"))exit(241);
  auto before=chrono::steady_clock::now();
  auto& data=cache1222[path];
  if(data.empty()){
   auto f=fopen(path,"rb");
   if(!f||fseeko(f,0,SEEK_END))exit(242);
   auto bytes=ftello(f);
   if(bytes<=0||bytes>12*1024*1024||bytes1222+bytes>203538112||fseeko(f,0,SEEK_SET))exit(242);
   data.resize(bytes);
   if(fread(data.data(),1,bytes,f)!=size_t(bytes)||fgetc(f)!=EOF||ferror(f)||fclose(f))exit(242);
   bytes1222+=bytes;reads1222++;
  }else hits1222++;
  auto fp=fmemopen(data.data(),data.size(),"rb");
  if(!fp)exit(242);
  latency1222+=chrono::duration<double,std::milli>(chrono::steady_clock::now()-before).count();
  return fp;
 };
 const bool overlap773=false;
 const unsigned groups773=4;
 const bool reuse773=seq!=0;
 const bool early773=seq!=0;
 const bool splitIndex773=true;
 const bool filter773=true;
 const bool source773=1;
 const bool delta773=false;
 const bool pooled773=0;
 const bool pipeline773=false;
 const bool fast1338=seq!=0;
 unsigned runs1338=0;
 const bool slim773=seq>1;
 const bool short773=seq==2||seq==4||seq==5||seq==8;
 unsigned trimmed773=0;
 unsigned relays773=0;
 static Lane773 poolIO773[3];
 unsigned exchanges773=0;
 auto lane773=[&](int i)->Lane773*{return pooled773?&poolIO773[i]:nullptr;};
 const bool sharedPrefix773=false;
 fprintf(stderr,"SHARED773 %u %u\n",seq,unsigned(sharedPrefix773));
 fprintf(stderr,"DELTA773 %u %u\n",seq,unsigned(delta773));
 fprintf(stderr,"SOURCE773 %u %u\n",seq,unsigned(source773));
 fprintf(stderr,"FILTER773 %u %u\n",seq,unsigned(filter773));
 fprintf(stderr,"SPLIT773 %u %u\n",seq,unsigned(splitIndex773));
 reusePackets773=true;
 fprintf(stderr,"MODE773 %u %d\n",seq,int(early773));
 checkpointsOnly773=true;
 if(argc!=5)return 2;
 unsigned rank=atoi(argv[1]),R=atoi(argv[2]),seed=atoi(argv[3]);
 if(rank>3||R<1||R>1024)return 3;
 constexpr unsigned K=6,I=2304,H=5120;
 unsigned N=R*K,local=rank==3?I:768,O=rank==3?H:rank==1?1280:1920;
 const auto fmt=WeightFormat::mxfp4;

 const char* names[]={"gate","up","down"};
 if(R!=512||seed>1||rank>=3)return 10;
 string req457[2];
 unsigned begins[2];
 for(unsigned j=0;j<2;j++){
  auto key=getenv(j?"TP3_SHA_B":"TP3_SHA_A"),p=getenv(j?"TP3_POS_B":"TP3_POS_A");
  if(!key||strlen(key)!=64||strspn(key,"0123456789abcdef")!=64||!p||strlen(p)>6||strspn(p,"0123456789")!=strlen(p))return 220;
  req457[j]=string("../job453-")+key;
  begins[j]=atoi(p);
  if(begins[j]>=3072||begins[j]%512||(!seq&&begins[j]%1024))return 221;
 }
 if((begins[0]%1024)!=(begins[1]%1024))return 221;
 fprintf(stderr,"ROUTE1253 %u %u %u %u\n",frame1237,seq,begins[0],begins[1]);
 const unsigned max457=max(begins[0],begins[1])+R;
 const unsigned halfRows464=(begins[0]+begins[1]+2*R)/2;
 const unsigned fullRows464=2*halfRows464+256;
 const unsigned fullOffset464=begins[0]+R+128;
 const unsigned stride455=(begins[0]+R)/2;

 unsigned skip464[]={begins[0]%1024,begins[1]%1024};
 static std::map<std::pair<string,unsigned>,unsigned> pending773;
 bool half773[2]={};
 for(unsigned j=0;j<2;j++){
  half773[j]=skip464[j]&&!pending773.count({req457[j],begins[j]});
  if(half773[j])fprintf(stderr,"RESUME773 %u %u %u\n",seq,j,begins[j]);
 }
 unsigned real773[2];
 for(unsigned j=0;j<2;j++){
  auto f=fopen((req457[j]+".len521").c_str(),"rb");char extra;
  if(!f||fscanf(f,"%u %c",&real773[j],&extra)!=1||!real773[j]||real773[j]>R)return 220;
  fclose(f);
  fprintf(stderr,"FINAL773 %u %u %u %u\n",seq,j,begins[j],real773[j]);
 }
 auto pool=alloc<unsigned>(24*8192);
 PrefillExpertAssignmentsBuffers b{};
 b.counts=pool;b.begins=pool+16384;b.entry_rows=pool+32768;b.entry_slots=pool+49152;
 b.batch_expert=pool+65536;b.batch_begin=pool+81920;b.batch_count=pool+98304;b.batch_total=pool+114688;
 b.order=pool+131072;b.low_counts=pool+147456;
 b.sparse_expert=pool+163840;b.sparse_begin=pool+180224;b.sparse_total=pool+188416;b.sparse_max=0;
 PrefillGateUpView u{}; PrefillDownView d{};
 u.expert_stride_bytes=size_t(H)*local/32*17;d.expert_stride_bytes=size_t(I)*O/32*17;
 u.hidden=H;u.inter=local;d.width=I;d.outputs=O;
 u.row_bytes=H/32*17;d.row_bytes=I/32*17;
 u.act_sums=alloc<int>(N*local/32);u.limit=10.f;
 u.act_codes=alloc<int8_t>(N*local);u.act_deltas=alloc<float>(N*local/32);
 auto cc=alloc<int8_t>(N*I);auto dd=alloc<float>(N*I/32);
 d.codes=cc;d.deltas=dd;d.out=alloc<float>(N*O);
 setenv("TREE185","1",1);setenv("TREE205","1",1);
 unsigned mode=atoi(argv[4]);unsigned odd366=mode/100;mode%=100;if(odd366>1)return 3;bool shard=mode>=5&&rank<3;
 Packet327 parts[3],ys[3];auto packet=parts;
 for(unsigned q=0;q<3;q++){parts[q].resize((N+(shard?R:0))*864);ys[q].resize(4*R*(q==1?1280:1920));}
 if(rank!=3){
  OK(hipFree((void*)u.act_codes));OK(hipFree((void*)u.act_deltas));
  u.act_codes=(int8_t*)parts[rank].gpu;
  u.act_deltas=(float*)(parts[rank].gpu+N*local);
 }

 unsigned off=rank==1?1920:rank==2?3200:0;
 auto result=alloc<float>(R*H);
 CombineView comb{};
 comb.raw=d.out;comb.order=b.order;comb.low_counts=b.low_counts;
 comb.rows=R;comb.top_k=K;comb.hidden=O;comb.out=rank==3?result:(float*)ys[rank].gpu;
 OK(hipMemset(d.out,255,N*O*4));OK(hipDeviceSynchronize());
 auto drop393=[](auto& v){v.clear();v.shrink_to_fit();};
 int lfd[2]={-1,-1};
 auto connection=[&](int i,bool listenMode){
  int f=socket(AF_INET,SOCK_STREAM,0);if(f<0)exit(21);
  const char* nic=link_config::nic(rank, i);
  if(setsockopt(f,SOL_SOCKET,SO_BINDTODEVICE,nic,strlen(nic)+1))exit(22);
  sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_port=htons(53024+i);
  addr.sin_addr.s_addr=link_config::address(false, i);
  int on=1;setsockopt(f,SOL_SOCKET,SO_REUSEADDR,&on,sizeof(on));setsockopt(f,IPPROTO_TCP,TCP_NODELAY,&on,sizeof(on));
  if(listenMode){
   if(bind(f,(sockaddr*)&addr,sizeof(addr))||listen(f,1))exit(23);
   lfd[i]=f;
  }else{
   if(connect(f,(sockaddr*)&addr,sizeof(addr)))exit(24);
   fd[i]=f;
  }
 };
 if(!frame1237){
 if(rank==1)for(int i=0;i<2;i++)connection(i,true);
 puts("ready");fflush(stdout);if(getchar()!='g'||getchar()!='\n')return 5;
 if(rank==1)for(int i=0;i<2;i++){
  sockaddr_in peer{};socklen_t size=sizeof(peer);
  fd[i]=accept(lfd[i],(sockaddr*)&peer,&size);
  if(fd[i]<0||peer.sin_addr.s_addr!=link_config::address(true, i))exit(25);
  int on=1;setsockopt(fd[i],IPPROTO_TCP,TCP_NODELAY,&on,sizeof(on));close(lfd[i]);
 }else if(rank!=3)connection(rank/2,false);

 }
 bool loopback=false;
 vector<unsigned char> history[2];
 hipEvent_t ticks[256];int idx=0;int stage[256];
 for(auto& t:ticks)OK(hipEventCreate(&t));
 auto mark=[&](int k){if(idx>=256)exit(73);stage[idx]=k;OK(hipEventRecord(ticks[idx++],nullptr));};
 bool layer373=false, overlap377=false;
 auto selective1228=[&](){
  return mode==22 || (mode==20 && R==512 && rank<3 && real773[0]==R && real773[1]==R && !odd366 &&
    (!layer373 || consumer377==8 || consumer377==14));
 };
 const unsigned offsets773[]={0,192,320,512};
 auto narrow1226=[&](){
   return R==512 && rank<3 && mode==20 && splitIndex773 && consumer377>=24 && consumer377<=36 && consumer377%4==0
    && !(short773&&(real773[0]<=64||real773[1]<=64));
 };
 const auto spans367=warm_tp3::plan(1024,R,2);
 bool activation367=false,selective405=false;
 uint64_t sent367[2]={};
 auto io=[&](int i,int k,bool push){
  if(loopback)return;
  auto& b=packet[k];
  auto move=[&](size_t offset,size_t end){
   if(end>b.size()||offset>end)exit(96);
   if(push&&activation367)sent367[i]+=end-offset;
   while(offset<end){
    auto n=push?send(fd[i],b.data()+offset,end-offset,MSG_NOSIGNAL):recv(fd[i],b.data()+offset,end-offset,0);
    if(n<=0)exit(26);offset+=n;
   }
  };
  if(activation367&&narrow1226()){
   // Leaf to hub must cover both the hub and the opposite leaf.
   unsigned w=k==1?1280:1920;
   unsigned lo=k==2*i?(i?0:offsets773[1]):offsets773[2*i];
   unsigned hi=k==2*i?(i?offsets773[2]:R):offsets773[2*i+1];
   if(b.size()!=size_t(R)*w*41/8)exit(243);
   move(size_t(lo)*w*4,size_t(hi)*w*4);
   move(size_t(R)*w*4,b.size());
   return;
  }
  if(activation367&&consumer377==20){
   unsigned width=k==1?1280:1920,lo=0,hi=R;
   if(selective405){
    auto need=spans367[2*i];
    lo=need.query_first;hi=lo+need.query_rows;
    if(k==2*i){lo=i?0:spans367[1].query_first;hi=i?spans367[2].query_first:R;}
   }
   move(size_t(lo)*width*4,size_t(hi)*width*4);return;
  }
  if(activation367&&layer373&&(consumer377!=8&&consumer377!=14&&!(consumer377>=24&&consumer377%4==0))){move(0,R*(k==1?2:3)*720);return;}
  if(!activation367||!selective1228()){move(0,b.size());return;}
  unsigned width=k==1?1280:1920;
  bool up=k==2*i;
  auto need=spans367[2*i];
  unsigned lo=min(need.query_first,need.compress_first);
  unsigned hi=max(need.query_first+need.query_rows,need.compress_first+need.compress_rows);
  if(up){
   lo=i?0:spans367[1].compress_first;
   hi=i?spans367[1].query_first+spans367[1].query_rows:R;
  }
  move(size_t(lo)*width*4,size_t(hi)*width*4);
  move(size_t(R)*width*4,b.size());
 };
 auto exchange=[&](Packet327* src,bool stream773=false){packet=src;exchanges773++;
   if(rank==1){
    if(pipeline773&&stream773&&!activation367){
     if(!src[0].size()||src[0].size()!=src[2].size())exit(221);
     forward773(fd,src[0].data(),src[2].data(),src[0].size(),lane773(0),
                [&](int side){io(side,1,true);});
     relays773++;
     return;
    }
    Task773 tx0(lane773(0),[&]{io(0,1,true);});
    Task773 tx1(lane773(1),[&]{io(1,1,true);});
    if(stream773){
     auto relay=[&](int from,int k,Task773& first){
      auto& buf=src[k];
      size_t pos=0;
      size_t bytes773=activation367?size_t(R)*3*720:buf.size();
      if(bytes773>buf.size()||(activation367&&(k==1||consumer377==20)))exit(220);
      while(pos<bytes773){
       size_t end=min<size_t>(bytes773,pos+131072);
       for(int pass=0;pass<2;pass++){
        if(pass&&!pos)first.join();
        for(size_t off=pos;off<end;){
         auto n=pass?send(fd[1-from],buf.data()+off,end-off,MSG_NOSIGNAL):recv(fd[from],buf.data()+off,end-off,0);
         if(n<0&&errno==EINTR)continue;
         if(n<=0)exit(26);
         off+=n;
        }
       }
       pos=end;
      }
      if(first.joinable())first.join();
     };
     Task773 lhs(lane773(2),[&]{relay(0,0,tx1);});
     relay(1,2,tx0);lhs.join();
    }else{
    Task773 lhs(lane773(2),[&]{io(0,0,false);tx1.join();io(1,0,true);});
    io(1,2,false);tx0.join();io(0,2,true);lhs.join();
    }
   }else{
    Task773 tx(lane773(0),[&]{io(rank/2,rank,true);});
    io(rank/2,1,false);io(rank/2,2-rank,false);tx.join();
   }

 };

 Packet327 other[3],yo[3];
 auto v=u;
 auto co=comb;
 auto second=alloc<float>(R*H);

 if(rank!=3){
  for(unsigned q=0;q<3;q++){other[q].resize((N+(shard?R:0))*864);yo[q].resize(4*R*(q==1?1280:1920));}
  v.act_codes=(int8_t*)other[rank].gpu;
  v.act_deltas=(float*)(other[rank].gpu+N*local);
  co.out=(float*)yo[rank].gpu;
 }else{
  v.act_codes=alloc<int8_t>(N*I);v.act_deltas=alloc<float>(N*I/32);co.out=second;
 }


 auto makebuf=[](){auto pool=alloc<unsigned>(24*8192);
 PrefillExpertAssignmentsBuffers b{};
 b.counts=pool;b.begins=pool+16384;b.entry_rows=pool+32768;b.entry_slots=pool+49152;
 b.batch_expert=pool+65536;b.batch_begin=pool+81920;b.batch_count=pool+98304;b.batch_total=pool+114688;
 b.order=pool+131072;b.low_counts=pool+147456;
 b.sparse_expert=pool+163840;b.sparse_begin=pool+180224;b.sparse_total=pool+188416;b.sparse_max=0;

 return b;};
 auto b2=makebuf();
 SafetensorsCheckpoint ckpt("wm-fp8");
 struct Spec1241{string key,tensor;unsigned h,width,start,count;};
 static vector<Spec1241> order1241;
 if(frame1237 && order1241.size()!=307)return 186;
 size_t ix1241=0;
 double wait1241=0.0;
 static std::map<string,vector<unsigned char>> reference1249;
 size_t full1249=0,selected1249=0,verified1249=0;
 std::mutex counts1257;
 auto fetch1241=[&](const Spec1241& job,SafetensorsCheckpoint &source1257){
  if(!frame1237)return read_fp8_tensor(source1257,job.tensor,job.h,job.width);
  const size_t h=job.h,w=job.width,lo=job.start,n=job.count;
  if(!n||!w||h%32||w%32||lo%32||n%32||lo>h||n>h-lo)throw runtime_error("unaligned fp8 selection");
  const auto *weight=source1257.find(job.tensor+".weight");
  if(!weight)throw runtime_error("missing fp8 tensor");
  auto codes=*weight;
  const auto *scale=source1257.find(job.tensor+".scale");
  if(!scale)throw runtime_error("missing fp8 scale");
  auto scales=*scale;
  if(codes.dtype!="F8_E4M3"||scales.dtype!="F8_E8M0"||
     codes.shape!=vector<uint64_t>{h,w}||scales.shape!=vector<uint64_t>{h/32,w/32}||
     codes.bytes!=h*w||scales.bytes!=h*w/1024)throw runtime_error("fp8 source mismatch");
  auto select1249=[](auto &item,size_t pos,size_t len){
   if(pos>item.bytes||len>item.bytes-pos||item.offset>UINT64_MAX-pos)throw runtime_error("bounds");
   if(item.source.source){
    auto &range=item.source.range;
    if(range.offset!=item.offset||range.bytes!=item.bytes)throw runtime_error("source range");
    range.offset+=pos;range.bytes=len;
   }
   item.offset+=pos;item.bytes=len;
  };
  select1249(codes,lo*w,n*w);select1249(scales,lo*w/1024,n*w/1024);
  Fp8Tensor out;
  out.rows=n;out.width=w;out.bytes.resize(fp8_tensor_bytes(n,w));
  source1257.read(codes,out.bytes.data());source1257.read(scales,out.bytes.data()+n*w);
  auto bad=fp8_tensor_check(std::span<const uint8_t>(out.bytes.data(),n*w),std::span<const uint8_t>(out.bytes.data()+n*w,n*w/1024),n,w);
  if(!bad.empty())throw runtime_error(bad);
  vector<unsigned char> hash(32);
  if(!SHA256(out.bytes.data(),out.bytes.size(),hash.data())||hash!=reference1249.at(job.key))throw runtime_error("slice digest");
  std::lock_guard<std::mutex> locked1257(counts1257);
  full1249+=fp8_tensor_bytes(h,w);selected1249+=out.bytes.size();++verified1249;
  return out;
 };
 using Tensor1243=decltype(fetch1241(Spec1241{},ckpt));
 struct Queue1243{
  std::mutex mu;
  std::condition_variable changed;
  size_t taken=0,depth=0,peak=0,queued=0;
  bool stop=false;
  double loading=0;
  std::vector<std::promise<Tensor1243>> slots;
  std::thread loader[2];
  size_t next1257=0,reads1257[2]={};
  double seconds1257[2]={};
  ~Queue1243(){
   {std::lock_guard<std::mutex> l(mu);stop=true;}
   changed.notify_all();
   for(auto &t:loader)if(t.joinable())t.join();
  }
  Tensor1243 take(size_t i){
   auto v=slots.at(i).get_future().get();
   {std::lock_guard<std::mutex> l(mu);
    if(i!=taken||queued<v.bytes.size())throw std::logic_error("queue sequence");
    ++taken;queued-=v.bytes.size();}
   changed.notify_all();
   return v;
  }
 } queue1243;
 if(frame1237 && !seq){
  auto &q=queue1243;
  q.slots.resize(order1241.size());
  for(unsigned lane=0;lane<2;lane++){
   auto handle=std::make_unique<SafetensorsCheckpoint>("wm-fp8");
   q.loader[lane]=std::thread([&q,&fetch1241,lane,source=std::move(handle)]{
    for(;;){
     size_t i;
     {std::unique_lock<std::mutex> l(q.mu);
      q.changed.wait(l,[&]{return q.stop||q.next1257>=q.slots.size()||q.next1257<q.taken+3;});
      if(q.stop||q.next1257>=q.slots.size())return;
      i=q.next1257++;}
     try{
      auto start=chrono::steady_clock::now();
      auto item=fetch1241(order1241.at(i),*source);
      q.seconds1257[lane]+=chrono::duration<double>(chrono::steady_clock::now()-start).count();
      ++q.reads1257[lane];
      {std::lock_guard<std::mutex> l(q.mu);
       q.queued+=item.bytes.size();q.peak=max(q.peak,q.queued);
       q.depth=max(q.depth,i+1-q.taken);}
      q.slots[i].set_value(std::move(item));
     }catch(...){q.slots[i].set_exception(std::current_exception());return;}
    }
   });
  }
 }

 unsigned left=mode==11?2:3,right=mode>=10?2:3;
 unsigned fg=rank==1?left:rank==2?8-right:0,ng=rank==3?8:rank==1?8-left-right:rank==0?left:right;

 bool opt=mode>=6&&rank<3;
 size_t extra1271[4]={};
 size_t hits1271[6]={};
 size_t count1271=0;
 auto run352=[&](Q8A8View v,void*){
  if(!opt){enqueue_q8_0_a8(v,nullptr);return;}
  if(v.rows%32||v.count%16||v.first||v.x_stride%32)exit(50);
  ++count1271;
  unsigned w=v.row_width?v.row_width:v.width;
  unsigned id=1;
  if(!v.accumulate && v.rows==512 && v.count==v.out_stride && v.count%128==0){
   if(rank==0 && w==1280 && v.count==12288)id=5;
   if(rank==0 && w==4096 && v.count==3072)id=2;
   if(rank==0 && w==8192 && v.count==1920)id=2;
   if(rank==1 && w==1280 && v.count==12288)id=5;
   if(rank==1 && w==4096 && v.count==3072)id=5;
   if(rank==2 && w==1280 && v.count==8192)id=5;
   if(rank==2 && w==4096 && v.count==2048)id=0;
   if(rank==2 && w==8192 && v.count==1920)id=2;
  }
  if(v.count==v.out_stride && v.count%128==0 && rank==0 && w==5120 && v.count==2304 && !v.accumulate && (v.rows==256||v.rows==96||v.rows==64)){id=2;++extra1271[0];}
  if(v.count==v.out_stride && v.count%128==0 && rank==0 && w==8192 && v.count==1920 && v.accumulate && v.rows==512 && v.k_offset==4096){id=2;++extra1271[1];}
  if(v.count==v.out_stride && v.count%128==0 && rank==1 && w==5120 && v.count==2304 && !v.accumulate && (v.rows==256||v.rows==96||v.rows==64)){id=2;++extra1271[2];}
  if(v.count==v.out_stride && v.count%128==0 && rank==2 && w==5120 && v.count==2304 && !v.accumulate && (v.rows==256||v.rows==96||v.rows==64)){id=2;++extra1271[3];}
  ++hits1271[id];
  unsigned shift=id<3?0:id==3?1:id==4?2:w==1280?0:w==4096?1:2;
  unsigned rb=1U<<shift,ob=id<2?v.count/16:id<5?8:((v.count%512==0)?32:4);
  if(!ob||(v.count/16)%ob||(v.rows/32)%rb)exit(209);
  dim3 grid(ob*rb,v.rows/32/rb,(v.count/16)/ob);
  if(id==0){
  if(w==1280)packed773<8,1,1280><<<grid,256>>>(v,rb,ob,shift);
  else if(w==5120)packed773<8,1,5120><<<grid,256>>>(v,rb,ob,shift);
  else if(w==2304)packed773<8,1,2304><<<grid,256>>>(v,rb,ob,shift);
  else if(w==4096)packed773<8,1,4096><<<grid,256>>>(v,rb,ob,shift);
  else if(w==8192)packed773<8,1,8192><<<grid,256>>>(v,rb,ob,shift);
  else exit(51);
  }else{
  if(w==1280)packed1271<8,1,1280><<<grid,256>>>(v,rb,ob,shift);
  else if(w==5120)packed1271<8,1,5120><<<grid,256>>>(v,rb,ob,shift);
  else if(w==2304)packed1271<8,1,2304><<<grid,256>>>(v,rb,ob,shift);
  else if(w==4096)packed1271<8,1,4096><<<grid,256>>>(v,rb,ob,shift);
  else if(w==8192)packed1271<8,1,8192><<<grid,256>>>(v,rb,ob,shift);
  else exit(51);
  }
  OK(hipGetLastError());
  if(v.a8_codes)enqueue_quantize_a8(v.out,v.count,v.rows,v.a8_codes,v.a8_deltas,v.a8_sums,nullptr);
 };
 bool next369=false;
 auto proj=[&](string name,unsigned h,unsigned width,unsigned start,unsigned count,bool scratch=true){
  const string tensor773=layer373?string("layers.")+to_string(consumer377)+(name.size()==2?".ffn.shared_experts.":".attn.")+name:name=="index361"?"layers.2.attn.wq_a":(name[0]=='w'&&name.size()==2?(next369?"layers.2.ffn.shared_experts.":"layers.1.ffn.shared_experts."):"layers.2.attn.")+name;
  const auto key773=tensor773+":"+to_string(h)+":"+to_string(width)+":"+to_string(start)+":"+to_string(count);
  if(!opt)exit(247);
  if(auto it=projected773.find(key773);it!=projected773.end()){
   ++packedHits773;
   auto cached=it->second;
   if(scratch)cached.out=alloc<float>(R*count);
   return cached;
  }
  if(seq)exit(248);
  if(!frame1237)order1241.push_back({key773,tensor773,h,width,start,count});
  const auto &job1241=order1241.at(ix1241);
  if(job1241.key!=key773||job1241.tensor!=tensor773||job1241.h!=h||job1241.width!=width||job1241.start!=start||job1241.count!=count)exit(187);
  auto stamp1241=chrono::steady_clock::now();
  auto host=frame1237?queue1243.take(ix1241):fetch1241(job1241,ckpt);
  wait1241+=chrono::duration<double>(chrono::steady_clock::now()-stamp1241).count();
  ++ix1241;

  size_t size=size_t(count)*width,offset=size_t(start)*width;
  vector<unsigned char> buf;
  if(frame1237){
   if(host.bytes.size()!=size+size/1024)exit(193);
   buf=std::move(host.bytes);
  }else{
   buf.resize(size+size/1024);
   memcpy(buf.data(),host.bytes.data()+offset,size);
   memcpy(buf.data()+size,host.bytes.data()+size_t(h)*width+offset/1024,size/1024);
   vector<unsigned char> hash(32);
   if(!SHA256(buf.data(),buf.size(),hash.data())||!reference1249.emplace(key773,hash).second)exit(194);
  }
  auto ptr=gpu(buf);Q8A8View q{};q.weight=ptr;q.scales=ptr+size;q.packed=packed_native_fp8;
  q.width=q.x_stride=width;q.count=q.per_group=q.out_stride=count;q.rows=R;q.out=alloc<float>(R*count);
  if(opt){
   auto flags=alloc<unsigned char>(size/1024);auto planes=alloc<unsigned char>(size*3);auto bad=alloc<unsigned>(1);
   flags287<<<size/1024,256>>>(ptr,ptr+size,width,flags,bad);
   planes297<<<size/512,256>>>(ptr,width,planes,bad);
   unsigned status=1;OK(hipMemcpy(&status,bad,4,hipMemcpyDeviceToHost));
   if(status){fprintf(stderr,"pack failed %s %u\n",name.c_str(),status);exit(52);}
   q.scales=flags;q.weight=planes;OK(hipFree(ptr));
  }
  Q8A8View cached=q;cached.out=nullptr;
  if(!projected773.emplace(key773,cached).second)exit(249);
  if(!retained773.insert((void*)q.weight).second||!retained773.insert((void*)q.scales).second)exit(250);
  packedBytes773+=3*size+size/1024;
  return q;
 };

 unsigned locI=shard?768:2304,istart=shard?rank*768:0;
 auto sg=proj("w1",I,H,istart,locI),su=proj("w3",I,H,istart,locI),sd=proj("w2",H,I,off,O);
 auto sc=alloc<int8_t>(2*R*I);auto sl=alloc<float>(2*R*I/32);auto ss=alloc<int>(R*I/32);
 unsigned char* input369[2]={};
 unsetenv("ALT310");bool alt383=false;
 auto gate=[&](auto& view,auto& buf,auto& cv,int z){mark(0);
  if(next369){
   auto base=input369[z];
   view.codes=(int8_t*)(base+96*R);
   view.deltas=(float*)(base+R*(96+H));
   auto ids369=(unsigned*)(base+R*(96+5760));
   cv.weights=(float*)(ids369+R*6);
   enqueue_build_prefill_expert_assignments(ids369,R,K,384,(consumer377>=16?160:192),16,buf,nullptr,0,384);
   view.routes=prefill_expert_assignments_view(buf,R,K,384,16);
   cv.order=buf.order;cv.low_counts=buf.low_counts;
  }else exit(127);
 if(alt383)setenv("ALT310","1",1);
 enqueue_prefill_gate_up(fmt,view,nullptr);
 if(alt383)unsetenv("ALT310");
 sg.codes=su.codes=view.codes;sg.deltas=su.deltas=view.deltas;
 run352(sg,nullptr);run352(su,nullptr);
 int j=&view==&u?0:1;
 auto addr=shard?(j?other:parts)[rank].gpu+N*864:nullptr;
 enqueue_swiglu_a8(sg.out,su.out,R,locI,10.f,shard?(int8_t*)addr:sc+j*R*I,shard?(float*)(addr+R*locI):sl+j*R*I/32,ss,nullptr);
 mark(0);};
 auto down=[&](auto& view,Packet327* p,auto& cv){
  if(rank==3){d.codes=view.act_codes;d.deltas=view.act_deltas;}
  else{
   cat331<<<N,128>>>((uint4*)p[0].gpu,(uint4*)p[1].gpu,(uint4*)p[2].gpu,(uint4*)cc,48,48,48);
   cat331<<<N,32>>>((uint4*)(p[0].gpu+N*768),(uint4*)(p[1].gpu+N*768),(uint4*)(p[2].gpu+N*768),(uint4*)dd,6,6,6);
  }
  d.routes=view.routes;enqueue_prefill_down(fmt,d,nullptr);
 int j=&view==&u?0:1;
 auto sx=sc+j*R*I;auto ds=sl+j*R*I/32;
 if(shard){
  auto a=p[0].gpu+N*864;auto b=p[1].gpu+N*864;auto c=p[2].gpu+N*864;
  cat331<<<R,128>>>((uint4*)a,(uint4*)b,(uint4*)c,(uint4*)sx,48,48,48);
  cat331<<<R,32>>>((uint4*)(a+R*768),(uint4*)(b+R*768),(uint4*)(c+R*768),(uint4*)ds,6,6,6);
 }
 sd.codes=sx;sd.deltas=ds;run352(sd,nullptr);
 cv.shared=sd.out;enqueue_combine(cv,nullptr);
 };


 bool split=rank<3&&mode>=2;
 unsigned D=split?(rank==1?1280:1920):H,S=split?(rank==0?0:rank==1?1920:3200):0;
 auto sub=alloc<float>(R*H);auto w=alloc<float>(D);
 vector<HcMix> em(2*R);

 trace1220("init");
 const bool fast1342=seq!=0;
 vector<unsigned> token408(2*R);
 std::unique_ptr<float[]> stream408(new float[8*R*D]);
 {
  Packet327 chunks445[3];packet=chunks445;
  const unsigned widths[]={1920,1280,1920},offset[]={0,1920,3200};
  const size_t meta=2*R*(4+96);
  if(split)for(unsigned k=1;k<=2;k++)chunks445[k].resize(meta+8*R*widths[k]*4);
  if(rank==0||rank==3){
   auto begin1342=chrono::steady_clock::now();
   struct Slice1342 {
    void *base=MAP_FAILED;
    size_t length=0;
    ~Slice1342(){if(base!=MAP_FAILED&&munmap(base,length)!=0)abort();}
   } maps1342[2];
   const unsigned char* src1342[2]={};
   std::unique_ptr<float[]> rows(fast1342?nullptr:new float[H*8*R]);
   for(unsigned j=0;j<2;j++){
    unsigned off=begins[j];
    FILE* f=fopen((req457[j]+".coldrows").c_str(),"rb");
    if(!f||fseeko(f,0,SEEK_END))return 141;
    const auto bytes1254=ftello(f);
    const auto width1254=4+16*H+96;
    if(bytes1254<=0||bytes1254%width1254)return 141;
    const auto span=bytes1254/width1254;
    if(span>262144||span%R||off+R>span)return 141;
    if(fseeko(f,4*off,SEEK_SET)||fread(token408.data()+j*R,4,R,f)!=R||
       (!fast1342&&(fseeko(f,span*4+off*4*H*4,SEEK_SET)||fread(rows.get()+j*4*R*H,4,4*R*H,f)!=4*R*H))||
       fseeko(f,span*(4+16*H)+off*96,SEEK_SET)||fread(em.data()+j*R,96,R,f)!=R)return 141;
    if(fast1342){
     const auto page=sysconf(_SC_PAGESIZE);
     if(page<=0)return 141;
     const size_t pos=size_t(span)*4+size_t(off)*16*H,pad=pos%page;
     auto& m=maps1342[j];
     m.length=pad+size_t(R)*16*H;
     if(pos-pad+m.length>size_t(bytes1254))return 141;
     m.base=mmap(nullptr,m.length,PROT_READ,MAP_PRIVATE,fileno(f),pos-pad);
     const size_t pages=(m.length+page-1)/page;
     vector<unsigned char> resident(pages);
     size_t hits=0;
     if(m.base!=MAP_FAILED && mincore(m.base,m.length,resident.data())==0)
      for(auto v:resident)hits+=v&1;
     fprintf(stderr,"RAM1342 %u %u %zu %zu\n",frame1237,j,hits,pages);
     if(hits==pages)src1342[j]=static_cast<const unsigned char*>(m.base)+pad;
     else{
      if(!rows)rows.reset(new float[H*8*R]);
      auto dst=rows.get()+j*4*R*H;
      if(fseeko(f,pos,SEEK_SET)||fread(dst,4,4*R*H,f)!=4*R*H)return 141;
      src1342[j]=reinterpret_cast<const unsigned char*>(dst);
     }
    }else src1342[j]=reinterpret_cast<const unsigned char*>(rows.get()+j*4*R*H);
    fclose(f);
   }
   auto row1342=[&](unsigned i){return src1342[i/(4*R)]+size_t(i%(4*R))*H*4;};
   auto pack1221=[&](unsigned k){
    auto p=chunks445[k].cpu;
    memcpy(p,token408.data(),2*R*4);memcpy(p+2*R*4,em.data(),2*R*96);
    for(unsigned i=0;i<8*R;i++)memcpy(p+meta+i*widths[k]*4,row1342(i)+4*offset[k],widths[k]*4);
   };
   thread tx1221;
   if(split){
    pack1221(2);
    tx1221=thread([&]{io(0,2,true);});
    pack1221(1);
   }
   for(unsigned i=0;i<8*R;i++)memcpy(stream408.get()+i*D,row1342(i),D*4);
   fprintf(stderr,"READ1342 %u %u %.6f\n",frame1237,unsigned(fast1342),chrono::duration<double,milli>(chrono::steady_clock::now()-begin1342).count());
   if(split){tx1221.join();io(0,1,true);}
  }else{
   if(rank==1){
    io(0,2,false);
    thread relay1221([&]{io(1,2,true);});
    io(0,1,false);
    relay1221.join();
   }else io(1,2,false);
   auto p=chunks445[rank].cpu;
   memcpy(token408.data(),p,2*R*4);memcpy(em.data(),p+2*R*4,2*R*96);
   memcpy(stream408.get(),p+meta,8*R*D*4);
  }
  packet=parts;
 }
 trace1220("front");
 auto ex=gpu(em);
 FILE* file343=open1222("../expert335/site363_343","rb");if(!file343)return 41;
 auto get343=[&](auto& y){if(fread(y.data(),sizeof(y[0]),y.size(),file343)!=y.size())exit(42);};
 vector<uint16_t> fns(96*H),fn;vector<float> base(24),scale(3),norm(H),qn(1280),kn(512);
 get343(fns);get343(base);get343(scale);get343(norm);get343(qn);get343(kn);
 if(fgetc(file343)!=EOF)return 43;fclose(file343);
 for(int k=0;k<96;k++)fn.insert(fn.end(),fns.begin()+k*H+S,fns.begin()+k*H+S+D);
 OK(hipMemcpy(w,norm.data()+S,D*4,hipMemcpyHostToDevice));
 HcMixView mix{};
 auto st=alloc<float>(4*R*D);
 mix.stream=st;mix.fn=gpu(fn);mix.base=gpu(base);mix.scale=gpu(scale);
 auto qa=proj("wq_a",1280,H,0,1280),kv=proj("wkv",512,H,0,512),qb=proj("wq_b",32768,1280,fg*4096,ng*4096);
 NormView qnorm{};qnorm.x=qnorm.out=qa.out;qnorm.weight=gpu(qn);qnorm.rows=R;
 qnorm.x_stride=qnorm.n=qnorm.out_stride=qnorm.a8_stride=1280;
 qnorm.codes=alloc<int8_t>(R*1280);qnorm.deltas=alloc<float>(R*40);qnorm.sums=alloc<int>(R*40);
 qb.codes=qnorm.codes;qb.deltas=qnorm.deltas;auto kweight=gpu(kn);
 mix.rows=R;mix.hidden=D;mix.out=alloc<HcMix>(R);mix.partial=alloc<float>(R*800);
 NormView nv{};nv.rows=R;nv.n=D;nv.hc_stream=st;nv.mixes=ex;nv.weight=w;
 nv.a8_stride=nv.out_stride=D;nv.out=alloc<float>(R*D);nv.sums=alloc<int>(R*D/32);
 auto codes=alloc<int8_t>(R*H);auto deltas=alloc<float>(R*H/32);nv.codes=codes;nv.deltas=deltas;
 auto totalSums=split?alloc<int>(R*H/32):nv.sums;auto squares=alloc<float>(R*8);

 Packet327 xp[2][3],mp[2][3],ap[2][3];
 auto st2=alloc<float>(4*R*D);
 OK(hipMemcpy(st,stream408.get(),4*R*D*4,hipMemcpyHostToDevice));
 OK(hipMemcpy(st2,stream408.get()+4*R*D,4*R*D*4,hipMemcpyHostToDevice));
 stream408.reset();

 auto first=alloc<int8_t>(R*H);auto firstd=alloc<float>(R*H/32);
 for(int j=0;j<2;j++)for(int k=0;k<3;k++){
  unsigned n=k==1?2:3;
  if(split){mp[j][k].resize(R*n*101*4);ap[j][k].resize(R*n*(640*4+720));ap[j][k].n=R*n*(640*4+(selective1228()?720:0));}
  else if(rank<3)xp[j][k].resize(R*n*640*4);
 }
 unsigned compact1217=0;
 auto transfer=[&](Packet327* p){
  if(rank<3 && (p==mp[0]||p==mp[1])){
   packet=p;activation367=false;exchanges773++;
   if(rank==1){thread left([&]{io(0,0,false);});io(1,2,false);left.join();}
   else io(rank/2,rank,true);
   OK(hipDeviceSynchronize());return;
  }
if(rank<3){activation367=(p==ap[0]||p==ap[1]);bool stream773=activation367&&layer373&&consumer377!=8&&consumer377!=14&&consumer377!=20&&!(consumer377>=24&&consumer377%4==0)&&fast1338;if(stream773)++runs1338;
  exchange(p,stream773);activation367=false;}OK(hipDeviceSynchronize());};
 auto prep=[&](int j,auto& view,Packet327* packet,auto& cv){mark(1);
  auto st=j?st2:mix.stream;
  nv.hc_stream=st;nv.mixes=ex+j*R;
   hipLaunchKernelGGL((hcc::mix_partial_kernel<hc_spec>),dim3(4*D/640,(R+hcc::mix_tile-1)/hcc::mix_tile),dim3(800),0,0,st,mix.fn,D,R,4*D/640,(float*)mp[j][rank].gpu);
   partial340<<<R,D/20>>>(nv,(float*)mp[j][rank].gpu+R*(D/640)*100);
mark(1);
 };
 auto mixLast=mix.out;auto mixFirst=alloc<HcMix>(R);
 auto emit=[&](int j){mark(2);if(!layer373)nv.mixes=ex+j*R;
  mix.out=j?mixLast:mixFirst;
  nv.hc_stream=j?st2:st;
  if(mode==20)for(auto& buf:ap[j])buf.n=(selective1228()||narrow1226())?buf.cap773:buf.cap773*32/41;
  nv.out=(float*)ap[j][rank].gpu;nv.codes=(selective1228()||narrow1226())?(int8_t*)(ap[j][rank].gpu+R*D*4):nullptr;
  nv.deltas=(selective1228()||narrow1226())?(float*)(ap[j][rank].gpu+R*D*5):nullptr;
   if(consumer377==20){nv.codes=nullptr;nv.deltas=nullptr;}else if(layer373&&(consumer377!=8&&consumer377!=14&&!(consumer377>=24&&consumer377%4==0))){nv.out=nullptr;nv.codes=(int8_t*)ap[j][rank].gpu;nv.deltas=(float*)(ap[j][rank].gpu+R*D);}
   static_assert(sizeof(HcMix)==96);
   auto& reply1217=mp[j][1];
   constexpr size_t stride1217=sizeof(HcMix)+8*sizeof(float);
   float* squares1218=squares;
   if(rank<3){
    auto ptr=reinterpret_cast<HcMix*>(reply1217.gpu);
    mix.out=ptr;
    if(j)mixLast=ptr;else mixFirst=ptr;
    squares1218=reinterpret_cast<float*>(reply1217.gpu+R*sizeof(HcMix));
   }
   if(rank==1||rank==3){
   cat340<<<R*100,32>>>((float*)mp[j][0].gpu,(float*)mp[j][1].gpu,(float*)mp[j][2].gpu,mix.partial,1);
   hipLaunchKernelGGL((mix419),dim3(R),dim3(32),0,0,mix.partial,mix.base,mix.scale,H*4,32,mix.iters,mix.hc_eps,mix.norm_eps,mix.out);


   cat340<<<R,32>>>((float*)mp[j][0].gpu+R*300,(float*)mp[j][1].gpu+R*200,(float*)mp[j][2].gpu+R*300,squares1218,1);

   }
   if(rank<3){
    const auto full=reply1217.n;
    if(full!=R*202*4||packet!=mp[j])exit(241);
    reply1217.n=R*stride1217;
    if(rank==1){
     OK(hipDeviceSynchronize());
     thread left([&]{io(0,1,true);});io(1,1,true);left.join();
    }else{
     io(rank/2,1,false);
    }
    reply1217.n=full;
    compact1217++;
   }
   emit340<<<R,D/20>>>(nv,squares1218);
mark(2);
 };

 file343=open1222("../expert335/site363_344","rb");if(!file343)return 44;
 vector<float> sink(64),cn(512),ikn(128);vector<uint16_t> ik(512*128);
 get343(sink);get343(cn);get343(ik);get343(ikn);
 if(fgetc(file343)!=EOF)return 45;fclose(file343);
 unsigned T=2*R,cap=T+128,heads=ng*8,hw=heads*512;
 vector<uint64_t> positions(2*T);vector<attn::RopeRow> rot(2*T);
 vector<unsigned> indices(T*512),counts(T);
 vector<uint8_t> compressed(halfRows464*288),indexCache(halfRows464*68);
 if(odd366)return 145;
 for(unsigned t=0;t<T;t++){
  positions[T+t]=begins[t/R]+t%R;rot[T+t]=attn::rope_row(attn::RopeKind::compressed,begins[t/R]+t%R);
  counts[t]=min((begins[t/R]+t%R+1)/2,512u);
 }
 fill(indices.begin(),indices.end(),~0u);
 auto ck=gpu(compressed);auto ir=gpu(indices);auto count=gpu(counts);auto pos=gpu(positions);auto rp=gpu(rot);auto sinks=gpu(sink);
 auto ring=alloc<uint8_t>(2*cap*528);


 static unsigned char* prefix773=nullptr;
 static vector<unsigned> tokens773;
 static struct stat identity773{};
 constexpr size_t size773=236467200;
 size_t cursors773[2]={};
 double read773=0;
 FILE* disks[2];vector<unsigned> prev441(2*max457);
 for(unsigned j=0;j<2;j++){
  disks[j]=nullptr;
  if(!begins[j])continue;
  string path=!seq ? req457[j]+".resume1254."+to_string(begins[j])+"."+to_string(rank) :
   req457[j]+".partial773."+to_string(frame1237-1)+"."+to_string(begins[j])+"."+to_string(rank);
  disks[j]=fopen(path.c_str(),"rb");
  if(!disks[j])return 158;
  if(sharedPrefix773){
   auto start=chrono::steady_clock::now();
   struct stat st{};
   if(!half773[j]||begins[j]!=261632||fstat(fileno(disks[j]),&st)||st.st_size!=size773)return 158;
   if(!prefix773){
    vector<unsigned char> data(size773);
    if(fread(data.data(),1,size773,disks[j])!=size773)return 158;
    unsigned char hash[32],want[]={15,76,77,22,252,85,59,242,202,9,233,121,236,89,37,185,50,205,6,232,62,184,81,135,235,176,72,83,94,45,231,86};
    SHA256(data.data(),size773,hash);
    if(memcmp(hash,want,32))return 158;
    tokens773.resize(begins[j]);memcpy(tokens773.data(),data.data(),4*begins[j]);
    prefix773=alloc<unsigned char>(size773);
    if(!retained773.insert(prefix773).second)return 158;
    OK(hipMemcpy(prefix773,data.data(),size773,hipMemcpyHostToDevice));
    identity773=st;
   }
   if(st.st_dev!=identity773.st_dev||st.st_ino!=identity773.st_ino||
      st.st_ctim.tv_sec!=identity773.st_ctim.tv_sec||st.st_ctim.tv_nsec!=identity773.st_ctim.tv_nsec)return 158;
   memcpy(prev441.data()+j*max457,tokens773.data(),4*begins[j]);
   cursors773[j]=4*begins[j];
   read773+=chrono::duration<double>(chrono::steady_clock::now()-start).count();
  }else if(fread(prev441.data()+j*max457,4,begins[j],disks[j])!=begins[j])return 158;
 }
 auto start1223=[&](){return std::async(split?std::launch::async:std::launch::deferred,[&](){
   using namespace strix::deepseek41;
   const char* path="../target1214.partial";
   auto mdl=validate_target(strix::deepseek41::read_file(path));
   EngramHasher hasher(mdl.engram);
   if(hasher.layers()!=2||hasher.columns()!=24||mdl.engram.layer_ids.at(1)!=14)exit(186);
   vector<uint64_t> indices(48);
   FILE* file=fopen(path,"rb");if(!file)exit(187);
   auto read=[&](uint64_t offset,void* dst,size_t size){
    if(fseeko(file,offset,SEEK_SET)||fread(dst,1,size,file)!=size)exit(188);
   };
   vector<float> q,k;vector<uint8_t> packed773;
   if(!seq){
   q.resize(4*H);k.resize(4*H);
   read(62475599872ULL,q.data(),16*H);read(62475681792ULL,k.data(),16*H);
   vector<uint16_t> weight(6144*5*D);
   for(unsigned j=0;j<5;j++)read(62475763712ULL+(j*H+S)*12288ULL,weight.data()+j*D*6144,2*D*6144);
   for(unsigned j=0;j<4;j++)for(unsigned i=0;i<D;i++){q[j*D+i]=q[j*H+S+i];k[j*D+i]=k[j*H+S+i];}
   q.resize(4*D);k.resize(4*D);
   auto packed=pack_f16_as_f8(weight,6144);if(!packed)exit(189);

   packed773=move(*packed);
   }
   vector<uint8_t> bytes(2*R*24*264);
   vector<pair<uint64_t,unsigned>> requests;
   requests.reserve(2*R*24);
   if(!rank)for(unsigned t=0;t<2*R;t++){
    if(!(t%R)){hasher.reset();for(unsigned p=0;p<begins[t/R];p++)hasher.push(prev441[(t/R)*max457+p],indices);}
    hasher.push(token408[t],indices);
    for(unsigned c=0;c<24;c++){
     auto id=indices[24+c];if(id>=384016682)exit(190);
     requests.emplace_back(id,t*24+c);
    }
   }
   if(!rank){
    auto ts=chrono::steady_clock::now();
    sort(requests.begin(),requests.end());
    vector<unsigned> groups;
    for(unsigned i=0;i<requests.size();i++)
     if(!i||requests[i].first!=requests[i-1].first)groups.push_back(i);
    groups.push_back(requests.size());
    int fd=fileno(file);
    atomic<unsigned> cursor{0};
    auto reader=[&](){
     for(;;){
      unsigned start=cursor.fetch_add(16,memory_order_relaxed);
      if(start>=groups.size()-1)break;
      for(unsigned g=start;g<start+16&&g+1<groups.size();g++){
       unsigned i=groups[g];
       uint64_t id=requests[i].first;
       auto dst=bytes.data()+requests[i].second*264;
       unsigned done=0;
       while(done<264){
        auto n=pread(fd,dst+done,264-done,264333279232ULL+id*264+done);
        if(n<0&&errno==EINTR)continue;
        if(n<=0)exit(188);
        done+=n;
       }
       for(unsigned k=i+1;k<groups[g+1];k++)memcpy(bytes.data()+requests[k].second*264,dst,264);
      }
     }
    };
    vector<thread> threads;
    const int readers1346=seq?16:8;
    for(int i=1;i<readers1346;i++)threads.emplace_back(reader);
    reader();
    for(auto& t:threads)t.join();
    fprintf(stderr,"READERS1346 %u %zu\n",frame1237,threads.size()+1);
    fprintf(stderr,"ROWS773 %u %zu %zu %.3f\n",seq,requests.size(),groups.size()-1,chrono::duration<double,milli>(chrono::steady_clock::now()-ts).count());
   }
   fclose(file);
   return make_tuple(move(bytes),move(packed773),move(q),move(k));
 });};
 decltype(start1223()) fetch435;
 if(seq)fetch435=start1223();
 auto restore413=[&](unsigned j,void* dev,size_t n){
  auto start=chrono::steady_clock::now();
  if(sharedPrefix773){
   if(n>size773-cursors773[j])exit(159);
   OK(hipMemcpy(dev,prefix773+cursors773[j],n,hipMemcpyDeviceToDevice));
   cursors773[j]+=n;
  }else{
   vector<unsigned char> data(n);
   if(fread(data.data(),1,n,disks[j])!=n)exit(159);
   OK(hipMemcpy(dev,data.data(),n,hipMemcpyHostToDevice));
  }
  read773+=chrono::duration<double>(chrono::steady_clock::now()-start).count();
 };
 auto window413=[&](){
  if(cap!=1152||T!=1024)exit(160);
  OK(hipMemset(ring,0,2*cap*528));
  for(unsigned j=0;j<2;j++)if(begins[j])restore413(j,ring+(j*cap+(begins[j]-128)%cap)*528,128*528);
 };
 unsigned lane457=stride455;
 auto history413=[&](unsigned char* kv413,unsigned char* ix413,unsigned ratio){
  for(unsigned j=0;j<2;j++){
   unsigned n=begins[j]/ratio;if(!n)continue;
   restore413(j,kv413+j*lane457*288,n*288);restore413(j,ix413+j*lane457*68,n*68);
  }
 };
 window413();
 rp+=T;pos+=T;
 constexpr unsigned tile=64;
 auto partial=alloc<float>(tile*heads*10*514);
 auto att=alloc<float>(R*hw);auto oc=alloc<int8_t>(R*hw);auto od=alloc<float>(R*hw/32);auto os=alloc<int>(R*hw/32);
 auto oa=proj("wo_a",8192,4096,fg*1024,ng*1024);
 oa.x_stride=hw;oa.per_group=1024;oa.codes=oc;oa.deltas=od;
 oa.a8_codes=alloc<int8_t>(2*R*ng*1024);oa.a8_deltas=alloc<float>(2*R*ng*32);oa.a8_sums=alloc<int>(R*ng*32);


 Packet327 pa[2][3];
 auto localc=oa.a8_codes;auto locald=oa.a8_deltas;
 if(rank<3)for(int j=0;j<2;j++)for(int k=0;k<3;k++)pa[j][k].resize(R*(k==1?8-left-right:k==0?left:right)*1152);
 auto setbuf=[&](int j){
  if(rank==3){
   oa.a8_codes=localc+j*R*8192;oa.a8_deltas=locald+j*R*256;
  }else{
   oa.a8_codes=(int8_t*)pa[j][rank].gpu;oa.a8_deltas=(float*)(pa[j][rank].gpu+R*ng*1024);
  }
 };
 unsigned wo=mode>=3?D:H,offsetB=mode>=3?S:0;
 auto obFirst=alloc<float>(R*wo);
 auto z=proj("wo_b",5120,8192,offsetB,wo);
 z.width=4096;z.row_width=8192;
 auto halfc=alloc<int8_t>(R*8192);auto halfd=alloc<float>(R*256);
 auto upper=alloc<float>(R*5120);
 auto startHalf=[&](unsigned half,bool first){mark(3);
  unsigned leaf=half*2;
  auto c0=halfc+half*R*4096;auto d0=halfd+half*R*128;
  gather327<<<R,256>>>((const uint4*)packet[leaf].gpu,(const uint4*)packet[1].gpu,(uint4*)c0,(uint4*)d0,R,half,left,right);
  OK(hipGetLastError());
  auto u=z;u.x_stride=4096;u.codes=c0;u.deltas=d0;u.k_offset=half*4096;
  u.accumulate=!first && rank!=2;
  if(rank==2 && half==1)u.out=upper;
  run352(u,nullptr);mark(3);
 };

 auto obLast=z.out;
 Packet327 bundle[3],reply[3],extra[3];
 bool trim773=true;
 size_t trimBytes773[2]={};
 auto move353=[&](Packet327* packet,int i,int k,bool push){
  if(loopback)return;
  auto &b=packet[k];
  auto range=[&](size_t offset,size_t end){
   if(offset>end||end>b.size())exit(96);
   while(offset<end){
    auto n=push?send(fd[i],b.data()+offset,end-offset,MSG_NOSIGNAL):recv(fd[i],b.data()+offset,end-offset,0);
    if(n<=0)exit(26);offset+=n;
   }
  };
  if(trim773&&(packet==bundle||packet==extra)){
   const unsigned live=real773[packet==extra];
   if(live<R){
    size_t stride=1920*4,sub=300*4,base=R*stride;
    if(k==1||b.size()!=R*(stride+sub))exit(96);
    range(0,live*stride);
    range(base,base+live*sub);
    if(push)trimBytes773[i]+=(R-live)*(stride+sub);
    else{
     memset(b.data()+live*stride,0,(R-live)*stride);
     memset(b.data()+base+live*sub,0,(R-live)*sub);
    }
    return;
   }
  }
  range(0,b.size());
 };
 auto projectOut=[&](int j){
  bool piggy=overlap377&&j==1;
  thread read0,read2;
  z.out=j?obLast:obFirst;setbuf(j);
  if(rank==3){
   z.codes=oa.a8_codes;z.deltas=oa.a8_deltas;z.k_offset=0;z.accumulate=false;run352(z,nullptr);
   z.codes+=4096;z.deltas+=128;z.k_offset=4096;z.accumulate=true;run352(z,nullptr);
  }else{
   packet=pa[j];
   if(rank==1){
    thread tx0([&]{io(0,1,true);});
    thread tx1([&]{io(1,1,true);});
    thread rhs([&]{io(1,2,false);if(piggy)read2=thread([&]{move353(bundle,1,2,false);});tx0.join();io(0,2,true);});
    io(0,0,false);if(piggy)read0=thread([&]{move353(bundle,0,0,false);});tx1.join();
    thread forward([&]{io(1,0,true);});
    startHalf(0,true);rhs.join();forward.join();
   }else{
    thread tx([&]{io(rank/2,rank,true);if(piggy)move353(bundle,rank/2,rank,true);});
    io(rank/2,1,false);
    thread incoming([&]{io(rank/2,2-rank,false);});
    startHalf(rank/2,true);tx.join();incoming.join();
   }
  }

  if(rank!=3){
   startHalf(rank==2?0:1,false);
   if(rank==1&&piggy){read0.join();read2.join();}
   if(rank==2)join326<<<(R*wo+255)/256,256>>>(z.out,upper,R*wo);
  }
 };
 if(mode>=9)setenv("WM_HEADS355","1",1);
 setenv("STRIX_DS41_PREFILL_SLABS","1",1);
 setenv("WM_BIG_PROMPT","1",1);
 file343=open1222("../expert335/site361","rb");if(!file343)return 92;
 vector<float> n361(H),nq361(1280),raw361(T*H);
 vector<uint16_t> qw361(4096*1280),ww361(32*H);
 get343(n361);get343(nq361);get343(qw361);get343(ww361);
 if(fgetc(file343)!=EOF)return 93;fclose(file343);
 file343=open1222("../expert335/site363_361","rb");if(!file343)return 94;
 vector<uint16_t> cw363(512*H),gw363(512*H);get343(cw363);get343(gw363);fclose(file343);
 vector<attn::RopeRow> groups363(T);for(unsigned t=0;t<T;t++)groups363[t]=rot[T+t-((positions[T+t])&1U)];
 auto gr363=gpu(groups363);
 F16RowsView cu363{},cg363{};
 cu363.weight=gpu(cw363);cu363.width=cu363.x_stride=H;cu363.rows=R;cu363.count=cu363.out_stride=512;
 cu363.out=alloc<float>(R*512);cg363=cu363;cg363.weight=gpu(gw363);cg363.out=alloc<float>(R*512);
 attn::hip::CompressView cv363{};
 cv363.rows=R;cv363.ratio=2;cv363.kv=cu363.out;cv363.score=cg363.out;cv363.norm=gpu(cn);
 cv363.wk=gpu(ik);cv363.knorm=gpu(ikn);
 vector<float> prior365(1024);
 auto prev365=gpu(prior365);auto prevScratch365=alloc<float>(1024);
 cv363.state_in=prev365;cv363.state_out=alloc<float>(1024);
 cv363.state_valid_in=gpu(vector<unsigned>{odd366});cv363.state_valid_out=alloc<unsigned>(1);
 auto iq359=alloc<float>(T*4096);auto iw359=alloc<float>(T*32);auto ic359=gpu(indexCache);history413(ck,ic359,2);
 F16RowsView qv361{},wv361{};
 qv361.weight=gpu(qw361);qv361.width=qv361.x_stride=1280;qv361.count=qv361.out_stride=4096;
 wv361.weight=gpu(ww361);wv361.width=wv361.x_stride=H;wv361.count=wv361.out_stride=32;
 constexpr unsigned block359=64;const unsigned C359=max457/2;
 auto score359=alloc<float>(block359*C359);auto key359=alloc<unsigned>(block359*C359);
 auto prep359=alloc<uint8_t>(block359*attn::hip::kIdxPrepBytes);
 Packet327 indices359[3];
 const unsigned pos366=positions[T];
 const auto initial=warm_tp3::plan(pos366,R,2);
 unsigned n359=initial[0].query_rows;
 unsigned offsets359[]={0,n359,initial[2].query_first,R};
 bool share359=mode>=14&&rank<3;
 if(share359)for(int k=0;k<3;k++)indices359[k].resize((offsets359[k+1]-offsets359[k])*512*4);
 auto insert362=[&](unsigned j,unsigned i){
   unsigned t=(j*R)%T+i;
   attn::hip::WindowView win{kv.out+i*512,kweight,rp+t,pos+t,tile,cap,ring+j*cap*528};
   attn::hip::enqueue_window_write(win,nullptr);
 };
 hipEvent_t ready362;OK(hipEventCreateWithFlags(&ready362,hipEventDisableTiming));
 Packet327 cp364[3];unsigned char pendingRow773[2][4096];unsigned carries773[2]={};
 bool csplit=mode>=20;
 if(csplit)for(unsigned k=0;k<3;k++)cp364[k].resize(initial[k].packet_bytes()+4096);
 unsigned chunk394=64;bool overlap398=false;
 const bool useNatural773=true;
 unsigned bypass773=0;
 auto naturalRows773=[&](unsigned j,unsigned ratio){
  if(!useNatural773||(begins[j]+R)/ratio>512)return false;
  natural773<<<R,512>>>(ir+j*R*512,count+j*R,begins[j],ratio);
  ++bypass773;
  return true;
 };
 auto search359=[&](unsigned j){
  unsigned base=(j*R)%T;
  unsigned lo=share359?offsets359[rank]:0,hi=share359?offsets359[rank+1]:R;
  unsigned first361=mode==17?0:lo,last361=mode==17?R:hi;
  auto xf=split?sub:nv.out;
  auto spans=warm_tp3::plan(begins[j],R,2);
  auto own=spans[rank%3];
  unsigned cfirst=csplit?own.compress_first:0,clen=csplit?own.slots*2:R;
  cv363.state_in=prev365;
  unsigned end365=csplit?cfirst+own.compress_rows:R;
  if(selective1228() && mode==20){
    auto bounds=spans367[rank];
    if(lo!=bounds.query_first || hi!=lo+bounds.query_rows || cfirst!=bounds.compress_first || end365!=cfirst+bounds.compress_rows)exit(244);
    fprintf(stderr,"SPAN1229 %u %u %u %u %u %u %u\n",seq,consumer377,j,lo,hi,cfirst,end365);
  }
  cu363.x=cg363.x=xf+cfirst*H;cu363.rows=cg363.rows=cv363.rows=end365-cfirst;
  projection1379::more1382(cu363,&cg363,frame1237,consumer377,j,0);
  cv363.rope=gr363+base+cfirst;cv363.pos=pos+base+cfirst;cv363.kv_cache=ck+j*lane457*288;cv363.idx_cache=ic359+j*lane457*68;
  attn::hip::enqueue_compress(cv363,nullptr);
  if(csplit){
   unsigned start=own.slot_first;
   auto dst=cp364[rank].gpu;
   for(unsigned k=0;k<3;k++){
    if(initial[k].packet_bytes()!=spans[k].packet_bytes())exit(241);
    cp364[k].n=spans[k].packet_bytes();
    unsigned row=real773[j]-1;
    if((real773[j]&1)&&row>=spans[k].compress_first&&row<spans[k].compress_first+spans[k].compress_rows){
     if(rank==k){
      auto target=dst+cp364[k].n;
      OK(hipMemcpyAsync(target,cu363.out+(row-cfirst)*512,2048,hipMemcpyDeviceToDevice,nullptr));
      OK(hipMemcpyAsync(target+2048,cg363.out+(row-cfirst)*512,2048,hipMemcpyDeviceToDevice,nullptr));
     }
     cp364[k].n+=4096;
    }
   }
   if(own.publishes_pending){
    OK(hipMemcpyAsync(dst+clen*178,cv363.state_out,4096,hipMemcpyDeviceToDevice,nullptr));
    OK(hipMemcpyAsync(dst+clen*178+4096,cv363.state_valid_out,4,hipMemcpyDeviceToDevice,nullptr));
   }
   OK(hipMemcpyAsync(dst,ck+(j*lane457+start)*288,clen*144,hipMemcpyDeviceToDevice,nullptr));
   OK(hipMemcpyAsync(dst+clen*144,ic359+(j*lane457+start)*68,clen*34,hipMemcpyDeviceToDevice,nullptr));
   OK(hipEventRecord(ready362,nullptr));
  }
  qv361.x=qa.out+first361*1280;wv361.x=xf+first361*H;
  qv361.rows=wv361.rows=last361-first361;
  qv361.out=iq359+(base+first361)*4096;wv361.out=iw359+(base+first361)*32;
  projection1379::more1382(qv361,&wv361,frame1237,consumer377,j,1);
  if(csplit){
   OK(hipEventSynchronize(ready362));
   exchange(cp364);
   if(real773[j]&1){
    unsigned found=0;
    for(unsigned k=0;k<3;k++)if(cp364[k].n>spans[k].packet_bytes()){
     memcpy(pendingRow773[j],cp364[k].cpu+spans[k].packet_bytes(),4096);
     found++;
    }
    if(found!=1)exit(242);
    carries773[j]++;
   }
   for(unsigned k=0;k<3;k++)if(k!=rank){
    unsigned start=spans[k].slot_first,n=2*spans[k].slots;
    if(spans[k].publishes_pending){
     OK(hipMemcpyAsync(cv363.state_out,cp364[k].gpu+n*178,4096,hipMemcpyDeviceToDevice,nullptr));
     OK(hipMemcpyAsync(cv363.state_valid_out,cp364[k].gpu+n*178+4096,4,hipMemcpyDeviceToDevice,nullptr));
    }
    OK(hipMemcpyAsync(ck+(j*lane457+start)*288,cp364[k].gpu,n*144,hipMemcpyDeviceToDevice,nullptr));
    OK(hipMemcpyAsync(ic359+(j*lane457+start)*68,cp364[k].gpu+n*144,n*34,hipMemcpyDeviceToDevice,nullptr));
   }
  }
  if(naturalRows773(j,2)){
   if(share359&&mode>=18){
    run352(qb,nullptr);
    if(overlap398&&j==0){activation367=true;exchange(ap[1]);activation367=false;}
    if(mode==19||mode==21)for(unsigned i=0;i<R;i+=tile)insert362(j,i);
   }
   return;
  }
  for(unsigned b=lo;b<hi;b+=chunk394){
   unsigned t=base+b,n=min(chunk394,hi-b);
   if((consumer377==8||consumer377==14)){mark(7);mark(9);}attn::hip::IndexView v{};
   v.rows=n;v.ratio=2;v.max_count=(begins[j]+R)/2;v.q=iq359+4096*t;v.w=iw359+t*32;
   v.rope=rp+t;v.pos=pos+t;v.idx_cache=ic359+j*lane457*68;v.scores=score359;v.qprep=prep359;
   attn::hip::SelectView sel{};
   sel.rows=n;sel.ratio=2;sel.max_count=(begins[j]+R)/2;sel.topk=512;sel.cand_blocks=2048;
   sel.block_size=8;sel.pool=attn::Pool::plain;sel.pos=v.pos;sel.scores=score359;
   sel.keys=key359;sel.idx=ir+t*512;sel.idx_count=count+t;
   OK(hipMemsetAsync(count+t,0,n*4,nullptr));
   attn::hip::enqueue_index_scores(v,nullptr);attn::hip::enqueue_select(sel,nullptr);
   if(consumer377==8||consumer377==14){mark(9);mark(7);}
  }
  if(share359){
   OK(hipMemcpyAsync(indices359[rank].gpu,ir+(base+lo)*512,indices359[rank].n,hipMemcpyDeviceToDevice,nullptr));
   if(mode>=18){
    OK(hipEventRecord(ready362,nullptr));
    run352(qb,nullptr);
    if(overlap398&&j==0){
     activation367=true;
     exchange(ap[1]);
     activation367=false;
    }
    if(mode==19||mode==21)for(unsigned i=0;i<R;i+=tile)insert362(j,i);
    OK(hipEventSynchronize(ready362));
   }else{OK(hipDeviceSynchronize());}
   exchange(indices359);
   for(unsigned k=0;k<3;k++)if(k!=rank)
    OK(hipMemcpyAsync(ir+(base+offsets359[k])*512,indices359[k].gpu,indices359[k].n,hipMemcpyDeviceToDevice,nullptr));
  }
 };
 auto scores427=alloc<float>(64*max457);
 auto keys427=alloc<unsigned>(64*max457);
 auto cand427=alloc<unsigned char>(size_t(T)*max457/8);OK(hipMemset(cand427,0,size_t(T)*max457/8));
 // Each 64-row tile reads only its own candidates from layer 20.
 Packet327 indexPackets773[3];

 for(unsigned k=0;k<3;++k)indexPackets773[k].resize((offsets773[k+1]-offsets773[k])*513*4);
 auto localTile773=[&](unsigned j){
  if(!short773||real773[j]>64)return false;
  ++trimmed773;
  OK(hipMemsetAsync(ir+(R*j+64)*512,0,(R-64)*512*4,nullptr));
  OK(hipMemsetAsync(count+R*j+64,0,(R-64)*4,nullptr));
  return true;
 };
 auto selectedRows773=[&](unsigned base,bool launch1353){
    auto t0=chrono::steady_clock::now();
    if(activation367||loopback||!split||rank>=3||R!=512)exit(154);
    auto copy773=[&](unsigned k,bool push){
     auto p=indexPackets773[k].gpu;
     unsigned row=base+offsets773[k],n=offsets773[k+1]-offsets773[k];
     auto move=[&](void* src,void* dest,size_t bytes){
      OK(hipMemcpyAsync(push?dest:src,push?src:dest,bytes,hipMemcpyDeviceToDevice,nullptr));
     };
     move(ir+row*512,p,n*512*4);
     move(count+row,p+n*512*4,n*4);
    };
    copy773(rank,true);
    OK(hipDeviceSynchronize());
    auto t1=chrono::steady_clock::now();
    if(launch1353)run352(qb,nullptr);
    auto t2=chrono::steady_clock::now();
    exchange(indexPackets773);
    auto t3=chrono::steady_clock::now();
    fprintf(stderr,"OVER1353 %u %u %u %u %.5f %.5f %.5f\n", frame1237,consumer377,base/R,unsigned(launch1353),chrono::duration<double,milli>(t1-t0).count(),chrono::duration<double,milli>(t2-t1).count(),chrono::duration<double,milli>(t3-t2).count());
    for(unsigned k=0;k<3;k++)if(k!=rank)copy773(k,false);
 };
 auto attend=[&](unsigned j,bool pending1353=false){
  if(consumer377>=24&&consumer377%4==0){
   unsigned base=j*R;
   if(!naturalRows773(j,1)){
   {
    const unsigned first=narrow1226()?offsets773[rank]:0;
    const unsigned last=narrow1226()?offsets773[rank+1]:R;
    qv361.x=qa.out+first*1280;wv361.x=(split?sub:nv.out)+first*H;qv361.rows=wv361.rows=last-first;
    qv361.out=iq359+(base+first)*4096;wv361.out=iw359+(base+first)*32;
    if(narrow1226())fprintf(stderr,"SLICE1226 %u %u %u %u %u\n",seq,consumer377,j,first,last);
    projection1379::project(qv361,wv361,frame1237,consumer377,j);
   }
   const bool tiny773=localTile773(j);
   unsigned low773=tiny773?0:splitIndex773?offsets773[rank]:0;
   unsigned high773=tiny773?64:splitIndex773?offsets773[rank+1]:R;
   for(unsigned off=low773;off<high773;off+=64){
    unsigned t=base+off;
    attn::hip::SelectView sel{};sel.rows=64;sel.ratio=1;sel.max_count=begins[j]+R;sel.topk=512;
    sel.block_size=8;sel.cand_blocks=2048;sel.pool=attn::Pool::candidate_user;
    sel.pos=pos+t;sel.scores=scores427;sel.keys=keys427;sel.idx=ir+t*512;sel.idx_count=count+t;
    sel.candidates=cand427+base*(max457/8)+off*((begins[j]+R)/8);
    {
     attn::hip::IndexView v{};v.rows=64;v.ratio=1;v.max_count=begins[j]+R;
     v.q=iq359+t*4096;v.w=iw359+t*32;v.rope=rp+t;v.pos=pos+t;v.idx_cache=ic359+j*lane457*68;
     v.scores=scores427;v.qprep=prep359;
     if(filter773 && begins[j]+1 > sel.cand_blocks*sel.block_size){
      v.candidates=sel.candidates;
      v.block_size=sel.block_size;
      sel.compact=true;
     }
     attn::hip::enqueue_index_scores(v,nullptr);attn::hip::enqueue_select(sel,nullptr);
    }
   }
   if(splitIndex773&&!tiny773){selectedRows773(base,pending1353);pending1353=false;}
   }
  }

  if(pending1353)run352(qb,nullptr);
  if(!layer373||(consumer377==8||consumer377==14))search359(j);if((consumer377==8||consumer377==14)){mark(7);mark(11);}
  for(unsigned i=0;i<R;i+=tile){
   unsigned t=(j*R)%T+i;
   if(mode!=19&&mode!=21)insert362(j,i);
   attn::hip::AttentionView a{};
   a.rows=tile;a.capacity=cap;a.topk=512;a.q=qb.out+i*hw;a.sink=sinks+fg*8;
   a.rope=rp+t;a.pos=pos+t;a.ring=ring+j*cap*528;a.kv_cache=ck+j*lane457*288;a.idx=ir+t*512;a.idx_count=count+t;
   a.partial=partial;a.o=att+i*hw;a.heads=heads;a.max_visible=640;
   a.codes=oc+i*hw;a.deltas=od+i*hw/32;a.sums=os+i*hw/32;
   attn::hip::enqueue_attention(a,nullptr);
  }
  run352(oa,nullptr);
 };
 auto finish=[&](int j){
  mark(6);auto dst=j?codes:first;
  auto ddst=j?deltas:firstd;
  if(!split){
   if(rank<3)cat340<<<R,256>>>((float*)xp[j][0].gpu,(float*)xp[j][1].gpu,(float*)xp[j][2].gpu,sub,640);
   nv.hc_stream=mix.stream=j?st2:st;mix.out=j?mixLast:mixFirst;
   if(!layer373)nv.mixes=ex+j*R;
   nv.codes=dst;nv.deltas=ddst;
   direct419(mix);enqueue_norm(nv,nullptr);
  }else{
   if(layer373&&(consumer377!=8&&consumer377!=14&&!(consumer377>=24&&consumer377%4==0))){
    auto p0=ap[j][0].gpu,p1=ap[j][1].gpu,p2=ap[j][2].gpu;
    cat340<<<R,256>>>((int8_t*)p0,(int8_t*)p1,(int8_t*)p2,dst,640);
    cat340<<<R,128>>>((float*)(p0+R*1920),(float*)(p1+R*1280),(float*)(p2+R*1920),ddst,20);
    sums340<<<R*20,256>>>(dst,totalSums,R*H);
   }else if(selective1228()||narrow1226()){
    auto own=spans367[rank];
    unsigned lo=min(own.query_first,own.compress_first);
    unsigned end=max(own.query_first+own.query_rows,own.compress_first+own.compress_rows);
    if(narrow1226()){lo=offsets773[rank];end=offsets773[rank+1];}
    auto p0=ap[j][0].gpu,p1=ap[j][1].gpu,p2=ap[j][2].gpu;
    cat340<<<end-lo,256>>>((float*)p0+lo*1920,(float*)p1+lo*1280,(float*)p2+lo*1920,sub+lo*H,640);
    cat340<<<R,256>>>((int8_t*)p0+R*1920*4,(int8_t*)p1+R*1280*4,(int8_t*)p2+R*1920*4,dst,640);
    cat340<<<R,128>>>((float*)(p0+R*1920*5),(float*)(p1+R*1280*5),(float*)(p2+R*1920*5),ddst,20);
    sums340<<<R*20,256>>>(dst,totalSums,R*H);
   }else{
   cat340<<<R,256>>>((float*)ap[j][0].gpu,(float*)ap[j][1].gpu,(float*)ap[j][2].gpu,sub,640);
   enqueue_quantize_a8(sub,H,R,dst,ddst,totalSums,nullptr);
   }
  }
  qa.codes=kv.codes=dst;qa.deltas=kv.deltas=ddst;
  run352(qa,nullptr);run352(kv,nullptr);
  enqueue_norm(qnorm,nullptr);

  const bool need1353=(layer373&&(consumer377!=8&&consumer377!=14))||mode<18;
  const bool later1353=need1353&&consumer377>=24&&consumer377%4==0&&splitIndex773;
  if(need1353&&!later1353)run352(qb,nullptr);setbuf(j);mark(6);mark(7);attend(j,later1353);mark((consumer377==8||consumer377==14)?11:7);
 };

 file343=open1222("../expert335/site363_350","rb");if(!file343)return 48;
 vector<float> gateweight(384*H),bias(384),img(384);
 get343(fns);get343(base);get343(scale);get343(norm);get343(gateweight);get343(bias);get343(img);fclose(file343);
 fn.clear();for(int k=0;k<96;k++)fn.insert(fn.end(),fns.begin()+k*H+S,fns.begin()+k*H+S+D);
 auto state=alloc<float>(R*D*4);auto collapsed=alloc<float>(R*H);
 HcMixView fm=mix;fm.fn=gpu(fn);fm.base=gpu(base);fm.scale=gpu(scale);fm.stream=state;

 for(int k=0;k<3;k++)bundle[k].resize(R*(k==1?2:3)*740*4);
 reply[1].resize(R*(96+5760+48));
 auto buf=reply[1].gpu;
 fm.out=(HcMix*)buf;
 auto fc=(int8_t*)(buf+R*96);auto fs=(float*)(buf+R*(96+H));
 NormView nn{};nn.rows=R;nn.n=nn.a8_stride=nn.x_stride=nn.out_stride=H;
 nn.weight=gpu(norm);nn.x=collapsed;nn.out=alloc<float>(R*H);nn.codes=fc;nn.deltas=fs;nn.sums=alloc<int>(R*H/32);
 RouterView router{};router.x=nn.out;router.weight=gpu(gateweight);router.bias=gpu(bias);router.bias_image=gpu(img);
 router.rows=R;router.hidden=H;router.experts=384;router.top_k=6;router.route_scale=1.5f;
 router.scores=alloc<float>(R*384);
 router.ids=(unsigned*)(fs+R*160);router.weights=(float*)(router.ids+R*6);
 auto firstIds=alloc<unsigned>(R*6);auto firstWeights=alloc<float>(R*6);
 bool capture368=false;
 auto early368=alloc<uint8_t>(R*(96+5760+48));
 auto residual368=alloc<float>(R*D*4);
 auto snapshot368=[&](){
  if(!capture368)return;
  OK(hipMemcpyAsync(early368,buf,R*(96+5760+48),hipMemcpyDeviceToDevice,nullptr));
 };
 auto route=[&](int j){
  auto am=j?mixLast:mixFirst;
  enqueue_hc_expand(j?obLast:obFirst,j?st2:st,am,R,D,state,nullptr);
  if(capture368&&!j)OK(hipMemcpyAsync(residual368,state,R*D*16,hipMemcpyDeviceToDevice,nullptr));
  if(!split){
   direct419(fm);
   enqueue_hc_collapse(state,am,R,H,collapsed,nullptr);
  }else{
   auto px=(float*)bundle[rank].gpu;
   enqueue_hc_collapse(state,am,R,D,px,nullptr);
   hipLaunchKernelGGL((hcc::mix_partial_kernel<hc_spec>),dim3(4*D/640,(R+hcc::mix_tile-1)/hcc::mix_tile),dim3(800),0,0,state,fm.fn,D,R,4*D/640,px+R*D);
   OK(hipDeviceSynchronize());
   if(mode==3)exchange(bundle);
   else{
    packet=bundle;
    if(rank==1){thread left([&]{io(0,0,false);});io(1,2,false);left.join();}
    else io(rank/2,rank,true);
   }
   if(mode==3||rank==1){
    auto x0=(float*)bundle[0].gpu,x1=(float*)bundle[1].gpu,x2=(float*)bundle[2].gpu;
    cat340<<<R,256>>>(x0,x1,x2,collapsed,640);
    cat340<<<R*100,32>>>(x0+R*1920,x1+R*1280,x2+R*1920,fm.partial,1);
    hipLaunchKernelGGL((mix419),dim3(R),dim3(32),0,0,fm.partial,fm.base,fm.scale,H*4,32,fm.iters,fm.hc_eps,fm.norm_eps,fm.out);
   }
  }
  if(rank==3||rank==1||mode==3){enqueue_norm(nn,nullptr);enqueue_prefill_router(router,nullptr);}
  if(split&&mode>=4){
   OK(hipDeviceSynchronize());packet=reply;
   if(rank==1){thread left([&]{io(0,1,true);});io(1,1,true);left.join();}
   else{io(rank/2,1,false);sums340<<<R*20,256>>>(fc,nn.sums,R*H);}
  }
  if(!j){
   snapshot368();
   OK(hipMemcpyAsync(firstIds,router.ids,R*24,hipMemcpyDeviceToDevice,nullptr));
   OK(hipMemcpyAsync(firstWeights,router.weights,R*24,hipMemcpyDeviceToDevice,nullptr));
  }
 };
 OK(hipDeviceSynchronize());

 for(int k=0;k<3;k++)extra[k].resize(R*(k==1?2:3)*740*4);
 auto prepRoute=[&](int j,Packet327* bundle){mark(4);
  auto target375=(layer373&&!j)?residual368:state;
  auto am=j?mixLast:mixFirst;
  enqueue_hc_expand(j?obLast:obFirst,j?st2:st,am,R,D,target375,nullptr);
  if(!layer373&&capture368&&!j)OK(hipMemcpyAsync(residual368,state,R*D*16,hipMemcpyDeviceToDevice,nullptr));
   auto px=(float*)bundle[rank].gpu;
   enqueue_hc_collapse(target375,am,R,D,px,nullptr);
   hipLaunchKernelGGL((hcc::mix_partial_kernel<hc_spec>),dim3(4*D/640,(R+hcc::mix_tile-1)/hcc::mix_tile),dim3(800),0,0,target375,fm.fn,D,R,4*D/640,px+R*D);
mark(4);
 };
 bool pair385=false;bool compact379=false,early381=false;
 auto inv379=alloc<float>(R);
 Packet327 wire[2][2];
 for(int j=0;j<2;j++)for(int side=0;side<2;side++)if(rank==1||rank==2*side)wire[j][side].resize(R*3748);
 auto selectRoute=[&](Packet327* bundle){mark(5);
  if(rank!=1){mark(5);return;}
    auto x0=(float*)bundle[0].gpu,x1=(float*)bundle[1].gpu,x2=(float*)bundle[2].gpu;
    cat340<<<R,256>>>(x0,x1,x2,collapsed,640);
    cat340<<<R*100,32>>>(x0+R*1920,x1+R*1280,x2+R*1920,fm.partial,1);
    hipLaunchKernelGGL((mix419),dim3(R),dim3(32),0,0,fm.partial,fm.base,fm.scale,H*4,32,fm.iters,fm.hc_eps,fm.norm_eps,fm.out);

  enqueue_norm(nn,nullptr);enqueue_prefill_router(router,nullptr);if(compact379&&(bundle!=extra||pair385)){
   int j=bundle==extra;
   scale379<<<R,256>>>(nn,inv379);
   for(int side=0;side<2;side++)wire379<true><<<R,256>>>((unsigned*)buf,(unsigned*)wire[j][side].gpu,R,side?0:1920,inv379);
  }
  mark(5);
 };
 auto sendRoute=[&](Packet327* data){
  if(rank==1){thread left([&]{move353(data,0,0,false);});move353(data,1,2,false);left.join();}
  else move353(data,rank/2,rank,true);
 };
 auto replyRoute=[&](int j){
  if(compact379&&(!j||pair385)){
   if(rank==1){
    thread left([&]{move353(wire[j],0,0,true);});
    move353(wire[j],1,1,true);left.join();
   }else{
    int side=rank/2;
    move353(wire[j],side,side,false);
    auto msg=(unsigned*)wire[j][side].gpu;
    auto target=j?input369[1]:early368;wire379<false><<<R,256>>>((unsigned*)target,msg,R,side?0:1920,nullptr);
    auto local=nn;local.codes=(int8_t*)(target+96*R);local.deltas=(float*)(target+R*(96+H));
    local379<<<R,256>>>(local,(float*)(j?extra:bundle)[rank].gpu,msg,S,trim773?real773[j]:R);
   }
   if(rank==1&&!early381)snapshot368();
   return;
  }
  if(loopback&&rank!=1&&!layer373)memcpy(reply[1].cpu,history[j].data(),reply[1].n);
  if(rank==1){thread left([&]{move353(reply,0,1,true);});move353(reply,1,1,true);left.join();}
  else{move353(reply,rank/2,1,false);if(!loopback&&mode==8)history[j].assign(reply[1].cpu,reply[1].cpu+reply[1].n);sums340<<<R*20,256>>>(fc,nn.sums,R*H);}
  if(!j){
   snapshot368();
   OK(hipMemcpyAsync(firstIds,router.ids,R*24,hipMemcpyDeviceToDevice,nullptr));
   OK(hipMemcpyAsync(firstWeights,router.weights,R*24,hipMemcpyDeviceToDevice,nullptr));
  }
 };
 OK(hipDeviceSynchronize());
 trace1220("setup2");
 capture368=true;idx=0;loopback=false;
 if(split){
  prep(0,u,parts,comb);OK(hipDeviceSynchronize());
  prep(1,v,other,co);transfer(mp[0]);
  emit(0);transfer(mp[1]);emit(1);transfer(ap[0]);
 }
   finish(0);

   transfer(split?ap[1]:xp[1]);
   finish(1);
   if(mode>=7&&rank<3){
    projectOut(0);prepRoute(0,bundle);OK(hipDeviceSynchronize());
    projectOut(1);prepRoute(1,extra);sendRoute(bundle);
    selectRoute(bundle);OK(hipDeviceSynchronize());
    thread forward([&]{sendRoute(extra);});
    replyRoute(0);forward.join();
    selectRoute(extra);OK(hipDeviceSynchronize());

    replyRoute(1);OK(hipDeviceSynchronize());
   }else{
   projectOut(0);
   OK(hipDeviceSynchronize());

   projectOut(1);route(0);route(1);
   OK(hipDeviceSynchronize());
   }
 OK(hipDeviceSynchronize());
 printf("ms 0 0\n");
 trace1220("attention2");
 digest(st,4*R,D,S/640,D/640,"entryA");
 digest(st2,4*R,D,S/640,D/640,"entryB");
 digest((float*)ex,2*R,24,0,1,"entryMix");
 for(unsigned j=0;j<T;j+=R){
  unsigned start=j+(share359?offsets359[rank]:0),end=j+(share359?offsets359[rank+1]:R);
  for(unsigned r=start;r<end;r+=32){
   digest(iq359+r*4096,32,4096,r/32,1,"iq361");digest(iw359+r*32,32,32,r/32,1,"iw361");
  }
 }
 unsigned valid365=0;OK(hipMemcpy(&valid365,cv363.state_valid_out,4,hipMemcpyDeviceToHost));if(valid365!=odd366)return 95;
 if(odd366)digest(cv363.state_out,1,1024,0,1,"carry365");
 digest(ck+(pos366/2)*288,T/2,288,0,1,"compressed");digest(ic359+(pos366/2)*68,T/2,68,0,1,"ixcache");
 digest(ir,T,512,0,1,"selection");digest(count,T,1,0,1,"counts");
 OK(hipMemcpy(indices.data(),ir,T*512*4,hipMemcpyDeviceToHost));
 OK(hipMemcpy(counts.data(),count,T*4,hipMemcpyDeviceToHost));
 for(unsigned t=0;t<T;t++){
  if(counts[t]!=min((begins[t/R]+t%R+1)/2,512u))return 146;
  for(unsigned k=0;k<counts[t];k++)if(indices[t*512+k]>=(begins[t/R]+t%R+1)/2||(k&&indices[t*512+k]<=indices[t*512+k-1]))return 147;
 }
 digest(residual368,4*R,D,S/640,D/640,"earlyState");
 digest(early368,R,96+5760+48,0,1,"earlyReply");
 digest(firstIds,R,6,0,1,"earlyIds");digest(firstWeights,R,6,0,1,"earlyWeights");
 digest(router.ids,R,6,0,1,"routeIds");digest(router.weights,R,6,0,1,"routeWeights");
 digest(fc,R,H,0,1,"nextCodes");digest(fs,R,160,0,1,"nextDeltas");digest(nn.sums,R,160,0,1,"nextSums");
 digest((float*)fm.out,R,24,0,1,"nextMix");digest(state,4*R,D,S/640,D/640,"nextState");
 digest(obFirst,R,wo,offsetB/640,wo/640,"obFirstTile");
 digest(z.out,R,wo,offsetB/640,wo/640,"obTile");
 if(rank==3){
 digest(obFirst,R,H,0,1,"obFirst");
 digest(z.out,R,H,0,1,"ob");}

 auto file464=[&](unsigned j,unsigned end){
  return req457[j]+(delta773?".delta773.":".partial773.")+to_string(frame1237)+"."+to_string(end)+"."+to_string(rank);
 };
 FILE* saved464[2];
 for(unsigned j=0;j<2;j++){
  saved464[j]=fopen((file464(j,begins[j]+real773[j])+".tmp").c_str(),"wbx");
  if(delta773&&begins[j]!=261632)return 247;
  if(!saved464[j]||(!delta773&&fwrite(prev441.data()+j*max457,4,begins[j],saved464[j])!=begins[j])||fwrite(token408.data()+j*R,4,real773[j],saved464[j])!=real773[j])return 223;
 }
 auto snapshot464=[&](unsigned layer){
  for(unsigned j=0;j<2;j++){
   auto put=[&](const unsigned char* src,size_t len){
    vector<unsigned char> data(min(len,size_t(1)<<20));
    for(size_t off=0;off<len;off+=data.size()){
     size_t n=min(len-off,data.size());
     OK(hipMemcpy(data.data(),src+off,n,hipMemcpyDeviceToHost));
     if(fwrite(data.data(),1,n,saved464[j])!=n)exit(224);
    }
   };
   unsigned end=begins[j]+real773[j],at=(end-128)%cap;
   unsigned first773=min(128u,cap-at);
   put(ring+(j*cap+at)*528,first773*528);
   if(first773<128)put(ring+j*cap*528,(128-first773)*528);
   if(layer==2||layer==8||layer==14||layer==20){
    unsigned n=layer==20?end:end/2;
    unsigned omit=delta773?(layer==20?begins[j]:begins[j]/2):0;
    put(ck+(j*lane457+omit)*288,(n-omit)*288);
    put(ic359+(j*lane457+omit)*68,(n-omit)*68);
    if(layer!=20&&(end&1)&&fwrite(pendingRow773[j],1,4096,saved464[j])!=4096)exit(243);
   }
  }
 };

 snapshot464(2);
 digest(ring,cap,528,0,1,"ring");
 digest(att,R,hw,fg,ng,"att");
 digest(oa.out,R,ng*1024,fg,ng,"oa");
 digest(oa.a8_codes,R,ng*1024,fg,ng,"oac");
 digest(oa.a8_deltas,R,ng*32,fg,ng,"oad");
 digest(qa.out,R,1280,0,1,"qa");
 digest(kv.out,R,512,0,1,"kv");
 digest(qb.out,R,ng*4096,fg,ng,"qb");
 digest(first,R,H,0,1,"first");digest(firstd,R,H/32,0,1,"firstd");
 digest(nv.out,R,D,S/640,D/640,"norm");
 digest(totalSums,R,H/32,0,8,"sums");
 digest(st2,4*R,D,S/640,D/640,"stream");
 digest((float*)mix.out,R,24,0,1,"mix");
 digest(codes,R,H,0,1,"codes");digest(deltas,R,H/32,0,1,"deltas");

 OK(hipDeviceSynchronize());
 next369=true;idx=0;
 input369[0]=early368;input369[1]=buf;
 unsigned active369=0;
 {
  vector<unsigned> used(384),ids369(N);
  for(auto src:input369){
   OK(hipMemcpy(ids369.data(),src+R*(96+5760),N*4,hipMemcpyDeviceToHost));
   for(auto x:ids369){if(x>=384)return 98;used[x]++;}
  }
  for(auto x:used)active369+=x>0;
  fprintf(stderr,"ROUTES369 %u %u %u %u %u\n",rank,R,seed,odd366,active369);
 }


 vector<unsigned> selected773(384);
 for(unsigned i=0;i<384;i++)selected773[i]=i;
 auto load369=[&](unsigned k,size_t stride){
  auto begin773=chrono::steady_clock::now();
  unsigned m=selected773.size();
  if(!m||m>384||k>2||rank>2)exit(232);
  const unsigned layer=layer373?consumer377:2;
  if(layer<2||layer>39||k>2||m!=384)exit(244);
  auto& bank=expert773[layer][k];
  if(bank){++hits773;return bank;}
  if(seq)exit(245);
  auto ptr=alloc<unsigned char>(size_t(m)*stride);
  vector<unsigned char> rows(4*stride);
  if(consumer377>=24&&rank==0){
   // Each lane owns its file cursor and scratch. Consume in original expert order.
   unsigned height=k==2?1920:768;
   if(height*(k==2?1224:2720)!=stride)exit(179);
   constexpr unsigned lanes773=3;
   native430::Source readers773[]={{"..",consumer377},{"..",consumer377},{"..",consumer377}};
   vector<unsigned char> staging773[lanes773];
   staging773[0].swap(rows);
   for(unsigned q=1;q<lanes773;q++)staging773[q].resize(4*stride);
   std::future<void> pending773[lanes773];
   auto submit773=[&](unsigned i){
    unsigned lane=i/4%lanes773;
    pending773[lane]=std::async(std::launch::async,[&,i,lane]{
     unsigned n=min(4u,m-i);
     for(unsigned j=0;j<n;j++)
      readers773[lane].rows(k,selected773[i+j],0,height,staging773[lane].data()+j*stride);
    });
   };
   for(unsigned i=0;i<min(m,4*lanes773);i+=4)submit773(i);
   for(unsigned i=0;i<m;i+=4){
    unsigned lane=i/4%lanes773;
    pending773[lane].get();
    OK(hipMemcpy(ptr+size_t(i)*stride,staging773[lane].data(),min(4u,m-i)*stride,hipMemcpyHostToDevice));
    if(i+4*lanes773<m)submit773(i+4*lanes773);
   }
  }else{
   bool local404=rank==0&&consumer377>=15;
   auto path=local404?(string(consumer377>=20?"../native429/blk.":"../native404/blk.")+to_string(consumer377)+".ffn_"+names[k]+"_exps.weight"):(consumer377>3?"../expert377_"+to_string(consumer377)+"/":string(layer373?"../expert373/":"../expert369/"))+to_string(rank);
   FILE* f=fopen(path.c_str(),"rb");if(!f)exit(81);
   const size_t width=local404?2304ULL*2720:stride;
   const size_t offset=local404?0:k*384ULL*u.expert_stride_bytes;
   const size_t length=local404?384ULL*width:384ULL*(2*u.expert_stride_bytes+d.expert_stride_bytes);
   if(stride>width||fseeko(f,0,SEEK_END)||ftello(f)!=off_t(length))exit(234);
   // Two disk readers can run while the third buffer uploads. Keep assignment order.
   const int file773=fileno(f);
   constexpr unsigned depth773=3;
   vector<unsigned char> slots773[depth773];
   slots773[0].swap(rows);
   for(unsigned q=1;q<depth773;q++)slots773[q].resize(4*stride);
   std::future<void> reads773[depth773];
   auto issue773=[&](unsigned i){
    const unsigned lane=i/4%depth773;
    reads773[lane]=std::async(std::launch::async,[&,i,lane]{
     const unsigned n=min(4u,m-i);
     for(unsigned j=0;j<n;){
      unsigned run=1;
      if(!local404)while(j+run<n&&selected773[i+j+run]==selected773[i+j]+run)++run;
      const size_t at=offset+selected773[i+j]*width;
      const size_t bytes=stride*run;
      if(at>length||bytes>length-at)throw std::runtime_error("expert range");
      size_t done=0;
      while(done<bytes){
       auto nr=pread(file773,slots773[lane].data()+j*stride+done,bytes-done,at+done);
       if(nr<0&&errno==EINTR)continue;
       if(nr<=0)throw std::runtime_error("expert read");
       done+=size_t(nr);
      }
      j+=run;
     }
    });
   };
   for(unsigned i=0;i<min(m,4*depth773);i+=4)issue773(i);
   for(unsigned i=0;i<m;i+=4){
    unsigned lane=i/4%depth773;
    reads773[lane].get();
    OK(hipMemcpy(ptr+size_t(i)*stride,slots773[lane].data(),min(4u,m-i)*stride,hipMemcpyHostToDevice));
    if(i+4*depth773<m)issue773(i+4*depth773);
   }
   fclose(f);
  }
  bank=ptr;
  if(!retained773.insert(ptr).second)exit(246);
  bytes773+=size_t(m)*stride;
  fprintf(stderr,"LOAD773 %u %u %u %u %zu %.6f\n",layer373?consumer377:2,rank,k,m,stride,chrono::duration<double,milli>(chrono::steady_clock::now()-begin773).count());
  return ptr;
 };
 for(auto z392:{sg,su,sd}){
  OK(hipFree(z392.out));
 }
 sg=proj("w1",I,H,istart,locI);su=proj("w3",I,H,istart,locI);sd=proj("w2",H,I,off,O);
 u.gate=v.gate=load369(0,u.expert_stride_bytes);
 u.up=v.up=load369(1,u.expert_stride_bytes);
 comb.out=result;co.out=second;
 gate(u,b,comb,0);gate(v,b2,co,1);OK(hipDeviceSynchronize());

 d.weights=load369(2,d.expert_stride_bytes);
 if(split)exchange(parts);
 down(u,parts,comb);
 enqueue_hc_expand(result,residual368,(HcMix*)early368,R,D,st,nullptr);
 OK(hipDeviceSynchronize());
 if(split)exchange(other);
 down(v,other,co);
 enqueue_hc_expand(second,state,(HcMix*)buf,R,D,st2,nullptr);
 OK(hipDeviceSynchronize());
 digest(result,R,D,S/640,D/640,"firstMoe369");
 digest(second,R,D,S/640,D/640,"lastMoe369");
 digest(st,4*R,D,S/640,D/640,"firstPost369");
 digest(st2,4*R,D,S/640,D/640,"lastPost369");
 digest(sc,2*R,I,0,1,"sharedCodes369");
 digest(sl,2*R,I/32,0,1,"sharedScale369");
 digest(d.out,N,O,off/128,O/128,"raw369");
 digest(ck,halfRows464,288,0,1,"beforeCache373");
 OK(hipDeviceSynchronize());

 trace1220("moe2");
 layer373=true;next369=true;

 auto a373=alloc<HcMix>(R),b373=alloc<HcMix>(R);
 auto cp373=[&](auto* dst,const auto* src,size_t n){OK(hipMemcpy(dst,src,n,hipMemcpyDeviceToDevice));};

 auto late373=alloc<unsigned char>(R*(96+5760+48));
 auto last373=alloc<float>(R*D*4),first373=alloc<float>(R*D*4);

 const unsigned maxR773=R*2,maxN773=N*2;
 auto joined385=makebuf();

 auto code385=alloc<int8_t>(maxR773*H);
 auto del385=alloc<float>(maxR773*H/32);
 auto ids385=alloc<unsigned>(maxN773),inverse387=alloc<unsigned>(maxN773);auto sorted387=alloc<float>(maxN773);
 auto wt385=alloc<float>(maxN773),raw385=alloc<float>(maxN773*O);
 auto sm385=alloc<int>(maxN773*local/32),ss385=alloc<int>(maxR773*I/32);

 auto shared385=alloc<float>(maxR773*O),out385=alloc<float>(maxR773*O);
 // Grouped expert work requires four multiples of 32. Preserve both slot offsets outside this stage.
 const unsigned extent773[2]={slim773?(real773[0]+127u)/128u*128u:R,slim773?(real773[1]+127u)/128u*128u:R};
 const unsigned R2=extent773[0]+extent773[1],N2=R2*K;
 if(overlap773||R2>maxR773||R2%128||extent773[0]>R||extent773[1]>R)return 208;
 fprintf(stderr,"SLIM773 %u %u %u %u\n",seq,unsigned(slim773),extent773[0],extent773[1]);
 auto async385=[](void* dst,const void* src,size_t bytes){
  OK(hipMemcpyAsync(dst,src,bytes,hipMemcpyDeviceToDevice,nullptr));
 };
 auto gate385=[&](){
  mark(0);
  for(int j=0;j<2;j++){
   auto src=input369[j]+R*96;
   const unsigned offset=j*extent773[0],count=extent773[j];
   async385(code385+offset*H,src,count*H);
   async385(del385+offset*H/32,src+R*H,count*H/8);
   async385(ids385+offset*K,src+R*5760,count*K*4);
   async385(wt385+offset*K,src+R*5760+N*4,count*K*4);
  }
  enqueue_build_prefill_expert_assignments(ids385,R2,K,384,(consumer377>=16?160:192),16,joined385,nullptr,0,384);
  mark(0);
 };
 unsigned rows388=R,slots388=N,groups390=groups773;
 PrefillExpertAssignmentsBuffers queues388[8];
 Packet327 packets388[8][3];
 hipEvent_t ready388[8];
 for(unsigned j=0;j<8;j++){
  queues388[j]=makebuf();
  for(auto& packet:packets388[j])packet.resize(slots388*864);
  OK(hipEventCreateWithFlags(&ready388[j],hipEventDisableTiming));
 }
 // Keep the routed reduction unchanged. Each rank evaluates a disjoint row range of shared gate/up.
 const unsigned first1328[]={0,96,224,256};
 // Keep both load frames unchanged, then distribute shared rows across the three resident workers.
 const bool split1328=seq!=0&&R2==1024&&groups773==4;
 const unsigned local1328=first1328[rank+1]-first1328[rank];
 if(split1328)fprintf(stderr,"ROWS1383 %u %u %u\n",frame1237,first1328[rank],local1328);
 auto gate386=[&](unsigned j){
  mark(0);
  auto& queue=queues388[j];
  auto data=packets388[j][rank].gpu;
  queues386<<<(max(slots388,N2/16+384)+255)/256,256>>>(joined385,queue,j*slots388,slots388);
  auto g=u;g.codes=code385;g.deltas=del385;
  g.routes=prefill_expert_assignments_view(queue,rows388,K,384,16);
  g.act_codes=(int8_t*)data;g.act_deltas=(float*)(data+slots388*local);g.act_sums=sm385;
  setenv("ALT310","1",1);enqueue_prefill_gate_up(fmt,g,nullptr);unsetenv("ALT310");
  if(split1328){
   auto a=sg,c=su;
   const unsigned offset=j*rows388+first1328[rank];
   a.rows=c.rows=local1328;
   a.codes=c.codes=code385+offset*H;
   a.deltas=c.deltas=del385+offset*H/32;
   run352(a,nullptr);run352(c,nullptr);
   auto tail=data+slots388*864;
   enqueue_swiglu_a8(a.out,c.out,local1328,I,10.f,(int8_t*)tail,(float*)(tail+local1328*I),ss385,nullptr);
  }else if(!overlap773){
  auto a=sg,c=su;a.rows=c.rows=rows388;
  a.codes=c.codes=code385+j*rows388*H;a.deltas=c.deltas=del385+j*rows388*H/32;
  run352(a,nullptr);run352(c,nullptr);
  enqueue_swiglu_a8(a.out,c.out,rows388,I,10.f,sc+j*rows388*I,sl+j*rows388*I/32,ss385,nullptr);
  }
  mark(0);
 };
 auto shared773=[&](unsigned j){
  mark(0);
  auto a=sg,c=su;a.rows=c.rows=R;
  a.codes=c.codes=code385+j*R*H;a.deltas=c.deltas=del385+j*R*H/32;
  run352(a,nullptr);run352(c,nullptr);
  enqueue_swiglu_a8(a.out,c.out,R,I,10.f,sc+j*R*I,sl+j*R*I/32,ss385,nullptr);
  auto sx=sd;sx.rows=R;sx.codes=sc+j*R*I;sx.deltas=sl+j*R*I/32;sx.out=shared385+j*R*O;run352(sx,nullptr);
  mark(0);
 };
 auto down386=[&](unsigned j){
  mark(8);
  auto p=packets388[j];
  auto x=p[0].gpu,y=p[1].gpu,z=p[2].gpu;
  cat331<<<slots388,128>>>((uint4*)x,(uint4*)y,(uint4*)z,(uint4*)cc,48,48,48);
  cat331<<<slots388,32>>>((uint4*)(x+slots388*768),(uint4*)(y+slots388*768),(uint4*)(z+slots388*768),(uint4*)dd,6,6,6);
  auto dv=d;dv.codes=cc;dv.deltas=dd;dv.out=raw385+j*slots388*O;
  dv.routes=prefill_expert_assignments_view(queues388[j],rows388,K,384,16);
  enqueue_prefill_down(fmt,dv,nullptr);
  if(!j){
   invert387<<<(N2+255)/256,256>>>(N2,joined385.entry_slots,wt385,inverse387,sorted387);
   order387<<<(N2+255)/256,256>>>(N2,joined385.order,inverse387);
  }
  if(split1328){
   for(unsigned peer=0;peer<3;peer++){
    unsigned n=first1328[peer+1]-first1328[peer],off=j*rows388+first1328[peer];
    auto tail=p[peer].gpu+slots388*864;
    async385(sc+off*I,tail,n*I);
    async385(sl+off*I/32,tail+n*I,n*I/8);
   }
  }
  if(!overlap773){
  auto sx=sd;sx.rows=rows388;sx.codes=sc+j*rows388*I;sx.deltas=sl+j*rows388*I/32;sx.out=shared385+j*rows388*O;run352(sx,nullptr);
  }
  if(j+1!=groups390){mark(8);return;}

  auto cv=comb;cv.shared=shared385;cv.raw=raw385;cv.weights=sorted387;cv.rows=R2;
  cv.order=joined385.order;cv.low_counts=joined385.low_counts;cv.out=out385;
  enqueue_combine(cv,nullptr);
  for(unsigned i=0;i<2;i++){
   auto dst=i?second:result;
   async385(dst,out385+i*extent773[0]*D,extent773[i]*D*4);
   if(extent773[i]<R)OK(hipMemsetAsync(dst+extent773[i]*D,0,(R-extent773[i])*D*4,nullptr));
  }
 };

 auto ck2_392=ck;
 auto ids2_392=ir;
 auto counts2_392=count;auto ixPrev403=ic359;
 if(!seq)fetch435=start1223();
 float *emb=nullptr,*kv435=nullptr;
 Packet327 rows435[3];
 unsigned queued773=0;
 auto slice773=[&](unsigned n){
  if(!early773||consumer377<5||consumer377>=13)return;
  if(!emb||!kv435||!ew773||n%16||queued773+n>2*R)exit(154);
  F16RowsView v{};v.weight_f8=ew773;v.width=v.x_stride=6144;v.count=v.out_stride=5*D;
  v.x=emb+queued773*6144;v.rows=n;v.out=kv435+queued773*5*D;
  enqueue_engram_group(v,nullptr);
  queued773+=n;
 };
 trace1220("prepare");

 // The controller supplies each lane's next mandatory score or checkpoint boundary.
 unsigned omit1312=0;
 if(seq && R==512 && real773[0]==R && real773[1]==R){
  unsigned remaining=262144;
  for(unsigned j=0;j<2;++j){
   unsigned stop=stops1315[j];
   if(stop<begins[j]+R||stop>262144||stop%512)return 248;
   remaining=min(remaining,stop-begins[j]-R);
  }
  if(remaining>=256)omit1312=min(19u,remaining/128-1);
 }
 expectedSkip1312=omit1312;
 fprintf(stderr,"PLAN1315 %u %u %u %u\n",frame1237,stops1315[0],stops1315[1],omit1312);
 std::future<void> ahead1345;
 for(consumer377=3;consumer377<=39;consumer377++){
 // Only deferred frames guarantee the next positions on both lanes.
 if(!rank && omit1312 && consumer377==39-omit1312-3){
  ahead1345=std::async(std::launch::async,[&]{
   auto start=chrono::steady_clock::now();
   for(unsigned j=0;j<2;++j){
    size_t hinted=0;
    auto f=fopen((req457[j]+".coldrows").c_str(),"rb");
    if(f){
     if(!fseeko(f,0,SEEK_END)){
      auto bytes=ftello(f);
      size_t stride=4+16*H+96,next=begins[j]+R;
      if(bytes>0 && bytes%stride==0 && next+R<=stops1315[j] && next+R<=size_t(bytes)/stride){
       size_t pos=4*(size_t(bytes)/stride)+16*H*next;
       const size_t len=size_t(R)*16*H;
       while(hinted<len){
        size_t n=std::min<size_t>(128*1024,len-hinted);
        if(posix_fadvise(fileno(f),pos+hinted,n,POSIX_FADV_WILLNEED)!=0)break;
        hinted+=n;
       }
      }
     }
     fclose(f);
    }
    fprintf(stderr,"AHEAD1345 %u %u %zu %.4f\n",frame1237,j,hinted,chrono::duration<double,milli>(chrono::steady_clock::now()-start).count());
   }
  });
 }
 if(consumer377>39-omit1312){
  if(consumer377<=20)return 250;
  window413();
  OK(hipMemset(ring,0,2*cap*528));
  snapshot464(consumer377);
  fprintf(stderr,"OMIT1312 %u %u %u\n",frame1237,consumer377,omit1312);
  continue;
 }
 struct Sample1322 {
  tcp_info tcp[2]{};
  rusage usage{};
  long long cpu=0;
 };
 auto sample1322=[&](){
  Sample1322 x;
  for(int port=0;port<2;port++)if(fd[port]>=0){
   socklen_t len=sizeof(tcp_info);
   if(getsockopt(fd[port],IPPROTO_TCP,TCP_INFO,&x.tcp[port],&len)||len<offsetof(tcp_info,tcpi_total_retrans)+sizeof(unsigned))exit(209);
  }
  timespec t{};
  if(getrusage(RUSAGE_THREAD,&x.usage)||clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t))exit(209);
  x.cpu=t.tv_sec*1000000LL+t.tv_nsec/1000;
  return x;
 };
 auto psi1344=[](const char* file){
  FILE* f=fopen(file,"r");
  if(!f)return -1LL;
  char line[256]={};
  char* pos=fgets(line,sizeof(line),f)?strstr(line,"total="):nullptr;
  fclose(f);
  return pos?atoll(pos+6):-1LL;
 };
 const bool sample1344=false;
 long long mem1344=0,io1344=0,cpu1344=0;
 if(sample1344){
  mem1344=psi1344("/proc/pressure/memory");
  io1344=psi1344("/proc/pressure/io");
  cpu1344=psi1344("/proc/pressure/cpu");
 }
 auto before1322=sample1322();

 auto begin773=chrono::steady_clock::now();
 if(consumer377==8||consumer377==14)window413();
 string prefix377=consumer377==3?"../expert335/site373":"../expert335/site377_"+to_string(consumer377);
 fprintf(stderr,"START773 %u %u %u %u\n",consumer377,rank,R,seed);
 cp373(a373,early368,R*96);cp373(b373,consumer377==3?buf:late373,R*96);


 if(consumer377==(early773?5:14)&&split){
  if(pos366!=begins[0]||R!=512||loopback||!split)return 185;
  auto before1223=chrono::steady_clock::now();
  auto [bytes,packed,q,k]=fetch435.get();
  fprintf(stderr,"WAIT1223 %u %.6f\n",seq,chrono::duration<double,std::milli>(chrono::steady_clock::now()-before1223).count());
  rows435[0].resize(bytes.size());packet=rows435;
  if(!rank){memcpy(packet[0].cpu,bytes.data(),bytes.size());io(0,0,true);}
  if(rank==1){io(0,0,false);io(1,0,true);}
  if(rank==2)io(1,0,false);
  auto allocStart1347=chrono::steady_clock::now();
  auto hits1347=hitsPool773;
  emb=alloc<float>(2*R*6144);kv435=alloc<float>(2*R*5*D);
  fprintf(stderr,"ALLOC1347 %u %zu %.6f\n",frame1237,hitsPool773-hits1347,chrono::duration<double,milli>(chrono::steady_clock::now()-allocStart1347).count());
  if(!seq){
   if(q.size()!=4*D||k.size()!=4*D||packed.empty())return 252;
   eq773=gpu(q);ek773=gpu(k);ew773=gpu(packed);
   for(void* ptr:vector<void*>{eq773,ek773,ew773})if(!retained773.insert(ptr).second)return 253;
   fprintf(stderr,"ENG773 packed %zu\n",packed.size()+8*D*sizeof(float));
  }else{
   if(!q.empty()||!k.empty()||!packed.empty()||!ew773)return 254;
   fprintf(stderr,"ENG773 reuse %u\n",seq);
  }
  packet=parts;
  enqueue_engram_rows_bf16(rows435[0].gpu,2*R*24,emb,nullptr);
 }
 if(consumer377==14&&split){
  if(queued773!=(early773?2*R:0)||!kv435||!emb)return 155;
  fprintf(stderr,"SLICES773 %u %u\n",seq,queued773);
  auto stamp=chrono::steady_clock::now();
  auto qw=eq773,kw=ek773;auto wf=ew773;
  Packet327 sums435[3];for(int j=0;j<3;j++)sums435[j].resize(2*R*4*(j==1?2:3)*3*4);
  OK(hipDeviceSynchronize());
  auto start=chrono::steady_clock::now();
  if(!early773){
  F16RowsView view{};view.weight_f8=wf;view.width=view.x_stride=6144;view.count=view.out_stride=5*D;
  view.x=emb;view.rows=2*R;view.out=kv435;
  enqueue_engram_group(view,nullptr);
  }
  partial435<<<2*R,4*32*(D/640)>>>(st,st2,kv435,qw,kw,(float*)sums435[rank].gpu,R,D);
  OK(hipDeviceSynchronize());transfer(sums435);
  finish435<<<2*R,256>>>(st,st2,kv435,(float*)sums435[0].gpu,(float*)sums435[1].gpu,(float*)sums435[2].gpu,R,D,strix::engram::inv_sqrt_hidden_of(H));
  OK(hipDeviceSynchronize());packet=parts;
  auto end=chrono::steady_clock::now();
  fprintf(stderr,"EG435 %u %f %f\n",rank,chrono::duration<double,milli>(end-stamp).count(),chrono::duration<double,milli>(end-start).count());
  auto release1347=chrono::steady_clock::now();
  auto spare1347=spare773;
  recycle773(emb);recycle773(kv435);
  fprintf(stderr,"RECYCLE1347 %u %zu %.6f\n",frame1237,spare773-spare1347,chrono::duration<double,milli>(chrono::steady_clock::now()-release1347).count());
 }
 if(consumer377==14&&!split){
  if(pos366!=begins[0]||R!=512||loopback)return 185;
  Packet327 p433[3];packet=p433;
  unsigned widths[]={1920,1280,1920},starts[]={0,1920,3200};
  if(split){
   for(int k=0;k<3;k++)p433[k].resize(size_t(8)*R*widths[k]*4);
   for(int j=0;j<2;j++)OK(hipMemcpy(p433[rank].cpu+j*R*D*16,j?st2:st,R*D*16,hipMemcpyDeviceToHost));
   if(rank==2)io(1,2,true);
   if(rank==1){io(0,1,true);io(1,2,false);io(0,2,true);}
   if(rank==0){io(0,1,false);io(0,2,false);}
  }
  if(rank==0||rank==3){
   using namespace strix::deepseek41;
   const char* path="../target1214.partial";
   auto mdl=validate_target(strix::deepseek41::read_file(path));
   EngramHasher hasher(mdl.engram);
   if(hasher.layers()!=2||hasher.columns()!=24||mdl.engram.layer_ids.at(1)!=14)return 186;
   vector<uint64_t> indices(48);
   FILE* file=fopen(path,"rb");if(!file)return 187;
   auto read=[&](uint64_t offset,void* dst,size_t size){
    if(fseeko(file,offset,SEEK_SET)||fread(dst,1,size,file)!=size)exit(188);
   };
   vector<float> q(4*H),k(4*H);
   read(62475599872ULL,q.data(),16*H);read(62475681792ULL,k.data(),16*H);
   vector<uint16_t> weight(6144*25600);
   read(62475763712ULL,weight.data(),2*weight.size());
   auto packed=pack_f16_as_f8(weight,6144);if(!packed)return 189;

   vector<uint8_t> bytes(2*R*24*264);
   for(unsigned t=0;t<2*R;t++){
    if(!(t%R)){hasher.reset();for(unsigned p=0;p<begins[t/R];p++)hasher.push(prev441[(t/R)*max457+p],indices);}
    hasher.push(token408[t],indices);
    for(unsigned c=0;c<24;c++){
     auto id=indices[24+c];if(id>=384016682)return 190;
     read(264333279232ULL+id*264,bytes.data()+(t*24+c)*264,264);
    }
   }
   fclose(file);
   auto rows=gpu(bytes);auto emb=alloc<float>(2*R*6144);auto kv=alloc<float>(2*R*25600);
   auto qw=gpu(q),kw=gpu(k),whole=alloc<float>(8*R*H);
   auto wf=gpu(*packed);
   if(split){
    for(int a=0;a<3;a++)OK(hipMemcpy2D(whole+starts[a],H*4,p433[a].cpu,widths[a]*4,widths[a]*4,8*R,hipMemcpyHostToDevice));
   }else for(int j=0;j<2;j++)cp373(whole+j*R*4*H,j?st2:st,R*H*16);
   enqueue_engram_rows_bf16(rows,2*R*24,emb,nullptr);
   F16RowsView view{};view.weight_f8=wf;view.width=view.x_stride=6144;view.count=view.out_stride=25600;
   view.x=emb;view.rows=2*R;view.out=kv;
   enqueue_engram_group(view,nullptr);
   enqueue_engram_inject(whole,kv,qw,kw,2*R,H,1e-20F,nullptr);
   OK(hipDeviceSynchronize());
   if(split){
    for(int a=0;a<3;a++)OK(hipMemcpy2D(p433[a].cpu,widths[a]*4,whole+starts[a],H*4,widths[a]*4,8*R,hipMemcpyDeviceToHost));
   }else for(int j=0;j<2;j++)cp373(j?st2:st,whole+j*R*4*H,R*H*16);
   for(void* ptr:vector<void*>{rows,emb,kv,qw,kw,whole,wf})OK(hipFree(ptr));
  }
  if(split){
   if(rank==0){io(0,2,true);io(0,1,true);}
   if(rank==1){io(0,2,false);io(1,2,true);io(0,1,false);}
   if(rank==2)io(1,2,false);
   for(int j=0;j<2;j++)OK(hipMemcpy(j?st2:st,p433[rank].cpu+j*R*D*16,R*D*16,hipMemcpyHostToDevice));
   packet=parts;
  }
 }
 if(consumer377==14){
  digest(st,4*R,D,S/640,D/640,"engA");digest(st2,4*R,D,S/640,D/640,"engB");
 }
 mix.stream=st;
 const bool regular773=consumer377!=8&&consumer377!=14&&consumer377!=20&&!(consumer377>=24&&consumer377%4==0);
 const bool store773=regular773&&!seq,hit773=regular773&&reuse773;
 auto binding773=std::tie(mix.fn,mix.base,mix.scale,fm.fn,fm.base,fm.scale,qnorm.weight,kweight,sinks,nn.weight,router.weight,router.bias,router.bias_image,nv.weight);
 static std::map<unsigned,decltype(std::make_tuple(mix.fn,mix.base,mix.scale,fm.fn,fm.base,fm.scale,qnorm.weight,kweight,sinks,nn.weight,router.weight,router.bias,router.bias_image,nv.weight))> small773;
 if(!seq&&consumer377==3)small773.clear();
 if(hit773){
  binding773=small773.at(consumer377);
 }else{
 file343=open1222((prefix377+"_343").c_str(),"rb");if(!file343)return 85;
 get343(fns);get343(base);get343(scale);get343(norm);get343(qn);get343(kn);fclose(file343);
 auto set373=[&](HcMixView& m){
  fn.clear();for(int k=0;k<96;k++)fn.insert(fn.end(),fns.begin()+k*H+S,fns.begin()+k*H+S+D);
  m.fn=gpu(fn);m.base=gpu(base);m.scale=gpu(scale);
 };
 set373(mix);
 if(store773){
  auto local773=alloc<float>(D);
  OK(hipMemcpy(local773,norm.data()+S,D*4,hipMemcpyHostToDevice));
  nv.weight=local773;
 }else{
  nv.weight=w;
  OK(hipMemcpy(w,norm.data()+S,D*4,hipMemcpyHostToDevice));
 }
 if(consumer377==20){
  file343=open1222((prefix377+"_344").c_str(),"rb");if(!file343)return 121;
  get343(sink);get343(cn);get343(ik);get343(ikn);
  if(fgetc(file343)!=EOF)return 122;fclose(file343);
  file343=open1222("../expert335/site405_single","rb");if(!file343)return 123;
  get343(cw363);if(fgetc(file343)!=EOF)return 124;fclose(file343);
  auto comp405=cv363;
  comp405.ratio=1;comp405.norm=gpu(cn);comp405.wk=gpu(ik);comp405.knorm=gpu(ikn);
  auto proj405=cu363;proj405.weight=gpu(cw363);
  auto cache405=alloc<unsigned char>(fullRows464*288),ix405=alloc<unsigned char>(fullRows464*68);
  lane457=fullOffset464;window413();history413(cache405,ix405,1);
  comp405.kv_cache=cache405;comp405.idx_cache=ix405;
  auto spans405=warm_tp3::plan(pos366,R,1);
  Packet327 rows405[3];
  if(split)for(unsigned k=0;k<3;k++)rows405[k].resize(spans405[k].packet_bytes());
  for(int pass=0;pass<1;pass++){
   selective405=false;
   unsigned lo=selective405?spans405[rank].compress_first:0;
   unsigned n=selective405?spans405[rank].compress_rows:R;
   auto prep405=[&](int j){
    nv.mixes=j?b373:a373;nv.hc_stream=j?st2:st;
    if(split){
     hipLaunchKernelGGL((hcc::mix_partial_kernel<hc_spec>),dim3(4*D/640,(R+hcc::mix_tile-1)/hcc::mix_tile),dim3(800),0,0,nv.hc_stream,mix.fn,D,R,4*D/640,(float*)mp[j][rank].gpu);
     partial340<<<R,D/20>>>(nv,(float*)mp[j][rank].gpu+R*(D/640)*100);
    }
   };
   auto finish405=[&](int j){
    if(split){
     auto x=ap[j];
     cat340<<<n,256>>>((float*)x[0].gpu+lo*1920,(float*)x[1].gpu+lo*1280,(float*)x[2].gpu+lo*1920,sub,640);
    }else{
     prep405(j);mix.stream=nv.hc_stream;mix.out=j?mixLast:mixFirst;
     nv.out=sub;nv.codes=nullptr;nv.deltas=nullptr;
     direct419(mix);enqueue_norm(nv,nullptr);
    }
    proj405.x=sub;proj405.rows=n;
    projection1379::more1382(proj405,nullptr,frame1237,consumer377,j,2);
    unsigned base=j*R;
    comp405.kv_cache=cache405+j*fullOffset464*288;comp405.idx_cache=ix405+j*fullOffset464*68;comp405.rows=n;comp405.rope=rp+base+lo;comp405.pos=pos+base+lo;
    attn::hip::enqueue_compress(comp405,nullptr);
    if(selective405){
     unsigned slot=begins[j]+j*fullOffset464+lo;
     auto dst=rows405[rank].gpu;
     OK(hipMemcpyAsync(dst,cache405+slot*288,n*288,hipMemcpyDeviceToDevice,nullptr));
     OK(hipMemcpyAsync(dst+n*288,ix405+slot*68,n*68,hipMemcpyDeviceToDevice,nullptr));
     OK(hipDeviceSynchronize());
     exchange(rows405);
     for(unsigned k=0;k<3;k++)if(k!=rank){
      unsigned t=begins[j]+j*fullOffset464+spans405[k].compress_first,c=spans405[k].compress_rows;
      auto src=rows405[k].gpu;
      OK(hipMemcpyAsync(cache405+t*288,src,c*288,hipMemcpyDeviceToDevice,nullptr));
      OK(hipMemcpyAsync(ix405+t*68,src+c*288,c*68,hipMemcpyDeviceToDevice,nullptr));
     }
    }
   };
   for(int i=0;i<1;i++){
    idx=0;
    for(unsigned j=0;j<2;j++)OK(hipMemset(cache405+(begins[j]+j*fullOffset464)*288,0x31+pass,(R+1)*288));
    for(unsigned j=0;j<2;j++)OK(hipMemset(ix405+(begins[j]+j*fullOffset464)*68,0x51+pass,(R+1)*68));
    OK(hipDeviceSynchronize());
    auto start405=chrono::steady_clock::now();
    if(split){
     prep405(0);OK(hipDeviceSynchronize());prep405(1);
     transfer(mp[0]);nv.mixes=a373;emit(0);
     transfer(mp[1]);nv.mixes=b373;emit(1);
     transfer(ap[0]);
    }
    finish405(0);
    if(split)transfer(ap[1]);
    finish405(1);OK(hipDeviceSynchronize());
    if(i>=2)fprintf(stderr,"CACHE773 %u %u %u %u %u %d %.6f\n",unsigned(selective405),rank,R,seed,odd366,i,chrono::duration<double,milli>(chrono::steady_clock::now()-start405).count()/2);
   }
   for(unsigned j=0;j<2;j++){
    unsigned t=begins[j]+j*fullOffset464+R;
    unsigned char tmp[288];
    OK(hipMemcpy(tmp,cache405+t*288,288,hipMemcpyDeviceToHost));
    for(auto x:tmp)if(x!=0x31+pass)return 125;
    OK(hipMemcpy(tmp,ix405+t*68,68,hipMemcpyDeviceToHost));
    for(unsigned k=0;k<68;k++)if(tmp[k]!=0x51+pass)return 126;
   }
   digest(cache405+pos366*288,R,288,0,1,"firstKV");
   digest(cache405+(begins[1]+fullOffset464)*288,R,288,0,1,"lastKV");
   digest(ix405+pos366*68,R,68,0,1,"firstIX");
   digest(ix405+(begins[1]+fullOffset464)*68,R,68,0,1,"lastIX");
   digest(ck,halfRows464,288,0,1,"retainedKV");
   digest(ic359,halfRows464,68,0,1,"retainedIX");
  }
  file343=open1222("../expert335/index427","rb");if(!file343)return 175;
  get343(n361);get343(nq361);get343(qw361);get343(ww361);
  if(fgetc(file343)!=EOF||n361!=norm||nq361!=qn)return 176;
  fclose(file343);
  qv361.weight=gpu(qw361);wv361.weight=gpu(ww361);
  qnorm.weight=gpu(qn);kweight=gpu(kn);sinks=gpu(sink);
   auto replace373=[&](Q8A8View& dst,string name,unsigned h,unsigned width,unsigned start,unsigned count){

  auto nw=proj(name,h,width,start,count,!reuse773);
  dst.weight=nw.weight;dst.scales=nw.scales;if(nw.out)OK(hipFree((void*)nw.out));
 };
 replace373(qa,"wq_a",1280,H,0,1280);replace373(kv,"wkv",512,H,0,512);
 replace373(qb,"wq_b",32768,1280,fg*4096,ng*4096);
 replace373(oa,"wo_a",8192,4096,fg*1024,ng*1024);
 replace373(z,"wo_b",5120,8192,offsetB,wo);

  for(unsigned j=0;j<2;j++)OK(hipMemset(cache405+(begins[j]+j*fullOffset464+R)*288,0,288));
  for(unsigned j=0;j<2;j++)OK(hipMemset(ix405+(begins[j]+j*fullOffset464+R)*68,0,68));
  ck=cache405;ic359=ix405;
  ir=alloc<unsigned>(T*512);count=alloc<unsigned>(T);
  OK(hipMemset(ir,255,T*512*4));

  selective405=false;overlap377=false;idx=0;
  for(unsigned j=0;j<2;j++){
   nv.mixes=j?b373:a373;nv.hc_stream=j?st2:st;
   mix.stream=nv.hc_stream;mix.out=j?mixLast:mixFirst;
   // Compression already consumed the full input. A deferred frame never queries
   // this window, and its successor restores exactly the final 128 positions.
   const unsigned keep1325=omit1312==19?128:R, off1325=R-keep1325;
   if(!split || R!=512 || keep1325%tile || kv.out_stride!=512)return 246;
   cat340<<<keep1325,256>>>((float*)ap[j][0].gpu+off1325*1920,(float*)ap[j][1].gpu+off1325*1280,(float*)ap[j][2].gpu+off1325*1920,sub,640);
   enqueue_quantize_a8(sub,H,keep1325,codes,deltas,totalSums,nullptr);
   qa.codes=kv.codes=codes;qa.deltas=kv.deltas=deltas;
   if(omit1312==19){
    auto tail1325=kv;
    tail1325.rows=keep1325;
    tail1325.out=kv.out+off1325*512;
    run352(tail1325,nullptr);
    for(unsigned i=off1325;i<R;i+=tile)insert362(j,i);
    OK(hipDeviceSynchronize());
    fprintf(stderr,"TAIL1325 %u %u %u %u\n",frame1237,j,off1325,keep1325);
    continue;
   }
   run352(qa,nullptr);run352(kv,nullptr);enqueue_norm(qnorm,nullptr);
   unsigned base=j*R;bool sent1353=false;
   if(!naturalRows773(j,1)){
   const bool tiny773=localTile773(j);
   const unsigned first773=tiny773?0:source773?offsets773[rank]:0,last773=tiny773?64:source773?offsets773[rank+1]:R;
   {
    if(last773>R||first773>=last773||first773%64||last773%64)exit(154);
    qv361.x=qa.out+first773*1280;wv361.x=sub+first773*H;qv361.rows=wv361.rows=last773-first773;
    qv361.out=iq359+(base+first773)*4096;wv361.out=iw359+(base+first773)*32;
    projection1379::project(qv361,wv361,frame1237,consumer377,j);
    fprintf(stderr,"INDEX1352 %u %u %u %u %u %u %u\n",frame1237,consumer377,j,first773,last773,R,unsigned(tiny773));
   }
   for(unsigned off=first773;off<last773;off+=64){
    unsigned t=base+off;
    attn::hip::SelectView sel{};sel.rows=64;sel.ratio=1;sel.max_count=begins[j]+R;sel.topk=512;
    sel.block_size=8;sel.cand_blocks=2048;sel.pool=attn::Pool::candidate_source;
    sel.pos=pos+t;sel.scores=scores427;sel.keys=keys427;sel.idx=ir+t*512;sel.idx_count=count+t;
    sel.candidates=cand427+base*(max457/8)+off*((begins[j]+R)/8);
    {
     attn::hip::IndexView v{};v.rows=64;v.ratio=1;v.max_count=begins[j]+R;
     v.q=iq359+t*4096;v.w=iw359+t*32;v.rope=rp+t;v.pos=pos+t;v.idx_cache=ic359+j*lane457*68;
     v.scores=scores427;v.qprep=prep359;
     attn::hip::enqueue_index_scores(v,nullptr);attn::hip::enqueue_select(sel,nullptr);
    }
   }
   if(source773&&!tiny773){selectedRows773(base,true);sent1353=true;}
   }
   if(!sent1353)run352(qb,nullptr);setbuf(j);attend(j);OK(hipDeviceSynchronize());
   projectOut(j);OK(hipDeviceSynchronize());
   digest(att,R,hw,fg,ng,j?"lateAttention":"earlyAttention");
   digest(z.out,R,wo,offsetB/640,wo/640,j?"lateProjection":"earlyProjection");
  }
  if(omit1312!=19){
  OK(hipMemcpy(indices.data(),ir,T*512*4,hipMemcpyDeviceToHost));
  OK(hipMemcpy(counts.data(),count,T*4,hipMemcpyDeviceToHost));
  for(unsigned t=0;t<T;t++){
   if(short773&&real773[t/R]<=64&&t%R>=64){
    if(counts[t]||real773[t/R]>t%R)return 246;
    for(unsigned k=0;k<512;k++)if(indices[t*512+k])return 247;
    continue;
   }
   if(counts[t]!=min(begins[t/R]+t%R+1,512u))return 177;
   for(unsigned k=0;k<counts[t];k++){
    auto id=indices[t*512+k];
    if(id>begins[t/R]+t%R||(k&&id<=indices[t*512+k-1]))return 178;
   }
  }
  for(unsigned j=0;j<2;j++){
   const unsigned stride=(begins[j]+R)/8;
   digest(cand427+j*R*(max457/8)+offsets773[rank]*stride,offsets773[rank+1]-offsets773[rank],stride,j*3+rank,1,"candidateBlocks");
  }
  digest(ir,T,512,0,1,"selected");digest(count,T,1,0,1,"visible");
  digest(ring,cap,528,0,1,"localWindow");
  }
 }else{
 qnorm.weight=gpu(qn);kweight=gpu(kn);
 file343=open1222((prefix377+"_344").c_str(),"rb");if(!file343)return 86;
 get343(sink);
 if((consumer377==8||consumer377==14)){
  if(consumer377==14){
   compressed.resize(halfRows464*288);indexCache.resize(halfRows464*68);
   ck2_392=ck;ids2_392=ir;counts2_392=count;ixPrev403=ic359;
  }
  for(const void* ptr:vector<const void*>{cv363.norm,cv363.wk,cv363.knorm,cu363.weight,cg363.weight,qv361.weight,wv361.weight,prev365})OK(hipFree((void*)ptr));
  get343(cn);get343(ik);get343(ikn);
  if(fgetc(file343)!=EOF)return 103;
  cv363.norm=gpu(cn);cv363.wk=gpu(ik);cv363.knorm=gpu(ikn);
  ck=gpu(compressed);ic359=gpu(indexCache);history413(ck,ic359,2);
  ir=alloc<unsigned>(T*512);count=alloc<unsigned>(T);
  OK(hipMemset(ir,255,T*512*4));OK(hipMemcpy(count,counts.data(),T*4,hipMemcpyHostToDevice));
  prev365=gpu(prior365);
  drop393(compressed);drop393(indexCache);
  digest(ck,halfRows464,288,0,1,"seedKV");
 }
 fclose(file343);sinks=gpu(sink);
 if((consumer377==8||consumer377==14)){
  file343=open1222(consumer377==14?"../expert335/site403_comp363":"../expert335/site392_comp363","rb");if(!file343)return 104;
  get343(cw363);get343(gw363);if(fgetc(file343)!=EOF)return 105;fclose(file343);
  cu363.weight=gpu(cw363);cg363.weight=gpu(gw363);
  file343=open1222(consumer377==14?"../expert335/site403_site361":"../expert335/site392_site361","rb");if(!file343)return 106;
  get343(n361);get343(nq361);get343(qw361);get343(ww361);
  if(fgetc(file343)!=EOF||n361!=norm||nq361!=qn)return 107;fclose(file343);
  qv361.weight=gpu(qw361);wv361.weight=gpu(ww361);
 }
 }
 if(consumer377>=24&&consumer377%4==0){
  file343=open1222(("../expert335/index432_"+to_string(consumer377)).c_str(),"rb");if(!file343)return 181;
  get343(n361);get343(nq361);get343(qw361);get343(ww361);
  if(fgetc(file343)!=EOF||n361!=norm||nq361!=qn)return 182;
  fclose(file343);
  OK(hipFree((void*)qv361.weight));OK(hipFree((void*)wv361.weight));
  qv361.weight=gpu(qw361);wv361.weight=gpu(ww361);
  OK(hipMemset(ir,255,T*512*4));OK(hipMemset(count,0,T*4));
 }
 file343=open1222((prefix377+"_350").c_str(),"rb");if(!file343)return 87;
 get343(fns);get343(base);get343(scale);get343(norm);get343(gateweight);get343(bias);get343(img);fclose(file343);
 set373(fm);nn.weight=gpu(norm);router.weight=gpu(gateweight);router.bias=gpu(bias);router.bias_image=gpu(img);
 if(store773){
  if(!small773.emplace(consumer377,binding773).second)return 157;
  for(const void* addr:vector<const void*>{mix.fn,mix.base,mix.scale,fm.fn,fm.base,fm.scale,qnorm.weight,kweight,sinks,nn.weight,router.weight,router.bias,router.bias_image,nv.weight})
   if(!addr||!retained773.insert((void*)addr).second)return 158;
 }
 }
 if(consumer377==39){
  if(small773.size()!=30)return 159;
  fprintf(stderr,"SMALL773 %u %zu %d\n",seq,small773.size(),int(reuse773));
 }
 auto replace373=[&](Q8A8View& dst,string name,unsigned h,unsigned width,unsigned start,unsigned count){

  auto nw=proj(name,h,width,start,count,!reuse773);
  dst.weight=nw.weight;dst.scales=nw.scales;if(nw.out)OK(hipFree((void*)nw.out));
 };
 if(consumer377!=20){
 replace373(qa,"wq_a",1280,H,0,1280);replace373(kv,"wkv",512,H,0,512);
 replace373(qb,"wq_b",32768,1280,fg*4096,ng*4096);
 replace373(oa,"wo_a",8192,4096,fg*1024,ng*1024);
 replace373(z,"wo_b",5120,8192,offsetB,wo);
 }
 if(!split||I!=2304||R!=512)return 156;
 if(consumer377==3){
  OK(hipFree(sg.out));OK(hipFree(su.out));
  sg=proj("w1",I,H,0,I);su=proj("w3",I,H,0,I);
 }else{
  replace373(sg,"w1",I,H,0,I);replace373(su,"w3",I,H,0,I);
 }
 replace373(sd,"w2",H,I,off,O);
 if(consumer377!=20&&consumer377!=8&&consumer377!=14)window413();
 input369[1]=late373;
 auto prevMix=[&](int j){return j?b373:a373;};
 auto prep373=[&](int j){mark(1);
  nv.mixes=prevMix(j);auto stream=j?st2:st;

  nv.hc_stream=stream;
  if(split){
   hipLaunchKernelGGL((hcc::mix_partial_kernel<hc_spec>),dim3(4*D/640,(R+hcc::mix_tile-1)/hcc::mix_tile),dim3(800),0,0,stream,mix.fn,D,R,4*D/640,(float*)mp[j][rank].gpu);
   partial340<<<R,D/20>>>(nv,(float*)mp[j][rank].gpu+R*(D/640)*100);
  }
 mark(1);};
 auto emit373=[&](int j){nv.mixes=prevMix(j);emit(j);};
 double stamp375[12];int step375;auto tick375=[&](){stamp375[step375++]=chrono::duration<double,milli>(chrono::steady_clock::now().time_since_epoch()).count();};
 const bool fast1340=seq!=0;
 auto att373=[&](){
  if(consumer377!=20){
  prep373(0);OK(hipDeviceSynchronize());prep373(1);
  if(split){
   slice773(16);transfer(mp[0]);emit373(0);slice773(16);transfer(mp[1]);emit373(1);slice773(32);transfer(ap[0]);tick375();
  }
  nv.mixes=a373;finish(0);
  if(split&&!overlap398)transfer(ap[1]);
  nv.mixes=b373;finish(1);
  }
  if(split){
  if(fast1340&&consumer377!=20){
   if(!overlap377||rank>=3||activation367||loopback)return abort();
   // Finish(1) writes pa[1]. Fence just those writes before its CPU readers.
   OK(hipEventRecord(ready362,nullptr));
   tick375();
   projectOut(0);
   prepRoute(0,bundle);
   OK(hipEventSynchronize(ready362));
   auto p=pa[1];
   // One reader per socket. The hub owns only bundle[1] during prepRoute.
   // Each leaf uploads pa[1] before bundle, independent of its receive path.
   thread up1340,rxLeft1340,rxRight1340;
   if(rank!=1)up1340=thread([&]{move353(p,rank/2,rank,true);});
   thread next1340([&]{
    if(rank==1){
     thread left([&]{move353(p,0,1,true);});
     thread right([&]{move353(p,1,1,true);});
     thread back([&]{
      move353(p,1,2,false);
      rxRight1340=thread([&]{move353(bundle,1,2,false);});
      left.join();move353(p,0,2,true);
     });
     move353(p,0,0,false);
     rxLeft1340=thread([&]{move353(bundle,0,0,false);});
     right.join();move353(p,1,0,true);back.join();
    }else{
     move353(p,rank/2,1,false);move353(p,rank/2,2-rank,false);
    }
   });
   OK(hipDeviceSynchronize());
   tick375();
   thread routes1340;
   if(rank!=1){
    up1340.join();
    routes1340=thread([&]{move353(bundle,rank/2,rank,true);});
   }
   next1340.join();
   packet=p;z.out=obLast;setbuf(1);
   startHalf(rank==2?1:0,true);startHalf(rank==2?0:1,false);
   if(rank==2)join326<<<(R*wo+255)/256,256>>>(z.out,upper,R*wo);
   if(rank==1){rxLeft1340.join();rxRight1340.join();}else routes1340.join();
   prepRoute(1,extra);
   fprintf(stderr,"EARLY1340 %u %u\n",frame1237,consumer377);
  }else{
tick375();   if(consumer377!=20)projectOut(0);prepRoute(0,bundle);OK(hipDeviceSynchronize());
tick375();   if(consumer377!=20)projectOut(1);prepRoute(1,extra);if(!overlap377)sendRoute(bundle);
  }
tick375();   selectRoute(bundle);OK(hipDeviceSynchronize());
   slice773(64);
   thread forward([&]{sendRoute(extra);});
   if(early381&&rank==1){
    snapshot368();
    if(!pair385)gate(u,b,comb,0);
   }
   replyRoute(0);
   if(compact379&&rank!=1&&!pair385)gate(u,b,comb,0);
   forward.join();
   selectRoute(extra);
   if(!compact379||rank==1)OK(hipDeviceSynchronize());
  }else{
   if(consumer377!=20){projectOut(0);projectOut(1);}route(0);route(1);OK(hipDeviceSynchronize());
  }
 };
 const bool staged468=rank==2&&!seq;
 auto middle773=chrono::steady_clock::now();
 if(consumer377==20&&omit1312==19){
  snapshot464(consumer377);
  OK(hipDeviceSynchronize());
  fprintf(stderr,"KVONLY1319 %u %u\n",seq,consumer377);
 }else{
 for(int pass377=0;pass377<1;pass377++){
 overlap377=split&&consumer377!=20;compact379=split;early381=split;alt383=split;bool alt390=split&&((pass377+seed+consumer377)%2);pair385=split;overlap398=split&&(consumer377==8||consumer377==14);
 groups390=groups773;
 rows388=R2/groups390;slots388=N2/groups390;
 if(rows388%32||slots388*groups390!=N2||rows388>R||slots388>N)return 101;
 if(rank>=3||rows388!=256||I!=2304||overlap773)return 245;
 for(unsigned j=0;j<groups390;j++)for(unsigned peer=0;peer<3;peer++){
  auto& p=packets388[j][peer];
  p.n=slots388*864+(split1328?(first1328[peer+1]-first1328[peer])*I*9/8:0);
  if(p.n>p.cap773)return 244;
 }
 fprintf(stderr,"ORDER1338 %u %u %u\n",frame1237,consumer377,unsigned(fast1338));
 fprintf(stderr,"ORDER1340 %u %u %u\n",frame1237,consumer377,unsigned(fast1340));
 fprintf(stderr,"ORDER1342 %u %u %u\n",frame1237,consumer377,unsigned(fast1342));
 fprintf(stderr,"ORDER1328 %u %u %u\n",frame1237,consumer377,unsigned(split1328));
 for(int i=0;i<(false?8:1);i++){
  idx=0;
  auto begin=chrono::steady_clock::now();
  loopback=false;step375=0;tick375();att373();
tick375();
  if(pair385){
   if(rank!=1)replyRoute(1);
   if(rank==1)async385(late373,buf,R*(96+5760+48));
   if(rank==1)replyRoute(1);
   OK(hipDeviceSynchronize());
   gate385();
   // Dense resident banks use the original router IDs directly.
   u.gate=v.gate=load369(0,u.expert_stride_bytes);
   u.up=v.up=load369(1,u.expert_stride_bytes);
   if(!staged468)d.weights=load369(2,d.expert_stride_bytes);
   for(unsigned j=0;j<groups390;j++){
    gate386(j);
    OK(hipEventRecord(ready388[j],nullptr));
   }
   // All four packet-ready events precede these local-only launches.
   if(overlap773)for(unsigned j=0;j<2;j++)shared773(j);
   if(staged468){
    OK(hipDeviceSynchronize());

    d.weights=load369(2,d.expert_stride_bytes);
   }
   tick375();
   double wait773=0,net773=0;
   for(unsigned j=0;j<groups390;j++){
    auto t0=chrono::steady_clock::now();
    OK(hipEventSynchronize(ready388[j]));
    auto t1=chrono::steady_clock::now();
    exchange(packets388[j],true);
    auto t2=chrono::steady_clock::now();
    wait773+=chrono::duration<double,milli>(t1-t0).count();
    net773+=chrono::duration<double,milli>(t2-t1).count();
    down386(j);
    if(j==0||j==groups390/2)tick375();
   }
   enqueue_hc_expand(result,residual368,(HcMix*)early368,R,D,first373,nullptr);
   enqueue_hc_expand(second,state,(HcMix*)late373,R,D,last373,nullptr);mark(8);
   fprintf(stderr,"WIRE773 %u %u %u %.6f %.6f\n",seq,consumer377,groups390,wait773,net773);
  }else{
  if(early381&&rank==1){
   OK(hipMemcpyAsync(late373,buf,R*(96+5760+48),hipMemcpyDeviceToDevice,nullptr));
   gate(v,b2,co,1);
   replyRoute(1);
   tick375();
  }else{
   if(!compact379||rank==1)gate(u,b,comb,0);
   if(split)replyRoute(1);
   OK(hipMemcpyAsync(late373,buf,R*(96+5760+48),hipMemcpyDeviceToDevice,nullptr));
   OK(hipDeviceSynchronize());
   tick375();gate(v,b2,co,1);
  }
  if(split)transfer(parts);
  else{
   OK(hipDeviceSynchronize());

   d.weights=load369(2,d.expert_stride_bytes);
  }
tick375();  mark(8);down(u,parts,comb);
  enqueue_hc_expand(result,residual368,(HcMix*)early368,R,D,first373,nullptr);mark(8);
  if(split)transfer(other);
tick375();  mark(8);down(v,other,co);
  enqueue_hc_expand(second,state,(HcMix*)late373,R,D,last373,nullptr);mark(8);
  }
  OK(hipDeviceSynchronize());
  tick375();
  if(split){
   string record="PHASE773 "+to_string(consumer377)+" "+to_string(alt390)+" "+to_string(rank)+" "+to_string(R)+" "+to_string(seed)+" "+to_string(i);
   for(int j=1;j<step375;j++)record+=" "+to_string(stamp375[j]-stamp375[j-1]);
   fprintf(stderr,"%s\n",record.c_str());
  }
  log395:
  if(i>=2&&i<7)fprintf(stderr,"LAYER773 %u %u %u %u %u %u %d %.6f\n",consumer377,unsigned(alt390),rank,R,seed,odd366,i,chrono::duration<double,milli>(chrono::steady_clock::now()-begin).count()/2);
  if(i>=2&&i<7&&split){
   float ms[12]={};
   for(int t=0;t<idx;t+=2){
    if(t+1>=idx||stage[t]!=stage[t+1]||stage[t]>=12)exit(74);
    float delta=0;OK(hipEventElapsedTime(&delta,ticks[t],ticks[t+1]));
    ms[stage[t]]+=delta/2;
   }
   string record="GPU773 "+to_string(consumer377)+" "+to_string(alt390)+" "+to_string(rank)+" "+to_string(R)+" "+to_string(seed)+" "+to_string(i);
   for(auto v:ms)record+=" "+to_string(v);
   fprintf(stderr,"%s\n",record.c_str());
  }
  loopback=false;
 }
 if((consumer377==8||consumer377==14)){
  unsigned valid=0;OK(hipMemcpy(&valid,cv363.state_valid_out,4,hipMemcpyDeviceToHost));
  if(valid!=odd366)return 108;
  if(valid)digest(cv363.state_out,1,1024,0,1,"pending");
  digest(ck2_392,halfRows464,288,0,1,"sourceKV");
  digest(ids2_392,T,512,0,1,"sourceIDs");digest(counts2_392,T,1,0,1,"sourceCounts");
  digest(ic359,halfRows464,68,0,1,"newIndexCache");
  OK(hipMemcpy(indices.data(),ir,T*512*4,hipMemcpyDeviceToHost));
  OK(hipMemcpy(counts.data(),count,T*4,hipMemcpyDeviceToHost));
  for(unsigned t=0;t<T;t++){
   if(counts[t]!=min((begins[t/R]+t%R+1)/2,512u))return 109;
   for(unsigned k=0;k<counts[t];k++){
    unsigned x=indices[t*512+k];
    if(x>=(begins[t/R]+t%R+1)/2||(k&&x<=indices[t*512+k-1]))return 110;
   }
  }
 }
 if(consumer377>=24&&consumer377%4==0){
  OK(hipMemcpy(indices.data(),ir,T*512*4,hipMemcpyDeviceToHost));
  OK(hipMemcpy(counts.data(),count,T*4,hipMemcpyDeviceToHost));
  for(unsigned t=0;t<T;t++){
   if(short773&&real773[t/R]<=64&&t%R>=64){
    if(counts[t]||real773[t/R]>t%R)return 246;
    for(unsigned k=0;k<512;k++)if(indices[t*512+k])return 247;
    continue;
   }
   if(counts[t]!=min(begins[t/R]+t%R+1,512u))return 183;
   for(unsigned k=0;k<counts[t];k++){
    auto id=indices[t*512+k];
    if(id>begins[t/R]+t%R||(k&&id<=indices[t*512+k-1]))return 184;
   }
  }
  for(unsigned j=0;j<2;j++){
   const unsigned stride=(begins[j]+R)/8;
   digest(cand427+j*R*(max457/8)+offsets773[rank]*stride,offsets773[rank+1]-offsets773[rank],stride,j*3+rank,1,"retainedCandidates");
  }
 }
 if(consumer377==14)digest(ixPrev403,halfRows464,68,0,1,"sourceIndex");
 if(consumer377>=9&&consumer377!=14)digest(ic359,consumer377>=20?fullRows464:halfRows464,68,0,1,"retainedIndex");
 digest(ck,consumer377>=20?fullRows464:halfRows464,288,0,1,"afterCache373");
 digest(ir,T,512,0,1,"afterIndex373");digest(count,T,1,0,1,"afterCount373");
 digest(first373,4*R,D,S/640,D/640,"earlyPost373");digest(last373,4*R,D,S/640,D/640,"latePost373");
 digest(early368,R,96+5760+48,0,1,"earlyRouter373");digest(late373,R,96+5760+48,0,1,"lateRouter373");
 digest(obFirst,R,wo,offsetB/640,wo/640,"earlyOut373");digest(z.out,R,wo,offsetB/640,wo/640,"lateOut373");
 digest(qb.out,R,ng*4096,fg,ng,"qb373");digest(att,R,hw,fg,ng,"att373");
 snapshot464(consumer377);
 digest(ring,cap,528,0,1,"window373");
 digest(result,R,D,S/640,D/640,"earlyExpert373");digest(second,R,D,S/640,D/640,"lateExpert373");

 OK(hipDeviceSynchronize());
 } // schedule
 } // full attention and expert path
 if(!store773&&!hit773){
  auto before1349=spare773;
  auto time1349=chrono::steady_clock::now();
  for(const void* ptr:vector<const void*>{mix.fn,mix.base,mix.scale,fm.fn,fm.base,fm.scale,qnorm.weight,kweight,sinks,nn.weight,router.weight,router.bias,router.bias_image})recycle773((void*)ptr);
  fprintf(stderr,"POOL1349 %u %u %zu %.6f\n",frame1237,consumer377,spare773-before1349,chrono::duration<double,milli>(chrono::steady_clock::now()-time1349).count());
 }

 std::swap(first373,st);std::swap(last373,st2);
 auto end773=chrono::steady_clock::now();
 auto after1322=sample1322();
 for(int port=0;port<2;port++)if(fd[port]>=0){
  auto &x=before1322.tcp[port], &y=after1322.tcp[port];
  fprintf(stderr,"LINK1322 %u %u %d %u %u %u %u %u %lld %ld %ld %ld\n",
   frame1237,consumer377,port,y.tcpi_total_retrans-x.tcpi_total_retrans,y.tcpi_total_retrans,y.tcpi_rtt,y.tcpi_rto,y.tcpi_snd_cwnd,
   after1322.cpu-before1322.cpu,after1322.usage.ru_nivcsw-before1322.usage.ru_nivcsw,after1322.usage.ru_nvcsw-before1322.usage.ru_nvcsw,after1322.usage.ru_majflt-before1322.usage.ru_majflt);
 }

 if(sample1344&&consumer377!=20){
  auto psiM=psi1344("/proc/pressure/memory"),psiI=psi1344("/proc/pressure/io"),psiC=psi1344("/proc/pressure/cpu");
  int busy=-1;
  auto f=fopen(rank==0?"/sys/class/drm/card1/device/gpu_busy_percent":"/sys/class/drm/card0/device/gpu_busy_percent","r");
  if(f){if(fscanf(f,"%d",&busy)!=1)busy=-1;fclose(f);}
  float span=0,work=0;
  if(idx>1){
   OK(hipEventElapsedTime(&span,ticks[0],ticks[idx-1]));
   for(int k=0;k+1<idx;k+=2){
    float delta=0;OK(hipEventElapsedTime(&delta,ticks[k],ticks[k+1]));work+=delta;
   }
  }
  fprintf(stderr,"PRESS1344 %u %u %lld %lld %lld %d %.5f %.5f %d\n",frame1237,consumer377,psiM-mem1344,psiI-io1344,psiC-cpu1344,busy,span,work,idx);
 }
 fprintf(stderr,"MIX1218 %u %u %u %u\n",seq,consumer377,rank,compact1217);
 fprintf(stderr,"TIME773 %u %u %.4f %.4f\n",seq,consumer377,chrono::duration<double,milli>(middle773-begin773).count(),chrono::duration<double,milli>(end773-middle773).count());
 }

 {
 trace1220("layers");
  consumer377=40;
  constexpr unsigned V=129280,B=2;
  for(unsigned j=0;j<2;j++){
   auto disk=disks[j];if(!begins[j]){if(disk)return 201;continue;}
   if(!j)fprintf(stderr,"READ773 %u %.6f\n",seq,read773);
   if(sharedPrefix773){
    if(cursors773[j]!=size773||fclose(disk))return 201;
    continue;
   }

   if(ftello(disk)!=off_t(begins[j])*894+38*128*528)return 201;

   auto offset773=ftello(disk);
   if(fseeko(disk,0,SEEK_END)||ftello(disk)!=offset773)return 201;
   fclose(disk);
  }
  fprintf(stderr,"NATURAL773 %u %u %u\n",seq,unsigned(useNatural773),bypass773);
  fprintf(stderr,"SHORT773 %u %u %u\n",seq,unsigned(short773),trimmed773);
  fprintf(stderr,"RELAY773 %u %u %u\n",seq,unsigned(pipeline773),relays773);
  fprintf(stderr,"POOLIO773 %u %u %u\n",seq,unsigned(pooled773),exchanges773);
  const unsigned widths[3]={1920,1280,1920},offsets[3]={0,1920,3200};
  const unsigned vocab[3]={43136,43008,43136},start[3]={0,43136,86144};
  unsigned words=split?vocab[rank]:V,base438=split?start[rank]:0;
  vector<float> host(B*V);
  if(!omit1312){
  auto full=alloc<float>(B*H*4),out=alloc<float>(B*H);
  auto last=alloc<float>(B*D*4);auto mixes=alloc<HcMix>(B);
  for(unsigned j=0;j<B;j++){
   cp373(last+j*4*D,(j?st2:st)+(real773[j]-1)*4*D,4*D*4);
   cp373(mixes+j,(HcMix*)(j?late373:early368)+(real773[j]-1),96);
  }
  static float* weight=nullptr;
  static unsigned short* head=nullptr;
  static unsigned firstWord=0,wordCount=0;
  if(!seq){
  vector<float> norm438(H);
  FILE* f=fopen("../target1214.partial","rb");
  if(!f||fseeko(f,1329659904ULL,SEEK_SET)||fread(norm438.data(),4,H,f)!=H)return 191;
  fclose(f);
  weight=gpu(norm438);
  f=fopen("../head.bf16","rb");
  if(!f||fseeko(f,size_t(base438)*H*2,SEEK_SET))return 192;
  head=alloc<unsigned short>(size_t(words)*H);
  vector<unsigned short> tmp(H*512);
  for(unsigned i=0;i<words;i+=512){
   size_t n=min(512U,words-i)*H;
   if(fread(tmp.data(),2,n,f)!=n)return 193;
   OK(hipMemcpy(head+i*H,tmp.data(),n*2,hipMemcpyHostToDevice));
  }
  fclose(f);
   if(!retained773.insert(weight).second||!retained773.insert(head).second)return 255;
   firstWord=base438;wordCount=words;
   fprintf(stderr,"HEAD773 loaded %u %u\n",firstWord,wordCount);
  }else{
   if(!weight||!head||firstWord!=base438||wordCount!=words)return 255;
   fprintf(stderr,"HEAD773 reuse %u\n",seq);
  }
  Packet327 pieces[3],scores[3];
  if(split){
   for(int k=0;k<3;k++){pieces[k].resize(B*4*widths[k]*4);scores[k].resize(B*vocab[k]*4);}
   OK(hipMemcpy(pieces[rank].cpu,last,B*4*D*4,hipMemcpyDeviceToHost));
   transfer(pieces);
   for(int k=0;k<3;k++)OK(hipMemcpy2D(full+offsets[k],H*4,pieces[k].cpu,widths[k]*4,widths[k]*4,B*4,hipMemcpyHostToDevice));
  }else cp373(full,last,B*4*H*4);
  enqueue_hc_collapse(full,mixes,B,H,out,nullptr);
  enqueue_rms_norm(out,weight,B,H,H,1e-20F,out,nullptr);
  digest(out,B,H,0,1,"headInput");
  auto logits=alloc<float>(B*words);
  hipLaunchKernelGGL((wm_opt<B,8>),dim3(words/4),dim3(128),0,0,head,out,logits,H,B,words,words);
  OK(hipDeviceSynchronize());
  if(split){
   OK(hipMemcpy(scores[rank].cpu,logits,B*words*4,hipMemcpyDeviceToHost));
   transfer(scores);
   for(unsigned j=0;j<B;j++)for(int k=0;k<3;k++)
    memcpy(host.data()+j*V+start[k],scores[k].cpu+j*vocab[k]*4,vocab[k]*4);
  }else OK(hipMemcpy(host.data(),logits,B*V*4,hipMemcpyDeviceToHost));
  }
 trace1220("head");
  fprintf(stderr,"BEFORE773 %u %.6f\n",seq,chrono::duration<double>(chrono::steady_clock::now()-startIO773).count());
  for(unsigned j=0;j<B;j++){
   unsigned end=begins[j]+real773[j];
   auto partialName=file464(j,end);
   auto fp=saved464[j];
   if(carries773[j]!=3*(end%2))return 244;
   size_t bytes=4*end+38*128*528+356*(3*(end/2)+end)+4096*carries773[j];
   if(delta773)bytes-=4*begins[j]+356*(3*(begins[j]/2)+begins[j]);
   auto syncStart773=chrono::steady_clock::now();
   if(ftell(fp)!=long(bytes)||fflush(fp)||fsync(fileno(fp))||fclose(fp))return 245;
   auto syncEnd773=chrono::steady_clock::now();
   fprintf(stderr,"SYNC773 %u %u %zu %.6f\n",seq,j,bytes,chrono::duration<double>(syncEnd773-syncStart773).count());
   if(link((partialName+".tmp").c_str(),partialName.c_str())||unlink((partialName+".tmp").c_str()))return 246;
   if(omit1312)continue;
   auto path=req457[j]+".scores773."+to_string(frame1237)+"."+to_string(begins[j]+real773[j])+"."+to_string(rank);
   auto disk=fopen((path+".tmp").c_str(),"wbx");
   if(!disk||fwrite(host.data()+j*V,4,V,disk)!=V||fflush(disk)||fsync(fileno(disk))||fclose(disk))return 228;
   if(link((path+".tmp").c_str(),path.c_str())||unlink((path+".tmp").c_str()))return 229;
  }
 trace1220("persist");
  if(omit1312){
   // Explicit deferred status on the private worker pipe. No intermediate score file.
   printf("L40_deferred 0 %064x\nL40_deferred 1 %064x\nL40_omitted 0 %064x\n",omit1312,omit1312,omit1312);
  }else{
  auto all=gpu(host);
  for(unsigned j=0;j<B;j++){
   digest(all+j*V,1,V,j,1,"logits");
   auto x=host.begin()+j*V;
   auto top=max_element(x,x+V);
   fprintf(stderr,"GREEDY773 %u %u %u %u %.9g\n",rank,j,begins[j]+real773[j]-1,unsigned(top-x),*top);
  }
  }
 }
 OK(hipDeviceSynchronize());
 if(ix1241!=(seq?0:307))return 188;
 if(frame1237 && !seq){
  auto &q=queue1243;
  for(auto &t:q.loader)t.join();
  q.loading=q.seconds1257[0]+q.seconds1257[1];
  fprintf(stderr,"READERS1257 %zu %zu %.6f %.6f\n",q.reads1257[0],q.reads1257[1],q.seconds1257[0],q.seconds1257[1]);
  if(verified1249!=307||reference1249.size()!=307||selected1249>=full1249) return 195;
  fprintf(stderr,"SLICE1249 %zu %zu %zu\n",verified1249,full1249,selected1249);
  if(q.taken!=307||q.depth>3||q.queued)return 190;
  fprintf(stderr,"QUEUE1243 %u %zu %zu %zu %.6f\n",frame1237,q.taken,q.depth,q.peak,q.loading);
 }
 for(unsigned j=0;j<sizeof(extra1271)/sizeof(size_t);++j)fprintf(stderr,"EXTRA1271 %u %u %zu\n",frame1237,j,extra1271[j]);
 fprintf(stderr,"CHOSEN1271 %u %zu %zu %zu %zu %zu %zu\n",frame1237,hits1271[0],hits1271[1],hits1271[2],hits1271[3],hits1271[4],hits1271[5]);
 fprintf(stderr,"WAVE1271 %u %zu\n",frame1237,count1271);
 if(ahead1345.valid())ahead1345.get();
 fprintf(stderr,"CHUNKS1338 %u %u\n",frame1237,runs1338);
 fprintf(stderr,"READ1241 %u %zu %.6f\n",frame1237,ix1241,wait1241);
 fprintf(stderr,"CACHE1222 %u %zu %zu %zu %zu %.6f\n",seq,cache1222.size(),bytes1222,reads1222,hits1222,latency1222);
 if(begins[0]+R==3072 && atoi(argv[1])==0){
  if(cache1222.size()!=36||bytes1222!=203538112)return 189;
  cache1222.clear();bytes1222=0;
 }
 trace1220("exit");
 for(auto t:ticks)OK(hipEventDestroy(t));
 OK(hipEventDestroy(ready362));
  fprintf(stderr,"TRIM773 %u %u %zu %zu\n",seq,unsigned(trim773),trimBytes773[0],trimBytes773[1]);
 for(auto t:ready388)OK(hipEventDestroy(t));
 return 0;
}
int main(int argc,char**argv){
 thread([]{
  for(;;){
   FILE* f=fopen("/proc/meminfo","r");
   if(!f)_exit(86);
   long a=0,b=0;char ln[256];
   while(fgets(ln,sizeof(ln),f)){
    sscanf(ln,"MemAvailable: %ld",&a);
    sscanf(ln,"CmaFree: %ld",&b);
   }
   fclose(f);
   if(a<6600000||a-b<3650000){fprintf(stderr,"probe low memory %ld %ld\n",a,b);_exit(87);}
   usleep(20000);
  }
 }).detach();

 bool parked1237=false;unsigned base1253=0;
 for(unsigned seq=0;;seq++){
  if(parked1237)base1253=seq;
  parked1237=false;
  auto begin=chrono::steady_clock::now();
  if(seq)argv[3][0]=(atoi(getenv("TP3_POS_A"))/512)%2+'0';
  int rc=block773(argc,argv,seq,seq-base1253);
  if(rc)return rc;
  OK(hipDeviceSynchronize());
  return773();
  fprintf(stderr,"HOST773 %u %zu %zu %zu %.5f\n",seq,hitsPackets773,newPackets773,savedPackets773,hostMs773);
  hitsPackets773=newPackets773=0;hostMs773=0;
  vector<void*> discard;
  for(auto p:live773)if(!retained773.count(p))discard.push_back(p);
  for(auto p:discard)recycle773(p);
  fprintf(stderr,"POOL773 %u %zu %zu %zu %zu\n",seq,hitsPool773,saved773,fresh773,spare773);
  hitsPool773=saved773=fresh773=0;
  fprintf(stderr,"PACK773 %u %zu %zu %u\n",seq,projected773.size(),packedBytes773,packedHits773);

  if(projected773.size()!=307||packedHits773!=(seq==base1253?0:307-8*expectedSkip1312))return 251;
  packedHits773=0;
  if(live773.size()!=1153||retained773.size()!=1153||hits773!=(seq?114-3*expectedSkip1312-3*(expectedSkip1312==19):0))return 240;
  fprintf(stderr,"BANK773 %u %zu %u\n",seq,bytes773,hits773);
  hits773=0;
  fprintf(stderr,"BOUNDARY773 %u %zu %.6f\n",seq,live773.size(),chrono::duration<double>(chrono::steady_clock::now()-begin).count());
  printf("done773 %u\n",seq);fflush(stdout);
  char line[192],a[65],b[65],extra;unsigned x=0,y=0;
  if(!fgets(line,sizeof line,stdin)||!strcmp(line,"stop\n"))break;
  if(!strcmp(line,"park1184\n")){
   if(atoi(getenv("TP3_POS_A"))!=2560)return 180;

  share1183::Manifest manifest;
  manifest.rank=atoi(argv[1]);
  if(manifest.rank>2||argc!=5)return 171;
  for(unsigned l=2;l<40;l++)for(unsigned k=0;k<3;k++){
   auto p=expert773[l][k];
   auto n=share1183::expected(manifest.rank,k);
   if(!p||sizes773.at(p)!=n||!share1183::publish(manifest,l,k,p,n))return 172;
   if(!retained773.erase(p)||!live773.erase(p)||!sizes773.erase(p))return 173;
  }
  for(auto p:retained773)OK(hipFree(p));
  clear773();drain773();
  if(!live773.empty())return 174;
  const char* path=getenv("SHARE1184");
  if(!path)return 175;
  auto f=fopen(path,"wbx");
  if(!f||fwrite(&manifest,sizeof(manifest),1,f)!=1||fclose(f))return 176;
  fprintf(stderr,"RETURN1242 %u %d\n",seq,malloc_trim(0));
  printf("parked1184 %zu\n",bytes773);fflush(stdout);

   retained773.clear();projected773.clear();packedBytes773=0;
   eq773=ek773=nullptr;ew773=nullptr;
   bool stop=!fgets(line,sizeof line,stdin)||!strcmp(line,"stop\n");
   if(unlink(path))return 181;
  for(unsigned l=2;l<40;l++)for(unsigned k=0;k<3;k++){
   auto p=expert773[l][k];
   live773.insert(p);sizes773[p]=share1183::expected(manifest.rank,k);
   if(!retained773.insert(p).second)return 179;
  }

   if(stop)break;
   parked1237=true;
  }
  unsigned oldStops1315[2]={stops1315[0],stops1315[1]};
  if(sscanf(line,"%64[0-9a-f] %u %64[0-9a-f] %u %u %u %c",a,&x,b,&y,stops1315,stops1315+1,&extra)!=6||strlen(a)!=64||strlen(b)!=64||!strcmp(a,b))return 241;
  if(expectedSkip1312){
   if(parked1237||strcmp(a,getenv("TP3_SHA_A"))||strcmp(b,getenv("TP3_SHA_B"))||
      x!=unsigned(atoi(getenv("TP3_POS_A")))+512||y!=unsigned(atoi(getenv("TP3_POS_B")))+512||
      stops1315[0]!=oldStops1315[0]||stops1315[1]!=oldStops1315[1])return 249;
  }
  setenv("TP3_SHA_A",a,1);setenv("TP3_SHA_B",b,1);
  setenv("TP3_POS_A",to_string(x).c_str(),1);setenv("TP3_POS_B",to_string(y).c_str(),1);
 }
 for(int f:fd)if(f>=0)close(f);

 for(auto p:retained773)OK(hipFree(p));
 clear773();drain773();
 return live773.empty()?0:242;
}
