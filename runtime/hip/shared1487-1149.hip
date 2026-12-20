// Warmind trial 1487 source with staged routing and batched causal attention. Modified to read link configuration from the environment. See README.md.
#include "link_config.hpp"
#include <sys/mman.h>
#include <fcntl.h>

#include <hip/hip_runtime.h>
#include <thread>
#include <system_error>
#include <cstring>
#include <cstdio>
#include <chrono>
static thread_local unsigned char* staging1440=nullptr;
static thread_local size_t staged1440=0;
constexpr size_t chunk1440=16u<<20;
extern "C" hipError_t __real_hipMemcpy(void*,const void*,size_t,hipMemcpyKind);
extern "C" hipError_t __wrap_hipMemcpy(void* dst,const void* src,size_t bytes,hipMemcpyKind kind){
 if(!staging1440 || kind!=hipMemcpyHostToDevice || bytes<(1u<<20))
  return __real_hipMemcpy(dst,src,bytes,kind);
 auto start=std::chrono::steady_clock::now();
 for(size_t off=0;off<bytes;){
  size_t n=bytes-off<chunk1440?bytes-off:chunk1440;
  auto* const dest1440=staging1440;
  auto gather1440=[&,dest1440](size_t first,size_t last){
   std::memcpy(dest1440+first,static_cast<const unsigned char*>(src)+off+first,last-first);
  };
  constexpr size_t part1440=2u<<20;
  static_assert(chunk1440==8*part1440);
  std::thread readers1440[7];
  size_t first1440=0,started1440=0;
  while(n-first1440>part1440){
   try{readers1440[started1440]=std::thread(gather1440,first1440,first1440+part1440);}
   catch(const std::system_error&){break;}
   ++started1440;
   first1440+=part1440;
  }
  gather1440(first1440,n);
  for(size_t i=0;i<started1440;++i)readers1440[i].join();
  auto rc=__real_hipMemcpy(static_cast<unsigned char*>(dst)+off,staging1440,n,kind);
  if(rc!=hipSuccess)return rc;
  off+=n;
 }
 staged1440+=bytes;
 std::fprintf(stderr,"DRAFT_UPLOAD1440 %zu %zu %.6f\n",bytes,staged1440,std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
 return hipSuccess;
}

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

static share1183::Imports importer1184;
#include "strix/deepseek41/dspark/ds41_dspark_files.hpp"
#include "strix/deepseek41/dspark/ds41_dspark_vocab.hpp"
#include "strix/deepseek41/dspark/hip_ds41_dspark.hpp"
#include <bit>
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
static std::unordered_set<void*> live1149;
#include <unordered_map>
#include <vector>
static std::unordered_map<void*,size_t> sizes1149;
static std::unordered_map<size_t,std::vector<void*>> pool1149;
static size_t tiny1360=0,eng1360=0;
static size_t spare1149=0, hitsPool1149=0, saved1149=0, fresh1149=0;
template<class T>static void obtain1149(T*&p,size_t n){
 auto it=pool1149.find(n);
 if(it!=pool1149.end()&&!it->second.empty()){
  p=static_cast<T*>(it->second.back());it->second.pop_back();
  spare1149-=n;hitsPool1149++;saved1149+=n;
 }else{OK(hipMalloc(&p,n));fresh1149++;}
 if(!p||!sizes1149.emplace(p,n).second)exit(243);
}
static hipError_t drop1149(void *p){
 if(p && (live1149.erase(p)!=1||sizes1149.erase(p)!=1))exit(243);
 return hipFree(p);
}
static void recycle1149(void* p){
 size_t n=sizes1149.at(p);
 if(n==0||n+spare1149>(size_t(4)<<30)){OK(drop1149(p));return;}
 if(!live1149.erase(p)||!sizes1149.erase(p))exit(243);
 pool1149[n].push_back(p);spare1149+=n;if(n<4096)++tiny1360;
}
static void drain1149(){
 for(auto& bin:pool1149)for(void* p:bin.second){OK(hipFree(p));spare1149-=bin.first;}
 pool1149.clear();
 if(spare1149||!sizes1149.empty())exit(243);
}
#define hipFree drop1149
template<class T>T* alloc(size_t n){T*p;obtain1149(p,n*sizeof(T));live1149.insert(p);OK(hipMemset(p,0,n*sizeof(T)));return p;}
template<class T>T* gpu(const std::vector<T>& v){auto p=alloc<T>(v.size());OK(hipMemcpy(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));return p;}

#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <unistd.h>
#include <thread>
#include <chrono>
#include <algorithm>
#include <string>
using namespace std;
#include "strix/hip_ds41_layer.hpp"
namespace strix::ds41 { void chunk2(Q8A8View); }
static std::atomic<unsigned long> calls1149{0};
namespace strix::ds41::v954 {void gate608(const GateUpView&,void*,int);void down608(const RoutesProductView&,void*,int);}
static std::vector<unsigned char> snap1149(const void* v,size_t bytes){
 std::vector<unsigned char> out(bytes); OK(hipMemcpy(out.data(),v,bytes,hipMemcpyDeviceToHost));return out;
}
#pragma push_macro("hipFree")
#undef hipFree
#include <thread>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <atomic>
#include <cstdio>
#include <unistd.h>
namespace pulse1149 {
using Clock=std::chrono::steady_clock;
using namespace std::chrono;
__global__ void tiny(unsigned* p){p[threadIdx.x]=threadIdx.x;}
struct Worker {
 std::mutex mu;
 std::condition_variable cv;
 bool stop=false;
 Clock::time_point deadline{};
 std::atomic<unsigned long long> submissions{0};
 std::atomic<bool> failed{false};
 std::thread worker;
 void fail(hipError_t e){
   failed=true;
   std::fprintf(stderr,"PULSE1149 disabled %s\n",hipGetErrorString(e));
 }
 void task(int device){
   hipStream_t s=nullptr;
   unsigned* p=nullptr;
   hipError_t e=hipSetDevice(device);
   if(e==hipSuccess)e=hipStreamCreateWithFlags(&s,hipStreamNonBlocking);
   if(e==hipSuccess)e=hipMalloc((void**)&p,64*sizeof(unsigned));
   if(e!=hipSuccess)fail(e);
   std::unique_lock<std::mutex> lock(mu);
   while(!stop&&!failed){
     cv.wait(lock,[&]{return stop||Clock::now()<deadline;});
     if(stop)break;
     lock.unlock();
     auto ready=hipStreamQuery(s);
     if(ready==hipSuccess){
       tiny<<<1,64,0,s>>>(p);
       auto result=hipGetLastError();
       if(result!=hipSuccess)fail(result);
       else ++submissions;
     }else if(ready!=hipErrorNotReady)fail(ready);
     std::this_thread::sleep_for(microseconds(500));
     lock.lock();
   }
   lock.unlock();
   if(s)(void)hipStreamSynchronize(s);
   if(p)(void)hipFree(p);
   if(s)(void)hipStreamDestroy(s);
 }
 void touch(){
   std::lock_guard<std::mutex> lock(mu);
   if(failed||stop)return;
   if(!worker.joinable()){
     int dev;
     auto e=hipGetDevice(&dev);
     if(e!=hipSuccess){fail(e);return;}
     try{worker=std::thread([this,dev]{task(dev);});}
     catch(...){failed=true;std::fprintf(stderr,"PULSE1149 thread unavailable\n");return;}
   }
   deadline=Clock::now()+milliseconds(105);
   cv.notify_one();
 }
 ~Worker(){
  {std::lock_guard<std::mutex> lock(mu);stop=true;cv.notify_one();}
  if(worker.joinable())worker.join();
 }
};
}
#pragma pop_macro("hipFree")
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <sstream>

#include <condition_variable>
#include <functional>
#include <mutex>
#include <atomic>
struct Task1149 {
 struct Lane {
  std::atomic<bool> busy{false};
  std::mutex m;
  std::condition_variable cv;
  std::function<void()> job;
  bool pending=false,stop=false;
  std::thread worker;
  Lane():worker([this]{
   std::unique_lock<std::mutex> lock(m);
   for(;;){
    cv.wait(lock,[this]{return pending||stop;});
    if(stop)return;
    lock.unlock();
    job();
    lock.lock();
    job=nullptr;
    pending=false;
    cv.notify_one();
   }
  }){}
 };
 static Lane* pool(){static Lane* p=new Lane[10];return p;}
 static void shutdown(){
  Lane* p=pool();
  for(int i=0;i<10;i++){
   {std::lock_guard<std::mutex> lock(p[i].m);p[i].stop=true;}
   p[i].cv.notify_one();
   p[i].worker.join();
  }
  delete[] p;
 }
 Lane* lane=nullptr;
 Task1149()=default;
 Task1149(const Task1149&)=delete;
 Task1149& operator=(Task1149&& t){
  if(lane)std::terminate();
  lane=t.lane;t.lane=nullptr;return *this;
 }
 ~Task1149(){if(lane)std::terminate();}
 template<class F> explicit Task1149(F fn){
  Lane* p=pool();
  for(int i=0;i<10;i++){
   if(p[i].busy.exchange(true))continue;
   lane=p+i;
   {std::lock_guard<std::mutex> lock(lane->m);lane->job=std::move(fn);lane->pending=true;}
   lane->cv.notify_one();return;
  }
  std::terminate();
 }
 bool joinable() const{return lane!=nullptr;}
 void join(){
  std::unique_lock<std::mutex> lock(lane->m);
  lane->cv.wait(lock,[this]{return !lane->pending;});
  lock.unlock();lane->busy=false;lane=nullptr;
 }
};
#include <sys/wait.h>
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
template<int N,int W,int U>
__global__ void vocab1197(const unsigned short* weights,const float* x,float* out,unsigned words){
 const int word=(blockIdx.x*4+threadIdx.x/32)*W;
 const int lane=threadIdx.x%32;
 float sums[W][N]={};
 #pragma unroll U
 for(unsigned k=lane;k<5120;k+=32){
  float val[W];
  #pragma unroll
  for(int w=0;w<W;w++)val[w]=__uint_as_float(unsigned(weights[(word+w)*5120+k])<<16);
  #pragma unroll
  for(int j=0;j<N;j++){
   float a=x[j*5120+k];
   #pragma unroll
   for(int w=0;w<W;w++)sums[w][j]=fmaf(val[w],a,sums[w][j]);
  }
 }
 #pragma unroll
 for(int w=0;w<W;w++){
  #pragma unroll
  for(int j=0;j<N;j++){
   float v=sums[w][j];
   for(unsigned off=16;off;off>>=1)v+=__shfl_down(v,off,32);
   if(!lane)out[j*words+word+w]=v;
  }
 }
}
#include "engram/hip/inject_kernel.hpp"
#include <future>
#include <atomic>
#include <cerrno>
__global__ void partial435(const float* a,const float* b,const float* third,const float* kv,const float* q,const float* k,float* out,unsigned R,unsigned D){
 unsigned t=blockIdx.x,c=threadIdx.x/32,l=threadIdx.x%32,n=D/640;
 const float* h=(t<R?a:t<2*R?b:third)+t%R*4*D;
 kv+=t*5*D;
 float hh=0,kk=0,dk=0;
 for(unsigned i=c*640+l;i<(c+1)*640;i+=32){
  hh=hh+h[i]*h[i];kk=kk+kv[i]*kv[i];dk=dk+(h[i]*(q[i]*k[i]))*kv[i];
 }
 using strix::engram::hip::inject_butterfly;
 hh=inject_butterfly(hh);kk=inject_butterfly(kk);dk=inject_butterfly(dk);
 if(!l){float* p=out+(t*4*n+c)*3;p[0]=hh;p[1]=kk;p[2]=dk;}
}
__global__ void finish435(float* a,float* b,float* third,const float* kv,const float* x,const float* y,const float* z,unsigned R,unsigned D,float inv){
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
 float* h=(t<R?a:t<2*R?b:third)+t%R*4*D;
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
static bool checkpointsOnly1149=false;
template<typename T>void digest(T* src,unsigned rows,unsigned width,unsigned start,unsigned count,const char* name){
 if(checkpointsOnly1149&&strcmp(name,"logits")&&strcmp(name,"headInput"))return;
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
// Keep packet positions fixed while removing unneeded rows from sorted expert lists.
// One block of 128 threads. Packet size <=72, source contains <=108 nonempty groups.
__global__ void filtered1056(PrefillExpertAssignmentsBuffers src,PrefillExpertAssignmentsBuffers dst,
                             unsigned first,unsigned n,unsigned keep){
 unsigned t=threadIdx.x;
 __shared__ unsigned ends[129],groups[129];
 unsigned row=t<n?src.entry_rows[first+t]:0;
 unsigned take=t<n && ((keep>>row)&1u);
 if(!t){ends[0]=0;groups[0]=0;}
 ends[t+1]=take;
 __syncthreads();
 for(unsigned shift=1;shift<128;shift*=2){
  unsigned add=t>=shift?ends[t+1-shift]:0;
  __syncthreads();ends[t+1]+=add;__syncthreads();
 }
 if(take){
  dst.entry_rows[ends[t]]=row;
  dst.entry_slots[ends[t]]=t;
 }
 unsigned begin=0,end=0;
 if(t<*src.batch_total){
  unsigned base=src.batch_begin[t];
  begin=ends[min(n,max(base,first)-first)];
  end=ends[min(n,max(base+src.batch_count[t],first)-first)];
 }
 groups[t+1]=end>begin;
 __syncthreads();
 for(unsigned shift=1;shift<128;shift*=2){
  unsigned add=t>=shift?groups[t+1-shift]:0;
  __syncthreads();groups[t+1]+=add;__syncthreads();
 }
 if(end>begin){
  unsigned j=groups[t];
  dst.batch_begin[j]=begin;
  dst.batch_count[j]=end-begin;
  dst.batch_expert[j]=src.batch_expert[t];
 }
 if(t==0){
  dst.batch_begin[groups[128]]=ends[128];
  *dst.batch_total=groups[128];
 }
}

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
 if(end>=first+n){q.batch_begin[idx+1]=n;*q.batch_total=idx+1;}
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

struct Arena1149 {
 static constexpr size_t cap=24*1024*1024;
 unsigned char *cpu=nullptr,*gpu=nullptr;
 size_t used=0,count=0;
 void init(){
  OK(hipHostMalloc((void**)&cpu,cap,hipHostMallocMapped));
  OK(hipHostGetDevicePointer((void**)&gpu,cpu,0));
 }
 void clear(){
  used=0;count=0;
 }
};
static Arena1149 arena1149;
__global__ void tap1149(const float* src,float* dst,unsigned d,unsigned layer){
 unsigned r=blockIdx.y,c=blockIdx.x*256+threadIdx.x;
 if(c<d){
  auto p=src+r*d*4+c;
  dst[(r*3+layer)*d+c]=(((p[0]+p[d])+p[2*d])+p[3*d])*0.25f;
 }
}
struct Packet327 {
 unsigned char *cpu=nullptr,*gpu=nullptr;size_t n=0;
 void resize(size_t len){
  auto& a=arena1149;
  size_t bytes=(len+255)&~size_t(255);
  if(cpu||!bytes||bytes<len||bytes>a.cap-a.used)exit(246);
  n=len;cpu=a.cpu+a.used;gpu=a.gpu+a.used;a.used+=bytes;a.count++;
 }
 unsigned char* data(){return cpu;}
 size_t size()const{return n;}
};

struct Best1149 {float value; unsigned id;};
static_assert(sizeof(Best1149)==8);
__host__ __device__ inline Best1149 better1149(Best1149 a,Best1149 b){
 if(a.id==~0u||b.id==~0u)return {0,~0u};
 return b.value>a.value||(b.value==a.value&&b.id<a.id)?b:a;
}
__global__ void winner1149(const float* x,unsigned n,unsigned start,Best1149* result){
 unsigned t=threadIdx.x;
 x+=blockIdx.x*n;
 __shared__ Best1149 shared[256];
 Best1149 best{x[t],start+t};
 for(unsigned k=t;k<n;k+=256){
  float v=x[k];
  if(!isfinite(v)){best={0,~0u};break;}
  if(v>best.value)best={v,k+start};
 }
 shared[t]=best;
 for(unsigned d=128;d;d>>=1){
  __syncthreads();
  if(t<d)shared[t]=better1149(shared[t],shared[t+d]);
 }
 if(!t)result[blockIdx.x]=shared[0];
}
// One 64-thread group per rank. The last packet also carries the shared expert.
__global__ void assemble1149(const uint4* x,const uint4* y,const uint4* z,
 uint4* codes,uint4* scales,uint4* sharedCodes,uint4* sharedScales,unsigned routed,unsigned sharedRows){
 const unsigned rank=threadIdx.x>>6, lane=threadIdx.x&63u;
 const bool extra=blockIdx.x>=routed;
 const unsigned r=extra?blockIdx.x-routed:blockIdx.x;
 const auto src=(rank==0?x:rank==1?y:z)+(extra?routed*54:0);
 if(lane<48)(extra?sharedCodes:codes)[r*144+rank*48+lane]=src[r*48+lane];
 else if(lane<54)(extra?sharedScales:scales)[r*18+rank*6+lane-48]=src[(extra?sharedRows:routed)*48+r*6+lane-48];
}
__global__ void cat331(const uint4* x,const uint4* y,const uint4* z,uint4* out,unsigned w0,unsigned w1,unsigned w2){
 unsigned r=blockIdx.x;
 for(unsigned i=threadIdx.x;i<w0+w1+w2;i+=blockDim.x)
  out[r*(w0+w1+w2)+i]=i<w0?x[r*w0+i]:i<w0+w1?y[r*w1+i-w0]:z[r*w2+i-w0-w1];
}
#include "strix/ds41_native_fp8.hpp"
#include "strix/hip_ds41_attention.hpp"
#include "hc1149.inc"
__device__ __forceinline__ int decode1149(unsigned t) {
    const unsigned bits = (t & 0x80000000U) | ((t >> 4U) & 0x07F00000U);
    return static_cast<int>(__builtin_amdgcn_ldexpf(__uint_as_float(bits), 129));
}

template<unsigned Rows,bool FinalLow=false>
__global__ void direct1149(Q8A8View v,unsigned width){
 const unsigned lane=threadIdx.x%32,o=blockIdx.x*4+threadIdx.x/32;
 const unsigned off=width==4352?(o/1024)*4096:0;
 float sum[Rows]={};
 for(unsigned g=lane;g<v.width/32;g+=32){
  unsigned k=v.k_offset+g*32;
  unsigned raw=v.scales[(o/32)*(width/32)+k/32];
  float scale=fp8_scale((raw&15u)+108u);
  auto w=reinterpret_cast<const unsigned*>(v.weight+size_t(o)*width+k);
  int lo[Rows]={},mid[Rows]={},hi[Rows]={};
  #pragma unroll
  for(unsigned p=0;p<8;p++){
   unsigned word=w[p];
   unsigned u=decode1149(word<<24),v1=decode1149(word<<16),y=decode1149(word<<8),z=decode1149(word);
   unsigned uv=__builtin_amdgcn_perm(v1,u,0x05010400u), yz=__builtin_amdgcn_perm(z,y,0x05010400u);
   unsigned low=__builtin_amdgcn_perm(yz,uv,0x05040100u);
   unsigned middle=__builtin_amdgcn_perm(yz,uv,0x07060302u);
   unsigned high=__builtin_amdgcn_perm(__builtin_amdgcn_perm(z,y,0x07030602u),__builtin_amdgcn_perm(v1,u,0x07030602u),0x05040100u);
   #pragma unroll
   for(unsigned r=0;r<Rows;r++){
    unsigned a=reinterpret_cast<const unsigned*>(v.codes+r*v.x_stride+off+g*32)[p];
    lo[r]=__builtin_amdgcn_sudot4(false,low,true,a,lo[r],false);
    mid[r]=__builtin_amdgcn_sudot4(false,middle,true,a,mid[r],false);
    hi[r]=__builtin_amdgcn_sudot4(true,high,true,a,hi[r],false);
   }
  }
  int dot[Rows];
  #pragma unroll
  for(unsigned r=0;r<Rows;r++)dot[r]=lo[r]+256*(mid[r]+256*hi[r]);
  #pragma unroll
  for(unsigned r=0;r<Rows;r++)sum[r]+=float(dot[r])*(scale*v.deltas[(r*v.x_stride+off)/32+g]);
 }
 #pragma unroll
 for(unsigned r=0;r<Rows;r++){
  #pragma unroll
  for(int d=16;d;d>>=1)sum[r]+=__shfl_xor(sum[r],d,32);
  if(lane==r){auto dst=v.out+r*v.out_stride+o;if constexpr(FinalLow)*dst=sum[r]+*dst;else *dst=v.accumulate?*dst+sum[r]:sum[r];}
 }
 if constexpr(Rows<6){
  if(lane>=Rows&&lane<6)v.out[lane*v.out_stride+o]=0.f;
 }

}

template<unsigned Rows>
__global__ void pair1149(Q8A8View v,unsigned width){
 const unsigned lane=threadIdx.x%32,o=blockIdx.x*4+threadIdx.x/32;
 const unsigned off=width==4352?(o/1024)*4096:0;
 float sum[Rows]={};
 for(unsigned g=lane;g<v.width/32;g+=32){
  unsigned k=v.k_offset+g*32;
  unsigned raw=v.scales[(o/32)*(width/32)+k/32];
  float scale=fp8_scale((raw&15u)+108u);
  auto w=reinterpret_cast<const unsigned*>(v.weight+size_t(o)*width+k);
  int lo[Rows]={},mid[Rows]={},hi[Rows]={};
  #pragma unroll 2
  for(unsigned p=0;p<8;p++){
   unsigned word=w[p];
   unsigned u=decode1149(word<<24),v1=decode1149(word<<16),y=decode1149(word<<8),z=decode1149(word);
   unsigned uv=__builtin_amdgcn_perm(v1,u,0x05010400u), yz=__builtin_amdgcn_perm(z,y,0x05010400u);
   unsigned low=__builtin_amdgcn_perm(yz,uv,0x05040100u);
   unsigned middle=__builtin_amdgcn_perm(yz,uv,0x07060302u);
   unsigned high=__builtin_amdgcn_perm(__builtin_amdgcn_perm(z,y,0x07030602u),__builtin_amdgcn_perm(v1,u,0x07030602u),0x05040100u);
   #pragma unroll
   for(unsigned r=0;r<Rows;r++){
    unsigned a=reinterpret_cast<const unsigned*>(v.codes+r*v.x_stride+off+g*32)[p];
    lo[r]=__builtin_amdgcn_sudot4(false,low,true,a,lo[r],false);
    mid[r]=__builtin_amdgcn_sudot4(false,middle,true,a,mid[r],false);
    hi[r]=__builtin_amdgcn_sudot4(true,high,true,a,hi[r],false);
   }
  }
  int dot[Rows];
  #pragma unroll
  for(unsigned r=0;r<Rows;r++)dot[r]=lo[r]+256*(mid[r]+256*hi[r]);
  #pragma unroll
  for(unsigned r=0;r<Rows;r++)sum[r]+=float(dot[r])*(scale*v.deltas[(r*v.x_stride+off)/32+g]);
 }
 #pragma unroll
 for(unsigned r=0;r<Rows;r++){
  #pragma unroll
  for(int d=16;d;d>>=1)sum[r]+=__shfl_xor(sum[r],d,32);
  if(lane==r){auto dst=v.out+r*v.out_stride+o;*dst=v.accumulate?*dst+sum[r]:sum[r];}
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
__global__ void partial1149(NormView v,float* dst){
 unsigned r=blockIdx.x,c=threadIdx.x/32,l=threadIdx.x%32;
 float acc=0,pre[4];collapse_pre(v.mixes,r,pre);
 for(unsigned k=0;k<20;k++){
  float y=norm_input(nullptr,0,v.hc_stream,v.n,r,c*640+k*32+l,pre);
  dst[gridDim.x*(v.n/640)+r*v.n+c*640+k*32+l]=y;
  acc=acc+y*y;
 }
 acc=butterfly(acc);if(!l)dst[r*(v.n/640)+c]=acc;
}

__global__ void emit1149(NormView v,const float* sums,const float* x0,const float* x1,const float* x2){
 unsigned r=blockIdx.x,c=threadIdx.x/32,l=threadIdx.x%32;
 float total=0;
 for(unsigned j=0;j<8;j++)total+=sums[r*8+j];
 float rr=declared_rsqrt(total/5120.f+v.eps);
 const float* x=c<3?x0+r*1920:c<5?x1+r*1280:x2+r*1920;
 unsigned base=(c<3?c:c<5?c-3:c-5)*640;
 for(unsigned k=0;k<20;k++){
  unsigned i=c*640+k*32+l;
  norm_emit(v,nullptr,v.codes,v.deltas,v.sums,r,i,i/32,x[base+k*32+l],rr);
 }
}
__global__ void wideEmit1149(NormView v,float* o0,float* o1,float* o2,const float* sums,const float* x0,const float* x1,const float* x2){
 unsigned r=blockIdx.x,c=threadIdx.x/32,l=threadIdx.x%32;
 float total=0;
 for(unsigned j=0;j<8;j++)total+=sums[r*8+j];
 float rr=declared_rsqrt(total/5120.f+v.eps);
 const float* x=c<3?x0+r*1920:c<5?x1+r*1280:x2+r*1920;
 unsigned base=(c<3?c:c<5?c-3:c-5)*640;
 for(unsigned k=0;k<20;k++){
  unsigned i=c*640+k*32+l;
  float* out=c<3?o0+r*1920:c<5?o1+r*1280:o2+r*1920;
  out[base+k*32+l]=v.weight[i]*(x[base+k*32+l]*rr);
 }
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
// The six-row routing buffer stores contiguous codes, scales, IDs and weights.
// Copy 16-byte words directly into the batched arrays in the default stream.
__global__ void pack1149(const unsigned char* a,const unsigned char* b,const unsigned char* c,
                        int8_t* codes,float* scales,unsigned* ids,float* weights){
 constexpr unsigned nc=6*5120/16,ns=nc/8,ni=6*6*4/16;
 unsigned j=blockIdx.y,i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=nc+ns+2*ni)return;
 auto src=(const uint4*)((j==0?a:j==1?b:c)+6*96);
 uint4 value=src[i];
 if(i<nc)((uint4*)codes)[j*nc+i]=value;
 else if(i<nc+ns)((uint4*)scales)[j*ns+i-nc]=value;
 else if(i<nc+ns+ni)((uint4*)ids)[j*ni+i-nc-ns]=value;
 else ((uint4*)weights)[j*ni+i-nc-ns-ni]=value;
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

static unsigned char* expert1149[40][3]{};
static std::unordered_set<void*> retained1149;
static size_t bytes1149=0;
static unsigned hits1149=0;
#include <map>
static std::map<string,Q8A8View> projected1149;
static size_t packedBytes1149=0;
static unsigned packedHits1149=0;
static float *eq1149=nullptr,*ek1149=nullptr;
static uint8_t* ew1149=nullptr;
static int front958=-1;
static pid_t child1149=-1;
static char* last1149[3]={};
static size_t size1149[3]={};
static unsigned predicted1149[3][6]={};
static unsigned next1149[3]={},end1149[3]={};
static string key1149[3];
static int fd[2]={-1,-1};

struct Meter1149 {
 long long ns[9]={};unsigned count[9]={},depth=0;
};
static thread_local Meter1149 meter;
static thread_local unsigned long long obs1149[16];
static auto now1149(){return chrono::steady_clock::now();}
static void elapsed1149(unsigned i,chrono::steady_clock::time_point t){
 obs1149[i]+=chrono::duration_cast<chrono::nanoseconds>(now1149()-t).count();
}
struct Span1149 {
 int k;chrono::steady_clock::time_point t;
 explicit Span1149(int id):k(id){if(!meter.depth++)t=chrono::steady_clock::now();}
 ~Span1149(){if(!--meter.depth){
 meter.ns[k]+=chrono::duration_cast<chrono::nanoseconds>(chrono::steady_clock::now()-t).count();
 meter.count[k]++;}}
};
static hipError_t sync1149(){Span1149 a(0);return hipDeviceSynchronize();}
static hipError_t event1149(hipEvent_t e){Span1149 a(1);return hipEventSynchronize(e);}
static unsigned active1149=3;
int block1149(int argc,char**argv,unsigned seq){
 consumer377=0;
 checkpointsOnly1149=true;
 if(argc!=5)return 2;
 unsigned rank=atoi(argv[1]),R=atoi(argv[2]),seed=atoi(argv[3]);
 if(rank>3||R<1||R>1024)return 3;
 constexpr unsigned K=6,I=2304,H=5120;
 unsigned N=R*K,local=rank==3?I:768,O=rank==3?H:rank==1?1280:1920;
 const auto fmt=WeightFormat::mxfp4;

 const char* names[]={"gate","up","down"};
 if(R!=6||seed>1||rank>=3)return 10;
 auto field1149=[](const char* name,bool hash=true)->string{
  auto p=getenv(name);
  if(!p||!*p||(hash&&strlen(p)!=64)||(!hash&&strlen(p)>9)||
     strspn(p,hash?"0123456789abcdef":"0123456789")!=strlen(p))exit(207);
  return p;
 };
 struct Record1149 {
  string key,parent,baseHash,stateHash,part;
  unsigned start,end;
  size_t size;
 };
 auto record1149=[&](string name){
  auto get=[&](const char* key,bool hash=true){return field1149((name+key).c_str(),hash);};
  unsigned start=stoul(get("START",false)),end=stoul(get("END",false));
  if(start<1024||start%2||start>end||end>262138)exit(207);
  return Record1149{get("KEY"),get("PARENT"),get("PREFIX_HASH"),get("MERGED_HASH"),get("SEQUENCE",false),start,end,
   end*4ull+38*128*528+356ull*(3*(end/2)+end)+12288*(end%2)};
 };
 // The first three bindings arrive with the process. Subsequent frames carry
 // three validated records in batch order, independent of the physical slot.
 if(seq){
  for(const auto* prefix:{"KV1149_","EX1149_","TH1149_","NEXT1149_"}){
   char line[320],key[65],parent[65],base[65],state[65],start[10],end[10],part[10],extra;
   if(!fgets(line,sizeof line,stdin)||!strchr(line,'\n')||
      sscanf(line,"%64[0-9a-f] %64[0-9a-f] %9[0-9] %9[0-9] %9[0-9] %64[0-9a-f] %64[0-9a-f] %c",
             key,parent,start,end,part,base,state,&extra)!=7)return 207;
   auto set=[&](const char* k,const char* v){if(setenv((string(prefix)+k).c_str(),v,1))exit(207);};
   set("KEY",key);set("PARENT",parent);set("START",start);set("END",end);set("SEQUENCE",part);
   set("PREFIX_HASH",base);set("MERGED_HASH",state);
  }
 }
 const Record1149 records1149[3]={record1149("KV1149_"),record1149("EX1149_"),record1149("TH1149_")};
 constexpr unsigned bankCount1149=4;
 static string identities1149[bankCount1149];
 unsigned bank1149[3]={};
 string identity1149[3];
 bool pinned1149[bankCount1149]={};
 for(unsigned i=0;i<3;i++){
  const auto& r=records1149[i];
  identity1149[i]=r.key+r.parent+r.baseHash+r.stateHash+":"+to_string(r.start)+":"+to_string(r.end)+":"+r.part;
  for(unsigned k=0;k<bankCount1149;k++)if(identities1149[k]==identity1149[i])pinned1149[k]=true;
 }
 unsigned pick1149[3]={};
 static int resident1149[3]={-1,-1,-1};
 string req457[3];
 unsigned begins[3];
 for(unsigned j=0;j<3;j++){
  auto key=getenv(j==2?"TP3_SHA_C":j?"TP3_SHA_B":"TP3_SHA_A"),p=getenv(j==2?"TP3_POS_C":j?"TP3_POS_B":"TP3_POS_A");
  if(!key||strlen(key)!=64||strspn(key,"0123456789abcdef")!=64||!p||strlen(p)>6||strspn(p,"0123456789")!=strlen(p))return 220;
  req457[j]=string("../job453-")+key;
  begins[j]=atoi(p);
  pick1149[j]=j;
  auto& entry=records1149[pick1149[j]];
  if(entry.key!=key||begins[j]<entry.end||begins[j]>262138)return 221;
 }
 constexpr unsigned max457=262144;
 const unsigned halfRows464=(begins[0]+R)/2+(begins[1]+R)/2;
 const unsigned fullRows464=begins[0]+begins[1]+2*R+256;
 static unsigned capacity1186=0;
 const unsigned need1186=max(begins[0],max(begins[1],begins[2]))+R;
 if(need1186>max457)return 211;
 const unsigned before1186=capacity1186;
 if(capacity1186<need1186){
  unsigned next=capacity1186?min(max457,2*capacity1186):2048;
  capacity1186=need1186>max457/2?max457:max(next,(need1186+63u)&~63u);
 }
 const unsigned fullOffset464=capacity1186+128;
 const unsigned stride455=capacity1186/2;

 unsigned skip464[]={begins[0]%1024,begins[1]%1024,begins[2]%1024};
 static std::map<std::pair<string,unsigned>,unsigned> pending1149;
 bool half1149[3]={};
 for(unsigned j=0;j<3;j++){
  half1149[j]=skip464[j]&&!pending1149.count({req457[j],begins[j]});
  if(half1149[j])fprintf(stderr,"RESUME1149 %u %u %u\n",seq,j,begins[j]);
 }

 static string user1149[3];static bool padding1149[3]={};
 bool held1277[3]={};
 static unsigned ends1149[3]={},nextId1149[3]={},draftIds1149[3][6]={};
 static unsigned generation1149[3]={},steps1149[3]={};
 unsigned id1149[3]={};
 for(unsigned j=0;j<3;j++){
  unsigned ticket=seq?atoi(getenv(j==2?"TICKET_C":j?"TICKET_B":"TICKET_A")):j;
  unsigned u=ticket%3,gen=ticket/3+1;
  if(begins[j]+R>262144||gen<generation1149[u]||gen>generation1149[u]+1)return 211;
  // Keep a live ticket idle only at the identical committed boundary.
  if(j>=active1149 && gen==generation1149[u] && !padding1149[u]){
   if(!seq || !ends1149[u] || user1149[u]!=req457[j] || ends1149[u]!=begins[j])return 212;
   held1277[j]=true;
   id1149[j]=u;
   next1149[j]=nextId1149[u];
   copy_n(draftIds1149[u],6,predicted1149[j]);
   fprintf(stderr,"HOLD1277 %u %u %u %u\n",seq,j,ticket,begins[j]);
   continue;
  }
  if(gen==generation1149[u]&&padding1149[u]!=(j>=active1149))return 212;
  padding1149[u]=j>=active1149;
  if(gen!=generation1149[u]){
   user1149[u]=req457[j];generation1149[u]=gen;ends1149[u]=nextId1149[u]=steps1149[u]=0;
   fill_n(draftIds1149[u],6,0u);
   fprintf(stderr,"ADMIT1149 %u %u %u %u\n",seq,j,ticket,begins[j]);
  }
  id1149[j]=u;
  if(user1149[u]!=req457[j]||(ends1149[u]&&ends1149[u]!=begins[j]))return 212;
  steps1149[u]++;
  next1149[j]=nextId1149[u];copy_n(draftIds1149[u],6,predicted1149[j]);
  fprintf(stderr,"USER1149 %u %u %u %u\n",seq,j,u,begins[j]);
 }
 if(id1149[0]==id1149[1]||id1149[2]==id1149[0]||id1149[2]==id1149[1])return 213;
 bool resume1149[3]={};
 for(int j=0;j<3;j++){
  resume1149[j]=ends1149[id1149[j]]==begins[j];

  fprintf(stderr,"SLOT1149 %u %d %u %d\n",seq,j,begins[j],int(resume1149[j]));
 }
 bool known1452=false;
 unsigned finalRows[3]={}; unsigned cap1149[3]={},stop1149[3]={},forced1149[3]={},suffix1149[3][6]={};
 for(unsigned j=0;j<3;j++)if(!resume1149[j]&&begins[j]!=records1149[pick1149[j]].end)return 210;
 unsigned real1149[3];
 for(unsigned j=0;j<3;j++){
  auto f=fopen((req457[j]+(records1149[pick1149[j]].start<records1149[pick1149[j]].end?".len521":".len779")).c_str(),"rb");char extra;
  if(!f||fscanf(f,"%u %c",&real1149[j],&extra)!=1||!real1149[j]||real1149[j]>R)return 220;
  fclose(f);real1149[j]=R;
  fprintf(stderr,"FINAL1149 %u %u %u %u\n",seq,j,begins[j],real1149[j]);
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
 auto cc=alloc<int8_t>(3*N*I);auto dd=alloc<float>(3*N*I/32);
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
 OK(hipMemset(d.out,255,N*O*4));OK(sync1149());
 auto drop393=[](auto& v){v.clear();v.shrink_to_fit();};
 int lfd[2]={-1,-1};
 auto connection=[&](int i,bool listenMode){
  int f=socket(AF_INET,SOCK_STREAM,0);if(f<0)exit(21);
  const char* nic=link_config::nic(rank, i);
  if(setsockopt(f,SOL_SOCKET,SO_BINDTODEVICE,nic,strlen(nic)+1))exit(22);
  sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_port=htons(54228+i);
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
 if(!seq){
 if(rank==1)for(int i=0;i<2;i++)connection(i,true);
 puts("ready");fflush(stdout);if(getchar()!='g'||getchar()!='\n')return 5;
 if(rank==1)for(int i=0;i<2;i++){
  sockaddr_in peer{};socklen_t size=sizeof(peer);
  fd[i]=accept(lfd[i],(sockaddr*)&peer,&size);
  if(fd[i]<0||peer.sin_addr.s_addr!=link_config::address(true, i))exit(25);
  int on=1;setsockopt(fd[i],IPPROTO_TCP,TCP_NODELAY,&on,sizeof(on));close(lfd[i]);
 }else if(rank!=3)connection(rank/2,false);
 for(int i=0;i<2;i++)if(rank==1||rank==2*i){
  int us=1500,got=-1;socklen_t size=sizeof(got);
  if(setsockopt(fd[i],SOL_SOCKET,SO_BUSY_POLL,&us,sizeof(us))||
     getsockopt(fd[i],SOL_SOCKET,SO_BUSY_POLL,&got,&size)||got!=us)exit(248);
  fprintf(stderr,"POLL1149 %u %d %d\n",rank,i,got);
 }


 }
 {
  char line[512];
  if(!fgets(line,sizeof line,stdin))return 210;
  std::istringstream words(line);
  for(unsigned j=0;j<3;j++){
   unsigned pos,slot;
   if(!(words>>slot>>pos>>forced1149[j])||slot!=id1149[j]||pos!=begins[j]||forced1149[j]>R)return 210;
   if(j<active1149&&!resume1149[j]&&!forced1149[j])return 210;
   if(!(words>>cap1149[j]>>stop1149[j]>>finalRows[j])||finalRows[j]>6||!cap1149[j]||cap1149[j]>R||stop1149[j]>129280)return 210;
   for(unsigned k=0;k<forced1149[j];k++)
    if(!(words>>suffix1149[j][k])||suffix1149[j][k]>=129280)return 210;
   fprintf(stderr,"LIMIT1149 %u %u %u %u %u %u\n",seq,j,id1149[j],forced1149[j],cap1149[j],stop1149[j]);
   fprintf(stderr,"INPUT1149 %u %u %u %u\n",seq,slot,pos,forced1149[j]);
  }
  string junk;
  if(words>>junk){
   if(junk!="known1452"||(words>>junk))return 210;
   known1452=true;
   for(unsigned j=0;j<active1149;j++)
    if(forced1149[j]!=6||finalRows[j])return 210;
  }
 }
 static unsigned nextWidth[3]={},ownerTicket[3]={};
 unsigned keepMask=0,proposal[3]={},filteredCalls=0;
 for(unsigned j=0;j<active1149;j++){
  unsigned slot=id1149[j],ticket=seq?atoi(getenv(j==2?"TICKET_C":j?"TICKET_B":"TICKET_A")):j;
  if(!forced1149[j]){
   if(ownerTicket[slot]!=ticket||!nextWidth[slot]||nextWidth[slot]>6)return 254;
   cap1149[j]=std::min(cap1149[j],nextWidth[slot]);
  }
  unsigned width=forced1149[j]?forced1149[j]:cap1149[j];
  keepMask|=((1u<<width)-1)<<(j*6);
 }
 const bool narrow=keepMask!=((1u<<(active1149*6))-1);
 bool loopback=false;
 vector<unsigned char> history[3];
 // The resident loop runs once. The i>=2 diagnostic events were never read.
 int idx=0;
 auto mark=[](int){};
 bool layer373=false, overlap377=false;
 const bool selective=mode==22;
 const auto spans367=warm_tp3::plan(1024,R,2);
 bool activation367=false,selective405=false;
 uint64_t sent367[2]={};
 Packet327* joined1149[3]={};
 auto io=[&](int i,int k,bool push){ Span1149 meterSpan(7);
  if(loopback)return;
  auto& b=packet[k];
  if(joined1149[0]){
   if(packet!=joined1149[0])exit(245);
   int count1149=activation367?2:3;
   if(activation367&&(!layer373||consumer377==8||consumer377==14||consumer377==20||(consumer377>=24&&consumer377%4==0)))exit(245);
   iovec parts[3];
   for(int j=0;j<count1149;j++){
    auto& p=joined1149[j][k];
    size_t bytes=activation367?size_t(R)*(k==1?2:3)*720:p.size();
    if(bytes>p.size())exit(245);
    parts[j]={p.data(),bytes};
   }
   unsigned j=0;
   while(j<unsigned(count1149)){
    msghdr hdr{};hdr.msg_iov=parts+j;hdr.msg_iovlen=count1149-j;
    ssize_t n=push?sendmsg(fd[i],&hdr,MSG_NOSIGNAL):recvmsg(fd[i],&hdr,0);
    if(n<0&&errno==EINTR)continue;
    if(n<=0)exit(26);
    size_t left=n;
    while(j<unsigned(count1149)&&left>=parts[j].iov_len){left-=parts[j].iov_len;j++;}
    if(left){
     if(j>=unsigned(count1149))exit(245);
     parts[j].iov_base=(char*)parts[j].iov_base+left;
     parts[j].iov_len-=left;
    }
   }
   return;
  }
  auto move=[&](size_t offset,size_t end){
   if(end>b.size()||offset>end)exit(96);
   if(push&&activation367)sent367[i]+=end-offset;
   while(offset<end){
    auto n=push?send(fd[i],b.data()+offset,end-offset,MSG_NOSIGNAL):recv(fd[i],b.data()+offset,end-offset,0);
    if(n<=0)exit(26);offset+=n;
   }
  };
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
  if(!activation367||!selective){move(0,b.size());return;}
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
 int kind1149=2;auto exchange=[&](Packet327* src,bool stream1149=false){ Span1149 meterSpan(kind1149);packet=src;
   if(rank==1){
    Task1149 tx0([&]{io(0,1,true);});
    Task1149 tx1([&]{io(1,1,true);});

    if(joined1149[0]&&!activation367&&joined1149[2]&&src[0].size()==53352){
     if(packet!=joined1149[0]||active1149!=3||stream1149)exit(245);
     auto relay1149=[&](int from,Task1149& first){
      for(unsigned j=0;j<3;++j){
       auto& part=joined1149[j][from*2];
       if(part.size()!=53352)exit(245);
       for(unsigned pass=0;pass<2;++pass){
        if(pass&&j==0)first.join();
        size_t offset=0;
        while(offset<part.size()){
         ssize_t n=pass?send(fd[1-from],part.data()+offset,part.size()-offset,MSG_NOSIGNAL):
                         recv(fd[from],part.data()+offset,part.size()-offset,0);
         if(n<0&&errno==EINTR)continue;
         if(n<=0)exit(26);
         offset+=size_t(n);
        }
       }
      }
     };
     Task1149 left([&]{relay1149(0,tx1);});
     relay1149(1,tx0);left.join();
     fprintf(stderr,"PIPE1149 %u %u\n",seq,consumer377);
    }else if(stream1149){
     auto relay=[&](int from,int k,Task1149& first){
      auto& buf=src[k];
      size_t pos=0;
      size_t bytes1149=activation367?size_t(R)*3*720:buf.size();
      if(bytes1149>buf.size()||(activation367&&(k==1||consumer377==20)))exit(220);
      while(pos<bytes1149){
       size_t end=min<size_t>(bytes1149,pos+((seq%15==2)&&activation367?65536:131072));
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
     Task1149 lhs([&]{relay(0,0,tx1);});
     relay(1,2,tx0);lhs.join();
    }else{
    Task1149 lhs([&]{io(0,0,false);tx1.join();io(1,0,true);});
    io(1,2,false);tx0.join();io(0,2,true);lhs.join();
    }
   }else{
    Task1149 tx([&]{io(rank/2,rank,true);});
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
 unsigned left=mode==11?2:3,right=mode>=10?2:3;
 unsigned fg=rank==1?left:rank==2?8-right:0,ng=rank==3?8:rank==1?8-left-right:rank==0?left:right;

 bool opt=mode>=6&&rank<3;
 auto run352=[&](Q8A8View v,void*){
  if(!opt){enqueue_q8_0_a8(v,nullptr);return;}
  if(!v.rows||v.count%16||v.first)exit(50);
  unsigned w=v.row_width?v.row_width:v.width;
  if((v.rows!=6&&v.rows!=12&&v.rows!=18)||v.width%32||v.k_offset+v.width>w)exit(51);
  if(v.rows==6)direct1149<6><<<v.count/4,128>>>(v,w);
  else if(v.rows==18){++calls1149;strix::ds41::chunk2(v);}
  else direct1149<12><<<v.count/4,128>>>(v,w);
  OK(hipGetLastError());
  if(v.a8_codes)enqueue_quantize_a8(v.out,v.count,v.rows,v.a8_codes,v.a8_deltas,v.a8_sums,nullptr);
 };
 bool next369=false;
 auto proj=[&](string name,unsigned h,unsigned width,unsigned start,unsigned count){
  const string tensor1149=layer373?string("layers.")+to_string(consumer377)+(name.size()==2?".ffn.shared_experts.":".attn.")+name:name=="index361"?"layers.2.attn.wq_a":(name[0]=='w'&&name.size()==2?(next369?"layers.2.ffn.shared_experts.":"layers.1.ffn.shared_experts."):"layers.2.attn.")+name;
  const auto key1149=tensor1149+":"+to_string(h)+":"+to_string(width)+":"+to_string(start)+":"+to_string(count);
  if(!opt)exit(247);
  if(auto it=projected1149.find(key1149);it!=projected1149.end()){
   ++packedHits1149;
   auto cached=it->second;
   cached.out=layer373?nullptr:alloc<float>(R*count);
   return cached;
  }
  if(seq)exit(248);
  auto host=read_fp8_tensor(ckpt,tensor1149,h,width);
  size_t size=size_t(count)*width,offset=size_t(start)*width;
  vector<unsigned char> buf(size+size/1024);
  memcpy(buf.data(),host.bytes.data()+offset,size);
  memcpy(buf.data()+size,host.bytes.data()+size_t(h)*width+offset/1024,size/1024);
  auto ptr=gpu(buf);Q8A8View q{};q.weight=ptr;q.scales=ptr+size;q.packed=packed_native_fp8;
  q.width=q.x_stride=width;q.count=q.per_group=q.out_stride=count;q.rows=R;q.out=alloc<float>(R*count);
  if(opt){
   auto flags=alloc<unsigned char>(size/1024);auto bad=alloc<unsigned>(1);
   flags287<<<size/1024,256>>>(ptr,ptr+size,width,flags,bad);

   unsigned status=1;OK(hipMemcpy(&status,bad,4,hipMemcpyDeviceToHost));
   if(status){fprintf(stderr,"pack failed %s %u\n",name.c_str(),status);exit(52);}
   q.scales=flags;q.weight=ptr;
  }
  if(name=="wo_a"||name=="wo_b"){
   if((name=="wo_a"?4096:8192)!=width || count%32 || !opt)exit(212);
   unsigned pitch=width+256;
   size_t length=size_t(count)*pitch;
   auto bytes=alloc<unsigned char>(length);
   auto flagpad=alloc<unsigned char>(length/1024);
   OK(hipMemcpy2D(bytes,pitch,q.weight,width,width,count,hipMemcpyDeviceToDevice));
   OK(hipMemcpy2D(flagpad,pitch/32,q.scales,width/32,width/32,count/32,hipMemcpyDeviceToDevice));
   OK(hipDeviceSynchronize());
   OK(hipFree((void*)q.weight));OK(hipFree((void*)q.scales));
   q.weight=bytes;q.scales=flagpad;
   fprintf(stderr,"PAD1149 %s %u %u %u\n",tensor1149.c_str(),width,pitch,count);
   packedBytes1149+=length+length/1024;
  }else packedBytes1149+=size+2*size/1024;
  Q8A8View cached=q;cached.out=nullptr;
  if(!projected1149.emplace(key1149,cached).second)exit(249);
  if(!retained1149.insert((void*)q.weight).second||!retained1149.insert((void*)q.scales).second)exit(250);
  return q;
 };

 unsigned locI=shard?768:2304,istart=shard?rank*768:0;
 auto sg=proj("w1",I,H,istart,locI),su=proj("w3",I,H,istart,locI),sd=proj("w2",H,I,off,O);
 auto sc=alloc<int8_t>(3*R*I);auto sl=alloc<float>(3*R*I/32);auto ss=alloc<int>(R*I/32);
 unsigned char* input369[3]={};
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
 auto sub=alloc<float>(R*H);auto w=alloc<float>(H);
 vector<HcMix> em(3*R);

 vector<unsigned> token408(3*R);
 vector<float> stream408(12*R*D);
 {
  Packet327 chunks445[3];packet=chunks445;
  const unsigned widths[]={1920,1280,1920},offset[]={0,1920,3200};
  const size_t meta=3*R*(4+96);
  if(split)for(unsigned k=1;k<=2;k++)chunks445[k].resize(meta+active1149*4*R*widths[k]*4);
  if(rank==0||rank==3){
   const bool triple1405=active1149==3&&resume1149[0]&&resume1149[1]&&resume1149[2];
   if(triple1405&&dprintf(front958,"0 0 0 5\n")<=0)return 142;
   vector<unsigned> drafts1405[3];
   vector<float> rows(H*12*R);
   auto start1405=chrono::steady_clock::now();
   for(unsigned j=0;j<3;j++){
    auto stamp=chrono::steady_clock::now();
    if(j>=active1149){
     copy_n(token408.data(),R,token408.data()+j*R);
     copy_n(em.data(),R,em.data()+j*R);
     copy_n(rows.data(),4*R*H,rows.data()+j*R*4*H);
     continue;
    }
    unsigned token=next1149[j];
    vector<unsigned> draft(R);
    if(forced1149[j]){
     copy_n(suffix1149[j],forced1149[j],draft.begin());
     token=draft[0];
    }else{
     if(!resume1149[j]||predicted1149[j][0]!=token)return 142;
     copy_n(predicted1149[j],6,draft.begin());
    }
    for(unsigned t:draft)if(t>=129280)return 142;
    string line=string(getenv(j==2?"TP3_SHA_C":j?"TP3_SHA_B":"TP3_SHA_A"))+" "+to_string(begins[j])+" "+to_string(id1149[j])+" "+to_string(unsigned(resume1149[j]));
    for(unsigned t:draft)line+=" "+to_string(t);
    if(dprintf(front958,"%s\n",line.c_str())<=0)return 142;
    drafts1405[j]=draft;
    if(triple1405&&j<2)continue;
    for(unsigned slot1405=triple1405?0:j;slot1405<=j;++slot1405){
    auto get=[&](void* p,size_t bytes){
     if(recv(front958,p,bytes,MSG_WAITALL)!=ssize_t(bytes))exit(143);
    };
    get(&token408[slot1405*R],4*R);get(rows.data()+slot1405*R*4*H,16*H*R);get(&em[slot1405*R],96*R);
    if(!equal(drafts1405[slot1405].begin(),drafts1405[slot1405].end(),token408.begin()+slot1405*R))return 144;
    fprintf(stderr,"FRONT1149 %u %u %u %u %.6f\n",seq,slot1405,begins[slot1405],drafts1405[slot1405][0],chrono::duration<double,milli>(chrono::steady_clock::now()-stamp).count());
    stamp=chrono::steady_clock::now();
   }
   }
   if(triple1405)fprintf(stderr,"FRONTGROUP1405 %u %.6f\n",seq,chrono::duration<double,milli>(chrono::steady_clock::now()-start1405).count());
   for(unsigned i=0;i<12*R;i++)memcpy(stream408.data()+i*D,rows.data()+i*H,D*4);
   if(split)for(unsigned k:{2u,1u}){
    auto p=chunks445[k].cpu;
    memcpy(p,token408.data(),3*R*4);memcpy(p+3*R*4,em.data(),3*R*96);
    for(unsigned i=0;i<active1149*4*R;i++)memcpy(p+meta+i*widths[k]*4,rows.data()+i*H+offset[k],widths[k]*4);
    io(0,k,true);
   }
  }else{
   if(rank==1){io(0,2,false);io(1,2,true);io(0,1,false);}else io(1,2,false);
   auto p=chunks445[rank].cpu;
   memcpy(token408.data(),p,3*R*4);memcpy(em.data(),p+3*R*4,3*R*96);
   memcpy(stream408.data(),p+meta,active1149*4*R*D*4);
   for(unsigned j=active1149;j<3;j++)copy_n(stream408.data(),4*R*D,stream408.data()+j*4*R*D);
  }
  packet=parts;
 }
 auto ex=gpu(em);
 FILE* file343=fopen("../expert335/site363_343","rb");if(!file343)return 41;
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

 bool fused1149=false,wide1149=false;
 // Reserve separate projection outputs for each of three 6-row slots.
 auto input1149=alloc<int8_t>(3*R*H);
 auto batchDelta1149=alloc<float>(3*R*H/32);
 auto sum1149=alloc<int>(3*R*H/32);
 auto qa1149=alloc<float>(3*R*1280);
 auto batchedKV1149=alloc<float>(3*R*512);
 auto qb1149=alloc<float>(3*R*ng*4096);
 auto normCode1149=alloc<int8_t>(3*R*1280);
 auto normDelta1149=alloc<float>(3*R*40);
 auto normSum1149=alloc<int>(3*R*40);
 bool batch1149=false;
 auto wideInput1362=alloc<float>(3*R*H);
 Packet327 xp[3][3],mp[3][3],ap[3][3];
 auto st2=alloc<float>(4*R*D);
 auto st3=alloc<float>(4*R*D);
 OK(hipMemcpy(st3,stream408.data()+8*R*D,4*R*D*4,hipMemcpyHostToDevice));
 OK(hipMemcpy(st,stream408.data(),4*R*D*4,hipMemcpyHostToDevice));
 OK(hipMemcpy(st2,stream408.data()+4*R*D,4*R*D*4,hipMemcpyHostToDevice));
 drop393(stream408);

 auto first=alloc<int8_t>(R*H);auto firstd=alloc<float>(R*H/32);
 for(int j=0;j<3;j++)for(int k=0;k<3;k++){
  unsigned n=k==1?2:3;
  if(split){mp[j][k].resize(R*n*741*4);mp[j][k].n=R*n*101*4;ap[j][k].resize(R*n*(640*4+(selective?720:0)));}
  else if(rank<3)xp[j][k].resize(R*n*640*4);
 }
 auto transfer=[&](Packet327* p,bool wait1149=true){if(rank<3){activation367=(p==ap[0]||p==ap[1]||p==ap[2]);bool stream1149=!joined1149[0]&&activation367&&layer373&&consumer377!=8&&consumer377!=14&&consumer377!=20&&!(consumer377>=24&&consumer377%4==0)&&(seq%15>0&&seq%15<9);
  kind1149=activation367?3:2;exchange(p,stream1149);kind1149=2;activation367=false;}if(wait1149)OK(sync1149());};
 auto prep=[&](int j,auto& view,Packet327* packet,auto& cv){mark(1);
  auto st=j==2?st3:j?st2:mix.stream;
  nv.hc_stream=st;nv.mixes=ex+j*R;
   hipLaunchKernelGGL((hcc::mix_partial_kernel<hc_spec>),dim3(4*D/640,(R+hcc::mix_tile-1)/hcc::mix_tile),dim3(800),0,0,st,mix.fn,D,R,4*D/640,(float*)mp[j][rank].gpu);
   partial340<<<R,D/20>>>(nv,(float*)mp[j][rank].gpu+R*(D/640)*100);
mark(1);
 };
 auto mixLast=mix.out;auto mixFirst=alloc<HcMix>(R);
 auto mixThird=alloc<HcMix>(R);
 auto emit=[&](int j){mark(2);if(!layer373)nv.mixes=ex+j*R;
  mix.out=j==2?mixThird:j?mixLast:mixFirst;
  nv.hc_stream=j==2?st3:j?st2:st;
  nv.out=(float*)ap[j][rank].gpu;nv.codes=selective?(int8_t*)(ap[j][rank].gpu+R*D*4):nullptr;
  nv.deltas=selective?(float*)(ap[j][rank].gpu+R*D*5):nullptr;
   if(consumer377==20){nv.codes=nullptr;nv.deltas=nullptr;}else if(layer373&&(consumer377!=8&&consumer377!=14&&!(consumer377>=24&&consumer377%4==0))){nv.out=nullptr;nv.codes=(int8_t*)ap[j][rank].gpu;nv.deltas=(float*)(ap[j][rank].gpu+R*D);}
   cat340<<<R*100,32>>>((float*)mp[j][0].gpu,(float*)mp[j][1].gpu,(float*)mp[j][2].gpu,mix.partial,1);
   hipLaunchKernelGGL((mix419),dim3(R),dim3(32),0,0,mix.partial,mix.base,mix.scale,H*4,32,mix.iters,mix.hc_eps,mix.norm_eps,mix.out);


   cat340<<<R,32>>>((float*)mp[j][0].gpu+R*300,(float*)mp[j][1].gpu+R*200,(float*)mp[j][2].gpu+R*300,squares,1);
   if(wide1149){
    if(!layer373||!split||R!=6||selective||consumer377==20)exit(247);
    auto f=nv;f.weight-=S;
    wideEmit1149<<<R,256>>>(f,(float*)ap[j][0].gpu,(float*)ap[j][1].gpu,(float*)ap[j][2].gpu,squares,(float*)mp[j][0].gpu+R*303,(float*)mp[j][1].gpu+R*202,(float*)mp[j][2].gpu+R*303);
    OK(hipGetLastError());
   }else if(fused1149){
    if(j>=active1149||!layer373||!split||R!=6)exit(247);
    auto f=nv;f.weight-=S;f.n=f.a8_stride=f.out_stride=H;
    f.codes=j?codes:first;f.deltas=j?deltas:firstd;f.sums=totalSums;
    if(batch1149){
     f.codes=input1149+j*R*H;f.deltas=batchDelta1149+j*R*H/32;f.sums=sum1149+j*R*H/32;
    }
    emit1149<<<R,256>>>(f,squares,(float*)mp[j][0].gpu+R*303,(float*)mp[j][1].gpu+R*202,(float*)mp[j][2].gpu+R*303);
    OK(hipGetLastError());
   }else emit340<<<R,D/20>>>(nv,squares);
mark(2);
 };

 file343=fopen("../expert335/site363_344","rb");if(!file343)return 44;
 vector<float> sink(64),cn(512),ikn(128);vector<uint16_t> ik(512*128);
 get343(sink);get343(cn);get343(ik);get343(ikn);
 if(fgetc(file343)!=EOF)return 45;fclose(file343);
 unsigned T=3*R,cap=1152,heads=ng*8,hw=heads*512;
 vector<uint64_t> positions(2*T);vector<attn::RopeRow> rot(2*T);
 vector<unsigned> indices(T*512),counts(T);

 const size_t halves1149=3*stride455,full1149=3*fullOffset464;
 constexpr size_t window1149=3*1152*528;
 const size_t anchorOffset1149=(3*halves1149+full1149)*356+38*window1149;

 static uint8_t* pool1149=nullptr;
 if(capacity1186!=before1186){
  auto dst=alloc<uint8_t>(anchorOffset1149);
  if(!dst||!retained1149.insert(dst).second)return 243;
  if(before1186){
   OK(hipDeviceSynchronize());
   size_t srcAt=0,dstAt=0;
   for(unsigned g=0;g<4;g++){
    size_t oldRows=(g==3?before1186+128:before1186/2);
    size_t newRows=(g==3?fullOffset464:stride455);
    for(size_t width:{288u,68u})for(int lane=0;lane<3;lane++){
     OK(hipMemcpy(dst+dstAt,pool1149+srcAt,oldRows*width,hipMemcpyDeviceToDevice));
     srcAt+=oldRows*width;dstAt+=newRows*width;
    }
   }
   if(srcAt+38*window1149!=sizes1149.at(pool1149)||dstAt+38*window1149!=anchorOffset1149)return 243;
   OK(hipMemcpy(dst+dstAt,pool1149+srcAt,38*window1149,hipMemcpyDeviceToDevice));
   if(!retained1149.erase(pool1149))return 243;
   OK(hipFree(pool1149));
  }
  pool1149=dst;
  fprintf(stderr,"GROW1186 %u %u %u %zu\n",seq,before1186,capacity1186,anchorOffset1149);
 }
 static vector<unsigned> tokens1149[3];
 static uint8_t carry1149[3][3][4096];
 unsigned win1149=0,group1149=0;
 bool save1149[3]={};
 unsigned bases[3]={};
 auto saveEnd1149=[&](unsigned j){return begins[j]+real1149[j];};
 auto fileTag=[&](unsigned j){return string(getenv("CKPT_RUN"))+"."+to_string(seq)+"."+to_string(id1149[j])+"."+to_string(saveEnd1149(j));};
 auto candidates1149=alloc<unsigned char>(3*3*R*4096);
 auto kv1149=[&](unsigned i){return pool1149+i*halves1149*356;};
 auto ix1149=[&](unsigned i){return kv1149(i)+(i==3?full1149:halves1149)*288;};

 if(odd366)return 145;
 for(unsigned t=0;t<T;t++){
  positions[T+t]=begins[t/R]+t%R;rot[T+t]=attn::rope_row(attn::RopeKind::compressed,begins[t/R]+t%R);
  counts[t]=512;
 }
 fill(indices.begin(),indices.end(),~0u);
 auto ck=kv1149(0);auto ir=gpu(indices);auto count=gpu(counts);auto pos=gpu(positions);auto rp=gpu(rot);auto sinks=gpu(sink);
 auto ring=pool1149+(3*halves1149+full1149)*356;



// Load an even-position base plus a separately persisted suffix exactly once.
// Keep one immutable host buffer per process. All lanes have independent cursors.
struct Tail1149 {
 std::vector<unsigned char> bytes;
 bool valid=false;
 static bool match(SHA256_CTX& ctx,const std::string& expected){
  unsigned char hash[32];char hex[65];
  if(!SHA256_Final(hash,&ctx))return false;
  for(int i=0;i<32;i++)snprintf(hex+2*i,3,"%02x",unsigned(hash[i]));
  return expected==hex;
 }
 bool load(const std::string& base,const std::string& part,unsigned start,unsigned end,
           const std::string& prefixHash,const std::string& expected){
  if(valid||!start||start%2||end<=start||end>262144)return false;
  FILE* a=fopen(base.c_str(),"rb");if(!a)return false;
  FILE* b=fopen(part.c_str(),"rb");if(!b){fclose(a);return false;}
  SHA256_CTX ha,hb;
  size_t len=4ull*end+38*128*528+356ull*(3*(end/2)+end)+12288*(end%2);
  bytes.resize(len);
  size_t offset=0;
  auto readBlock=[&](FILE* f,size_t n){
   if(n>len-offset)return false;
   auto p=bytes.data()+offset;
   if(n&&fread(p,1,n,f)!=n)return false;
   if(f==a&&n&&!SHA256_Update(&ha,p,n))return false;
   offset+=n;return true;
  };
  auto merge=[&](){
   if(!SHA256_Init(&ha)||!SHA256_Init(&hb))return false;
   if(!readBlock(a,start*4)||!readBlock(b,(end-start)*4))return false;
   for(unsigned layer=2;layer<40;layer++){
    if(!readBlock(a,128*528))return false;
    offset-=128*528;
    if(!readBlock(b,128*528))return false;
    if(layer==2||layer==8||layer==14||layer==20){
     unsigned ratio=layer==20?1:2;
     for(unsigned width:{288u,68u}){
      if(!readBlock(a,start/ratio*width)||!readBlock(b,(end/ratio-start/ratio)*width))return false;
     }
     if(ratio==2&&end%2&&!readBlock(b,4096))return false;
    }
   }
   return offset==len&&fgetc(a)==EOF&&feof(a)&&!ferror(a)&&fgetc(b)==EOF&&feof(b)&&!ferror(b)
      &&match(ha,prefixHash)&&SHA256_Update(&hb,bytes.data(),len)&&match(hb,expected);
  };
  bool ok=merge();
  int ca=fclose(a),cb=fclose(b);
  valid=ok&&!ca&&!cb;
  if(!valid)bytes.clear();
  return valid;
 }
 const unsigned char* take(size_t& cursor,size_t n)const{
  if(!valid||cursor>bytes.size()||n>bytes.size()-cursor)return nullptr;
  auto p=bytes.data()+cursor;cursor+=n;return p;
 }
};

 static Tail1149 banks1149[bankCount1149];
 auto load1149=[rank](Tail1149& cached1149,const Record1149& record)->int{
  auto& request1149=record.key;
  auto& parent1149=record.parent;
  auto& stateHash1149=record.stateHash;
  auto& baseHash1149=record.baseHash;
  auto& part1149=record.part;
  unsigned cacheStart1149=record.start,cacheEnd1149=record.end;
   auto stem=string("../job453-")+parent1149;
   if(cacheStart1149<cacheEnd1149){
   if(!cached1149.load(stem+".tail",stem+".delta748."+part1149+"."+to_string(cacheEnd1149)+"."+to_string(rank),
                     cacheStart1149,cacheEnd1149,baseHash1149,stateHash1149))return 249;
   }else{
   if(cacheStart1149!=cacheEnd1149||stateHash1149!=baseHash1149)return 249;
   auto file1149=fopen((stem+".full779."+to_string(rank)).c_str(),"rb");
   if(!file1149)return 249;
   cached1149.bytes.resize(record.size);
   bool full1149=fread(cached1149.bytes.data(),1,record.size,file1149)==record.size && fgetc(file1149)==EOF && !ferror(file1149);
   SHA256_CTX digest1149;
   if(fclose(file1149)||!full1149||!SHA256_Init(&digest1149)||!SHA256_Update(&digest1149,cached1149.bytes.data(),record.size)||!Tail1149::match(digest1149,stateHash1149))return 249;
   cached1149.valid=true;
   }
   SHA256_CTX hash;
   if(!SHA256_Init(&hash)||!SHA256_Update(&hash,cached1149.bytes.data(),cacheEnd1149*4ull)||!Tail1149::match(hash,request1149))return 249;
   if(cached1149.bytes.size()!=record.size)return 249;
  return 0;
 };
 // A future owns its temporary until successful validation. No worker reads
 // pending bytes. Only reserve unused capacity, never evict for a prediction.
 static std::future<Tail1149> pendingLoad1149;
 static string pendingKey1149;
 static unsigned reserved1149=bankCount1149;
 static unsigned queuedEnd1149=0;
 if(pendingLoad1149.valid()){
  bool needed=false;
  for(const auto& key:identity1149)if(key==pendingKey1149)needed=true;
  if(needed||pendingLoad1149.wait_for(chrono::milliseconds(0))==std::future_status::ready){
   auto then=chrono::steady_clock::now();
   auto loaded=pendingLoad1149.get();
   if(loaded.valid){
    banks1149[reserved1149]=std::move(loaded);
    identities1149[reserved1149]=pendingKey1149;
    pinned1149[reserved1149]=needed;
   }
   fprintf(stderr,"JOIN1149 %u %u %d %d %.4f\n",seq,queuedEnd1149,int(needed),int(banks1149[reserved1149].valid),chrono::duration<double,milli>(chrono::steady_clock::now()-then).count());
   reserved1149=bankCount1149;
  }else pinned1149[reserved1149]=true;
 }
 static string generationIdentity1149[3];
 for(unsigned i=0;i<3;i++){
  if(resume1149[i]&&generationIdentity1149[id1149[i]]!=identity1149[i])return 207;
  generationIdentity1149[id1149[i]]=identity1149[i];
  unsigned k=0;
  while(k<bankCount1149&&identities1149[k]!=identity1149[i])k++;
  if(k==bankCount1149){
   for(unsigned candidate=0;candidate<bankCount1149;candidate++){
    if(pinned1149[candidate])continue;
    if(identities1149[candidate].empty()){k=candidate;break;}
    if(k==bankCount1149||banks1149[candidate].bytes.size()<banks1149[k].bytes.size())k=candidate;
   }
   if(k==bankCount1149)return 207;
   banks1149[k].valid=false;
   identities1149[k]=identity1149[i];
   fprintf(stderr,"REBIND1149 %u %u %u\n",seq,k,records1149[i].end);
  }
  pinned1149[k]=true;
  bank1149[i]=k;
 }

 if(seq&&!pendingLoad1149.valid()){
  const auto r=record1149("NEXT1149_");
  const string key=r.key+r.parent+r.baseHash+r.stateHash+":"+to_string(r.start)+":"+to_string(r.end)+":"+r.part;
  bool present=false;
  unsigned vacant=bankCount1149;
  for(unsigned k=0;k<bankCount1149;k++){
   if(identities1149[k]==key)present=true;
   if(!pinned1149[k]&&identities1149[k].empty())vacant=k;
  }
  if(!present&&vacant<bankCount1149){
   pendingKey1149=key;reserved1149=vacant;queuedEnd1149=r.end;
   pendingLoad1149=std::async(std::launch::async,[load1149,r,seq](){
    Tail1149 value;
    auto start=chrono::steady_clock::now();
    if(load1149(value,r))value.valid=false;
    fprintf(stderr,"PRELOAD1149 %u %u %d %.4f\n",seq,r.end,int(value.valid),chrono::duration<double,milli>(chrono::steady_clock::now()-start).count());
    return value;
   });
  }
 }
 auto cache1149=[&](unsigned j)->Tail1149&{return banks1149[bank1149[j]];};
 size_t cursor1149[3]={};
 bool delta1149[3]={};
 FILE* disks[3];// Each stream owns its history. References are consumed before any append.
 const unsigned* history1149[3]={};
 for(unsigned j=0;j<3;j++)for(unsigned k=0;k<j;k++)if(id1149[j]==id1149[k])return 158;
 for(unsigned j=0;j<3;j++){
  string path=req457[j]+".tail";
  if(skip464[j]&&!half1149[j]){
   auto it=pending1149.find({req457[j],begins[j]});
   if(it==pending1149.end()||it->second>=seq)return 230;
   path=req457[j]+".slot1149."+to_string(it->second)+"."+to_string(begins[j])+"."+to_string(rank);
   fprintf(stderr,"CHAIN1149 %u %u %u %u\n",seq,j,begins[j],it->second);
  }
  if(resume1149[j]){
   if(tokens1149[id1149[j]].size()!=begins[j])return 158;
   history1149[j]=tokens1149[id1149[j]].data();
   disks[j]=nullptr;continue;
  }
  if(begins[j]!=records1149[pick1149[j]].end||path!=req457[j]+".tail")return 248;
  const auto& record=records1149[pick1149[j]];
  auto& cached1149=cache1149(j);
  const bool first1149=!cached1149.valid;
  if(first1149){
   if(load1149(cached1149,record))return 249;
   fprintf(stderr,"BOUNDKV1149 %u %u %u\n",seq,record.start,record.end);
  }
  const auto tokens=cache1149(j).take(cursor1149[j],4ull*begins[j]);
  if(!tokens)return 158;
  auto& owned=tokens1149[id1149[j]];
  owned.resize(begins[j]);
  memcpy(owned.data(),tokens,4ull*begins[j]);
  history1149[j]=owned.data();
  disks[j]=nullptr;delta1149[j]=true;
  fprintf(stderr,"DELTAKV1149 %u %u %u %zu\n",seq,j,unsigned(first1149),cached1149.bytes.size());
 }
 auto restore413=[&](unsigned j,void* dev,size_t n){
  if(!delta1149[j])exit(159);
  auto data=cache1149(j).take(cursor1149[j],n);
  if(!data)exit(159);
  OK(hipMemcpy(dev,data,n,hipMemcpyHostToDevice));
 };
 auto window413=[&](){
  if(cap!=1152||T!=18)exit(160);
  if(win1149>=38)exit(224);
  ring=pool1149+(3*halves1149+full1149)*356+window1149*win1149++;
  for(unsigned j=0;j<3;j++){
   if(resume1149[j])continue;
   OK(hipMemset(ring+id1149[j]*cap*528,0,cap*528));
   unsigned at=(begins[j]-128)%cap,n=min(128u,cap-at);
   restore413(j,ring+(id1149[j]*cap+at)*528,n*528);
   if(n<128)restore413(j,ring+id1149[j]*cap*528,(128-n)*528);
  }
 };
 unsigned lane457=stride455;
 auto prior1149=alloc<float>(3072);
 auto valid1149=gpu(vector<unsigned>{begins[0]%2,begins[1]%2,begins[2]%2});
 auto history413=[&](unsigned char* kv413,unsigned char* ix413,unsigned ratio){
  for(unsigned j=0;j<3;j++){
   if(group1149>=4||kv413!=kv1149(group1149)||ix413!=ix1149(group1149))exit(243);
   if(resume1149[j]){
    if(ratio==2&&(j<active1149)&&begins[j]%2)OK(hipMemcpy(prior1149+j*1024,carry1149[group1149][id1149[j]],4096,hipMemcpyHostToDevice));
    continue;
   }
   unsigned n=begins[j]/ratio;
   auto kv=kv413+id1149[j]*lane457*288;
   auto ix=ix413+id1149[j]*lane457*68;
   unsigned m=(begins[j]+R)/ratio;
   if(m>lane457||begins[j]!=records1149[pick1149[j]].end)exit(251);
   OK(hipMemset(kv+n*288,0,(m-n)*288));
   OK(hipMemset(ix+n*68,0,(m-n)*68));
   // Reinitialize all compressed rows from the immutable host record at admission.
   restore413(j,kv,n*288);restore413(j,ix,n*68);
   if(ratio==2&&begins[j]%2)restore413(j,prior1149+j*1024,4096);
  }
  group1149++;
 };
 window413();
 rp+=T;pos+=T;
 constexpr unsigned tile=1;
 auto partial=alloc<float>(R*heads*attn::kMaxChunks*514);
 auto att=alloc<float>(R*hw);auto oc=alloc<int8_t>(R*hw);auto od=alloc<float>(R*hw/32);auto os=alloc<int>(R*hw/32);
 auto oa=proj("wo_a",8192,4096,fg*1024,ng*1024);oa.row_width=4352;
 oa.x_stride=hw;oa.per_group=1024;oa.codes=oc;oa.deltas=od;
 oa.a8_codes=alloc<int8_t>(3*R*ng*1024);oa.a8_deltas=alloc<float>(3*R*ng*32);oa.a8_sums=alloc<int>(R*ng*32);


 Packet327 pa[3][3];
 auto localc=oa.a8_codes;auto locald=oa.a8_deltas;
 if(rank<3)for(int j=0;j<3;j++)for(int k=0;k<3;k++)pa[j][k].resize(R*(k==1?8-left-right:k==0?left:right)*1152);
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
 z.width=4096;z.row_width=8448;
 auto halfc=alloc<int8_t>(R*8192);auto halfd=alloc<float>(R*256);

 unsigned missed1149=0,reducedA1149=0,reducedB1149=0;
 auto width1149=[&](unsigned j){
  unsigned n=__builtin_popcount((keepMask>>(6*j))&63u);
  if(!n||n>6||j>=active1149)exit(251);
  return n;
 };
 auto small1149=[&]<bool low>(Q8A8View v,unsigned n){
  if(!opt||v.rows!=6||v.count%16||v.first||(v.row_width!=8448&&v.row_width!=4352))exit(249);
  switch(n){
   case 1:direct1149<1,low><<<v.count/4,128>>>(v,v.row_width);break;
   case 2:direct1149<2,low><<<v.count/4,128>>>(v,v.row_width);break;
   case 3:direct1149<3,low><<<v.count/4,128>>>(v,v.row_width);break;
   case 4:direct1149<4,low><<<v.count/4,128>>>(v,v.row_width);break;
   case 5:direct1149<5,low><<<v.count/4,128>>>(v,v.row_width);break;

   default:exit(249);
  }
  OK(hipGetLastError());
  if(v.a8_codes)enqueue_quantize_a8(v.out,v.count,6,v.a8_codes,v.a8_deltas,v.a8_sums,nullptr);
 };
 auto startHalf=[&](unsigned half,bool first,unsigned n){mark(3);
  unsigned leaf=half*2;
  auto c0=halfc+half*R*4096;auto d0=halfd+half*R*128;
  gather327<<<R,256>>>((const uint4*)packet[leaf].gpu,(const uint4*)packet[1].gpu,(uint4*)c0,(uint4*)d0,R,half,left,right);
  OK(hipGetLastError());
  auto u=z;u.x_stride=4096;u.codes=c0;u.deltas=d0;u.k_offset=half*4096;
  u.accumulate=!first && rank!=2;
  if(rank==2&&!first){
   if(!opt||half!=0||u.rows!=6||u.row_width!=8448||u.width!=4096||u.a8_codes||u.count%16||u.first)exit(249);
   if(n<6)small1149.template operator()<true>(u,n);
   else{direct1149<6,true><<<u.count/4,128>>>(u,u.row_width);OK(hipGetLastError());}
   obs1149[15]++;
  }else if(n<6)small1149.template operator()<false>(u,n);
  else run352(u,nullptr);
  reducedB1149+=6-n;
  mark(3);
 };

 auto obLast=z.out;
 auto obThird=alloc<float>(R*wo);
 Packet327 bundle[3],reply[3],extra[3];
 bool trim1149=false;
 size_t trimBytes1149[2]={};
 auto move353=[&](Packet327* packet,int i,int k,bool push){ Span1149 meterSpan(8);
  if(loopback)return;
  auto &b=packet[k];
  auto range=[&](size_t offset,size_t end){
   if(offset>end||end>b.size())exit(96);
   while(offset<end){
    auto n=push?send(fd[i],b.data()+offset,end-offset,MSG_NOSIGNAL):recv(fd[i],b.data()+offset,end-offset,0);
    if(n<=0)exit(26);offset+=n;
   }
  };
  if(trim1149&&(packet==bundle||packet==extra)){
   const unsigned live=real1149[packet==extra];
   if(live<R){
    size_t stride=1920*4,sub=300*4,base=R*stride;
    if(k==1||b.size()!=R*(stride+sub))exit(96);
    range(0,live*stride);
    range(base,base+live*sub);
    if(push)trimBytes1149[i]+=(R-live)*(stride+sub);
    else{
     memset(b.data()+live*stride,0,(R-live)*stride);
     memset(b.data()+base+live*sub,0,(R-live)*sub);
    }
    return;
   }
  }
  range(0,b.size());
 };
 hipEvent_t* routeReady1149=nullptr;
 auto projectOut=[&](int j){auto start1149=now1149();obs1149[12+j]++;
  bool piggy=overlap377&&(j==1||j==2);auto preceding=j==2?extra:bundle;
  Task1149 read0,read2;
  z.out=j==2?obThird:j?obLast:obFirst;setbuf(j);
  if(rank==3){
   z.codes=oa.a8_codes;z.deltas=oa.a8_deltas;z.k_offset=0;z.accumulate=false;run352(z,nullptr);
   z.codes+=4096;z.deltas+=128;z.k_offset=4096;z.accumulate=true;run352(z,nullptr);
  }else{
   packet=pa[j];
   if(rank==1){
    Task1149 tx0([&]{io(0,1,true);});
    Task1149 tx1([&]{io(1,1,true);});
    Task1149 rhs([&]{io(1,2,false);if(piggy)read2=Task1149([&]{move353(preceding,1,2,false);});tx0.join();io(0,2,true);});
    io(0,0,false);elapsed1149(j,start1149);if(piggy)read0=Task1149([&]{move353(preceding,0,0,false);});tx1.join();
    Task1149 forward([&]{io(1,0,true);});
    startHalf(0,true,width1149(j));auto t1149=now1149();rhs.join();forward.join();elapsed1149(3+j,t1149);
   }else{
    Task1149 tx([&]{io(rank/2,rank,true);if(piggy){
     if(routeReady1149 && event1149(routeReady1149[j-1])!=hipSuccess)exit(249);
     move353(preceding,rank/2,rank,true);
    }});
    io(rank/2,1,false);elapsed1149(j,start1149);
    Task1149 incoming([&]{io(rank/2,2-rank,false);});
    startHalf(rank/2,true,width1149(j));auto t1149=now1149();tx.join();auto u1149=now1149();elapsed1149(3+j,t1149);incoming.join();elapsed1149(6+j,u1149);
   }
  }

  if(rank!=3){
   startHalf(rank==2?0:1,false,width1149(j));
   if(rank==1&&piggy){auto t1149=now1149();read0.join();read2.join();elapsed1149(6+j,t1149);}elapsed1149(9+j,start1149);

  }
 };
 if(mode>=9)setenv("WM_HEADS355","1",1);
 setenv("STRIX_DS41_PREFILL_SLABS","1",1);
 setenv("WM_BIG_PROMPT","1",1);

 static void* entry1149[7]={};
 auto fixedEntry1149=[&](unsigned slot,const auto& source){
  auto& ptr=entry1149[slot];
  if(!seq){
   if(ptr||source.empty())exit(241);
   ptr=(void*)gpu(source);
   if(!ptr||!retained1149.insert(ptr).second)exit(242);
  }
  if(!ptr)exit(243);
  return static_cast<decltype(gpu(source))>(ptr);
 };
 vector<float> n361(H),nq361(1280),raw361(T*H);
 vector<uint16_t> qw361,ww361,cw363,gw363;
 if(!seq){
  qw361.resize(4096*1280);ww361.resize(32*H);cw363.resize(512*H);gw363.resize(512*H);
  file343=fopen("../expert335/site361","rb");if(!file343)return 92;
  get343(n361);get343(nq361);get343(qw361);get343(ww361);
  if(fgetc(file343)!=EOF)return 93;fclose(file343);
  file343=fopen("../expert335/site363_361","rb");if(!file343)return 94;
  get343(cw363);get343(gw363);fclose(file343);
 }
 vector<attn::RopeRow> groups363(T);for(unsigned t=0;t<T;t++)groups363[t]=attn::rope_row(attn::RopeKind::compressed,positions[T+t]&~1u);
 auto gr363=gpu(groups363);
 F16RowsView cu363{},cg363{};
 cu363.weight=fixedEntry1149(2,cw363);cu363.width=cu363.x_stride=H;cu363.rows=R;cu363.count=cu363.out_stride=512;
 cu363.out=alloc<float>(R*512);cg363=cu363;cg363.weight=fixedEntry1149(3,gw363);cg363.out=alloc<float>(R*512);
 attn::hip::CompressView cv363{};
 cv363.rows=R;cv363.ratio=2;cv363.kv=cu363.out;cv363.score=cg363.out;cv363.norm=gpu(cn);
 cv363.wk=gpu(ik);cv363.knorm=gpu(ikn);
 vector<float> prior365(1024);
 auto prev365=gpu(prior365);auto prevScratch365=alloc<float>(1024);
 cv363.state_in=prev365;cv363.state_out=alloc<float>(1024);
 cv363.state_valid_in=gpu(vector<unsigned>{odd366});cv363.state_valid_out=alloc<unsigned>(1);
 auto iq359=alloc<float>(T*4096);auto iw359=alloc<float>(T*32);auto ic359=ix1149(0);history413(ck,ic359,2);
 F16RowsView qv361{},wv361{};
 qv361.weight=fixedEntry1149(0,qw361);qv361.width=qv361.x_stride=1280;qv361.count=qv361.out_stride=4096;
 wv361.weight=fixedEntry1149(1,ww361);wv361.width=wv361.x_stride=H;wv361.count=wv361.out_stride=32;
 constexpr unsigned block359=64;const unsigned C359=max(16384u,capacity1186/2);
 auto score359=alloc<float>(block359*C359);auto key359=alloc<unsigned>(block359*C359);
 auto prep359=alloc<uint8_t>(block359*attn::hip::kIdxPrepBytes);
 Packet327 indices359[3];
 const unsigned pos366=positions[T];
 const auto initial=warm_tp3::plan(pos366,R,2);
 unsigned n359=initial[0].query_rows;
 unsigned offsets359[]={0,n359,initial[2].query_first,R};
 bool share359=false;
 if(share359)for(int k=0;k<3;k++)indices359[k].resize((offsets359[k+1]-offsets359[k])*512*4);
 auto insert362=[&](unsigned j,unsigned i){
   unsigned t=(j*R)%T+i;
   attn::hip::WindowView win{kv.out+i*512,kweight,rp+t,pos+t,tile,cap,ring+id1149[j]*cap*528};
   attn::hip::enqueue_window_write(win,nullptr);
 };
 hipEvent_t ready362;OK(hipEventCreateWithFlags(&ready362,hipEventDisableTiming));
 Packet327 cp364[3];unsigned char pendingRow1149[3][4096];unsigned carries1149[3]={};
 bool csplit=false;
 if(csplit)for(unsigned k=0;k<3;k++)cp364[k].resize(initial[k].packet_bytes()+8196);
 unsigned chunk394=64;bool overlap398=false;
 auto search359=[&](unsigned j){
  unsigned base=(j*R)%T;
  unsigned lo=share359?offsets359[rank]:0,hi=share359?offsets359[rank+1]:R;
  unsigned first361=mode==17?0:lo,last361=mode==17?R:hi;
  auto xf=split?sub:nv.out;
  auto spans=warm_tp3::plan(begins[j],R,2);
  auto own=spans[rank%3];
  unsigned cfirst=csplit?own.compress_first:0,clen=csplit?own.slots*2:R;
  cv363.state_in=(begins[j]%2)?prior1149+j*1024:prev365;
  cv363.state_valid_in=valid1149+j;
  unsigned end365=csplit?cfirst+own.compress_rows:R;
  cu363.x=cg363.x=xf+cfirst*H;cu363.rows=cg363.rows=cv363.rows=end365-cfirst;
  enqueue_f16_rows_pair(cu363,cg363,nullptr);
  cv363.rope=gr363+base+cfirst;cv363.pos=pos+base+cfirst;cv363.kv_cache=ck+id1149[j]*lane457*288;cv363.idx_cache=ic359+id1149[j]*lane457*68;
  attn::hip::enqueue_compress(cv363,nullptr);
  if(group1149<1||group1149>3||csplit)exit(229);
  auto dst1149=candidates1149+((group1149-1)*3+j)*R*4096;
  OK(hipMemcpyAsync(dst1149,cu363.out,R*2048,hipMemcpyDeviceToDevice,nullptr));
  OK(hipMemcpyAsync(dst1149+R*2048,cg363.out,R*2048,hipMemcpyDeviceToDevice,nullptr));
  if(csplit){
   unsigned start=own.slot_first;
   auto dst=cp364[rank].gpu;
   for(unsigned k=0;k<3;k++){
    if(initial[k].packet_bytes()+4100<spans[k].packet_bytes())exit(241);
    cp364[k].n=spans[k].packet_bytes();
    unsigned row=real1149[j]-1;
    if(((begins[j]+real1149[j])&1)&&row>=spans[k].compress_first&&row<spans[k].compress_first+spans[k].compress_rows){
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
   OK(hipMemcpyAsync(dst,ck+(id1149[j]*lane457+start)*288,clen*144,hipMemcpyDeviceToDevice,nullptr));
   OK(hipMemcpyAsync(dst+clen*144,ic359+(id1149[j]*lane457+start)*68,clen*34,hipMemcpyDeviceToDevice,nullptr));
   OK(hipEventRecord(ready362,nullptr));
  }
  qv361.x=qa.out+first361*1280;wv361.x=xf+first361*H;
  qv361.rows=wv361.rows=last361-first361;
  qv361.out=iq359+(base+first361)*4096;wv361.out=iw359+(base+first361)*32;
  enqueue_f16_rows_pair(qv361,wv361,nullptr);
  if(csplit){
   OK(event1149(ready362));
   exchange(cp364);
   if((begins[j]+real1149[j])&1){
    unsigned found=0;
    for(unsigned k=0;k<3;k++)if(cp364[k].n>spans[k].packet_bytes()){
     memcpy(pendingRow1149[j],cp364[k].cpu+spans[k].packet_bytes(),4096);
     found++;
    }
    if(found!=1)exit(242);
    carries1149[j]++;
   }
   for(unsigned k=0;k<3;k++)if(k!=rank){
    unsigned start=spans[k].slot_first,n=2*spans[k].slots;
    if(spans[k].publishes_pending){
     OK(hipMemcpyAsync(cv363.state_out,cp364[k].gpu+n*178,4096,hipMemcpyDeviceToDevice,nullptr));
     OK(hipMemcpyAsync(cv363.state_valid_out,cp364[k].gpu+n*178+4096,4,hipMemcpyDeviceToDevice,nullptr));
    }
    OK(hipMemcpyAsync(ck+(id1149[j]*lane457+start)*288,cp364[k].gpu,n*144,hipMemcpyDeviceToDevice,nullptr));
    OK(hipMemcpyAsync(ic359+(id1149[j]*lane457+start)*68,cp364[k].gpu+n*144,n*34,hipMemcpyDeviceToDevice,nullptr));
   }
  }
  for(unsigned b=lo;b<hi;b+=chunk394){
   unsigned t=base+b,n=min(chunk394,hi-b);
   if((consumer377==8||consumer377==14)){mark(7);mark(9);}attn::hip::IndexView v{};
   v.rows=n;v.ratio=2;v.max_count=(begins[j]+R)/2;v.q=iq359+4096*t;v.w=iw359+t*32;
   v.rope=rp+t;v.pos=pos+t;v.idx_cache=ic359+id1149[j]*lane457*68;v.scores=score359;v.qprep=prep359;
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
    OK(event1149(ready362));
   }else{OK(sync1149());}
   exchange(indices359);
   for(unsigned k=0;k<3;k++)if(k!=rank)
    OK(hipMemcpyAsync(ir+(base+offsets359[k])*512,indices359[k].gpu,indices359[k].n,hipMemcpyDeviceToDevice,nullptr));
  }
 };
 auto scores427=alloc<float>(64*max(32768u,capacity1186));
 auto keys427=alloc<unsigned>(64*max(32768u,capacity1186));
 auto cand427=alloc<unsigned char>(size_t(T)*max457/8);OK(hipMemset(cand427,0,size_t(T)*max457/8));
 unsigned compactCount1149=0;
 auto attend=[&](unsigned j){
  if(consumer377>=24&&consumer377%4==0){
   unsigned base=j*R;
   {
    qv361.x=qa.out;wv361.x=split?sub:nv.out;qv361.rows=wv361.rows=R;
    qv361.out=iq359+base*4096;wv361.out=iw359+base*32;
    enqueue_f16_rows_pair(qv361,wv361,nullptr);
   }
   for(unsigned off=0;off<R;off+=R){
    unsigned t=base+off;
    attn::hip::SelectView sel{};sel.rows=R;sel.ratio=1;sel.max_count=begins[j]+R;sel.topk=512;
    sel.block_size=8;sel.cand_blocks=2048;sel.pool=attn::Pool::candidate_user;
    sel.pos=pos+t;sel.scores=scores427;sel.keys=keys427;sel.idx=ir+t*512;sel.idx_count=count+t;
    sel.candidates=cand427+base*(max457/8)+off*((begins[j]+R+7)/8);
    {
     attn::hip::IndexView v{};v.rows=R;v.ratio=1;v.max_count=begins[j]+R;
     v.q=iq359+t*4096;v.w=iw359+t*32;v.rope=rp+t;v.pos=pos+t;v.idx_cache=ic359+id1149[j]*lane457*68;
     v.scores=scores427;v.qprep=prep359;
     if(begins[j]>sel.cand_blocks*sel.block_size){
      v.candidates=sel.candidates;
      v.block_size=sel.block_size;
      sel.compact=true;
      compactCount1149++;
     }
     attn::hip::enqueue_index_scores(v,nullptr);attn::hip::enqueue_select(sel,nullptr);
    }
   }
  }

  if(!layer373||(consumer377==8||consumer377==14))search359(j);if((consumer377==8||consumer377==14)){mark(7);mark(11);}
  const unsigned n=width1149(j);
  missed1149+=R-n;
  {
   constexpr unsigned i=0;
   const unsigned t=(j*R)%T;
   // Input positions are consecutive. Each query sees only the preceding ring and its causal prefix.
   if(!n||n>6||cap<128+n)exit(251);
   attn::hip::AttentionView a{};
   a.rows=n;a.capacity=cap;a.topk=512;a.q=qb.out+i*hw;a.sink=sinks+fg*8;
   a.rope=rp+t;a.pos=pos+t;a.ring=ring+id1149[j]*cap*528;a.kv_cache=ck+id1149[j]*lane457*288;a.idx=ir+t*512;a.idx_count=count+t;
   a.partial=partial;a.o=att+i*hw;a.heads=heads;a.max_visible=640;
   a.codes=oc+i*hw;a.deltas=od+i*hw/32;a.sums=os+i*hw/32;
   if(mode!=19&&mode!=21){
    a.kv=kv.out;a.kv_norm=kweight;a.ring_out=ring+id1149[j]*cap*528;
   }
   attn::hip::enqueue_attention(a,nullptr);
  }
  if(n<6){small1149.template operator()<false>(oa,n);reducedA1149+=6-n;}
  else run352(oa,nullptr);
 };
 auto finish=[&](int j){
  mark(6);auto dst=j?codes:first;
  auto ddst=j?deltas:firstd;
  if(!split){
   if(rank<3)cat340<<<R,256>>>((float*)xp[j][0].gpu,(float*)xp[j][1].gpu,(float*)xp[j][2].gpu,sub,640);
   nv.hc_stream=mix.stream=j==2?st3:j?st2:st;mix.out=j==2?mixThird:j?mixLast:mixFirst;
   if(!layer373)nv.mixes=ex+j*R;
   nv.codes=dst;nv.deltas=ddst;
   direct419(mix);enqueue_norm(nv,nullptr);
  }else{
   if(layer373&&(consumer377!=8&&consumer377!=14&&!(consumer377>=24&&consumer377%4==0))){
    if(!fused1149){
    auto p0=ap[j][0].gpu,p1=ap[j][1].gpu,p2=ap[j][2].gpu;
    cat340<<<R,256>>>((int8_t*)p0,(int8_t*)p1,(int8_t*)p2,dst,640);
    cat340<<<R,128>>>((float*)(p0+R*1920),(float*)(p1+R*1280),(float*)(p2+R*1920),ddst,20);
    sums340<<<R*20,256>>>(dst,totalSums,R*H);}
   }else if(selective){
    auto own=spans367[rank];
    unsigned lo=min(own.query_first,own.compress_first);
    unsigned end=max(own.query_first+own.query_rows,own.compress_first+own.compress_rows);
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

  if((layer373&&(consumer377!=8&&consumer377!=14))||!share359||mode<18)run352(qb,nullptr);setbuf(j);mark(6);mark(7);attend(j);mark((consumer377==8||consumer377==14)?11:7);
 };

 vector<float> gateweight,bias,img;
 if(!seq){
  gateweight.resize(384*H);bias.resize(384);img.resize(384);
  file343=fopen("../expert335/site363_350","rb");if(!file343)return 48;
  get343(fns);get343(base);get343(scale);get343(norm);get343(gateweight);get343(bias);get343(img);fclose(file343);
 }else{
  file343=fopen("../expert335/site363_350","rb");if(!file343)return 48;
  get343(fns);get343(base);get343(scale);get343(norm);fclose(file343);
 }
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
 RouterView router{};router.x=nn.out;router.weight=fixedEntry1149(4,gateweight);router.bias=fixedEntry1149(5,bias);router.bias_image=fixedEntry1149(6,img);
 router.rows=R;router.hidden=H;router.experts=384;router.top_k=6;router.route_scale=1.5f;
 router.scores=alloc<float>(R*384);
 router.ids=(unsigned*)(fs+R*160);router.weights=(float*)(router.ids+R*6);
 auto firstIds=alloc<unsigned>(R*6);auto firstWeights=alloc<float>(R*6);
 bool capture368=false;
 auto early368=alloc<uint8_t>(R*(96+5760+48));
 auto residual368=alloc<float>(R*D*4);
 auto state3=alloc<float>(R*D*4),post3=alloc<float>(R*D*4);
 auto thirdRoute=alloc<unsigned char>(R*5904),holdSecond=alloc<unsigned char>(R*5904);
 input369[2]=thirdRoute;
 Packet327 thirdBundle[3];
 for(int k=0;k<3;k++)thirdBundle[k].resize(R*(k==1?2:3)*740*4);
 auto snapshot368=[&](){
  if(!capture368)return;
  OK(hipMemcpyAsync(early368,buf,R*(96+5760+48),hipMemcpyDeviceToDevice,nullptr));
 };
 auto route=[&](int j){
  auto am=j==2?mixThird:j?mixLast:mixFirst;
  enqueue_hc_expand(j==2?obThird:j?obLast:obFirst,j==2?st3:j?st2:st,am,R,D,state,nullptr);
  if(capture368&&!j)OK(hipMemcpyAsync(residual368,state,R*D*16,hipMemcpyDeviceToDevice,nullptr));
  if(!split){
   direct419(fm);
   enqueue_hc_collapse(state,am,R,H,collapsed,nullptr);
  }else{
   auto px=(float*)bundle[rank].gpu;
   enqueue_hc_collapse(state,am,R,D,px,nullptr);
   hipLaunchKernelGGL((hcc::mix_partial_kernel<hc_spec>),dim3(4*D/640,(R+hcc::mix_tile-1)/hcc::mix_tile),dim3(800),0,0,state,fm.fn,D,R,4*D/640,px+R*D);
   OK(sync1149());
   if(mode==3)exchange(bundle);
   else{
    packet=bundle;
    if(rank==1){Task1149 left([&]{io(0,0,false);});io(1,2,false);left.join();}
    else io(rank/2,rank,true);
   }
   if(mode==3||rank==1){
    auto x0=(float*)bundle[0].gpu,x1=(float*)bundle[1].gpu,x2=(float*)bundle[2].gpu;
    cat340<<<R,256>>>(x0,x1,x2,collapsed,640);
    cat340<<<R*100,32>>>(x0+R*1920,x1+R*1280,x2+R*1920,fm.partial,1);
    hipLaunchKernelGGL((mix419),dim3(R),dim3(32),0,0,fm.partial,fm.base,fm.scale,H*4,32,fm.iters,fm.hc_eps,fm.norm_eps,fm.out);
   }
  }
  if(rank==3||rank==1||mode==3){enqueue_norm(nn,nullptr);{
   const char *fast1485=::getenv("STRIX_DS41_ROUTER_FAST");
   if(router.rows!=6||router.hidden!=5120||router.experts!=384||router.top_k!=6||router.fast||router.weight_bf16||(fast1485&&fast1485[0]=='1'))exit(247);
   auto exact1485=router; exact1485.staged=true;
   enqueue_router(exact1485,nullptr);
  }}
  if(split&&mode>=4){
   OK(sync1149());packet=reply;
   if(rank==1){Task1149 left([&]{io(0,1,true);});io(1,1,true);left.join();}
   else{io(rank/2,1,false);sums340<<<R*20,256>>>(fc,nn.sums,R*H);}
  }
  if(!j){
   snapshot368();
   OK(hipMemcpyAsync(firstIds,router.ids,R*24,hipMemcpyDeviceToDevice,nullptr));
   OK(hipMemcpyAsync(firstWeights,router.weights,R*24,hipMemcpyDeviceToDevice,nullptr));
  }
 };
 OK(sync1149());

 for(int k=0;k<3;k++)extra[k].resize(R*(k==1?2:3)*740*4);
 auto prepRoute=[&](int j,Packet327* bundle){mark(4);
  auto target375=j==2?state3:((layer373&&!j)?residual368:state);
  auto am=j==2?mixThird:j?mixLast:mixFirst;
  enqueue_hc_expand(j==2?obThird:j?obLast:obFirst,j==2?st3:j?st2:st,am,R,D,target375,nullptr);
  if(!layer373&&capture368&&!j)OK(hipMemcpyAsync(residual368,state,R*D*16,hipMemcpyDeviceToDevice,nullptr));
   auto px=(float*)bundle[rank].gpu;
   enqueue_hc_collapse(target375,am,R,D,px,nullptr);
   hipLaunchKernelGGL((hcc::mix_partial_kernel<hc_spec>),dim3(4*D/640,(R+hcc::mix_tile-1)/hcc::mix_tile),dim3(800),0,0,target375,fm.fn,D,R,4*D/640,px+R*D);
mark(4);
 };
 bool pair385=false;bool compact379=false,early381=false;
 auto inv379=alloc<float>(R);
 Packet327 wire[3][2];
 for(int j=0;j<3;j++)for(int side=0;side<2;side++)if(rank==1||rank==2*side)wire[j][side].resize(R*3748);
 auto selectRoute=[&](Packet327* bundle){mark(5);
  if(rank!=1){mark(5);return;}
    auto x0=(float*)bundle[0].gpu,x1=(float*)bundle[1].gpu,x2=(float*)bundle[2].gpu;
    cat340<<<R,256>>>(x0,x1,x2,collapsed,640);
    cat340<<<R*100,32>>>(x0+R*1920,x1+R*1280,x2+R*1920,fm.partial,1);
    hipLaunchKernelGGL((mix419),dim3(R),dim3(32),0,0,fm.partial,fm.base,fm.scale,H*4,32,fm.iters,fm.hc_eps,fm.norm_eps,fm.out);

  enqueue_norm(nn,nullptr);{
   const char *fast1485=::getenv("STRIX_DS41_ROUTER_FAST");
   if(router.rows!=6||router.hidden!=5120||router.experts!=384||router.top_k!=6||router.fast||router.weight_bf16||(fast1485&&fast1485[0]=='1'))exit(247);
   auto exact1485=router; exact1485.staged=true;
   enqueue_router(exact1485,nullptr);
  }if(compact379&&(bundle!=extra||pair385)){
   int j=bundle==thirdBundle?2:bundle==extra;
   scale379<<<R,256>>>(nn,inv379);
   for(int side=0;side<2;side++)wire379<true><<<R,256>>>((unsigned*)buf,(unsigned*)wire[j][side].gpu,R,side?0:1920,inv379);
  }
  mark(5);
 };
 auto sendRoute=[&](Packet327* data){ Span1149 meterSpan(5);
  if(rank==1){Task1149 left([&]{move353(data,0,0,false);});move353(data,1,2,false);left.join();}
  else move353(data,rank/2,rank,true);
 };
 auto replyRoute=[&](int j){ Span1149 meterSpan(6);
  if(compact379&&(!j||pair385)){
   if(rank==1){
    Task1149 left([&]{move353(wire[j],0,0,true);});
    move353(wire[j],1,1,true);left.join();
   }else{
    int side=rank/2;
    move353(wire[j],side,side,false);
    auto msg=(unsigned*)wire[j][side].gpu;
    auto target=j?input369[j]:early368;wire379<false><<<R,256>>>((unsigned*)target,msg,R,side?0:1920,nullptr);
    auto local=nn;local.codes=(int8_t*)(target+96*R);local.deltas=(float*)(target+R*(96+H));
    local379<<<R,256>>>(local,(float*)(j==2?thirdBundle:j?extra:bundle)[rank].gpu,msg,S,trim1149?real1149[j]:R);
   }
   if(rank==1&&!early381)snapshot368();
   return;
  }
  if(loopback&&rank!=1&&!layer373)memcpy(reply[1].cpu,history[j].data(),reply[1].n);
  if(rank==1){Task1149 left([&]{move353(reply,0,1,true);});move353(reply,1,1,true);left.join();}
  else{move353(reply,rank/2,1,false);if(!loopback&&mode==8)history[j].assign(reply[1].cpu,reply[1].cpu+reply[1].n);sums340<<<R*20,256>>>(fc,nn.sums,R*H);}
  if(!j){
   snapshot368();
   OK(hipMemcpyAsync(firstIds,router.ids,R*24,hipMemcpyDeviceToDevice,nullptr));
   OK(hipMemcpyAsync(firstWeights,router.weights,R*24,hipMemcpyDeviceToDevice,nullptr));
  }
 };
 OK(sync1149());
 capture368=true;idx=0;loopback=false;
 const auto initialSlots=active1149;
 if(initialSlots<1||initialSlots>3||!split||mode<7||rank>=3||!getenv("CKPT_RUN"))return 252;
 auto layerStart1149=now1149();
 if(split){
  prep(0,u,parts,comb);OK(sync1149());
  if(initialSlots>1)prep(1,v,other,co);transfer(mp[0]);
  emit(0);if(initialSlots>1){transfer(mp[1]);emit(1);}else OK(sync1149());transfer(ap[0]);
 }
   finish(0);

   if(initialSlots>1){transfer(ap[1]);finish(1);}
   if(initialSlots==1){
    OK(sync1149());projectOut(0);prepRoute(0,bundle);OK(sync1149());
    sendRoute(bundle);selectRoute(bundle);OK(sync1149());replyRoute(0);
   }else{
    if(initialSlots==3){prep(2,v,other,co);OK(sync1149());transfer(mp[2]);emit(2);OK(sync1149());transfer(ap[2],false);finish(2);}
    projectOut(0);prepRoute(0,bundle);OK(sync1149());
    projectOut(1);prepRoute(1,extra);sendRoute(bundle);
    selectRoute(bundle);OK(sync1149());
    Task1149 forward([&]{sendRoute(extra);});
    replyRoute(0);forward.join();
    selectRoute(extra);OK(sync1149());

    replyRoute(1);OK(sync1149());
    if(initialSlots==3){OK(hipMemcpy(holdSecond,buf,R*5904,hipMemcpyDeviceToDevice));
    projectOut(2);prepRoute(2,thirdBundle);OK(sync1149());
    sendRoute(thirdBundle);selectRoute(thirdBundle);OK(sync1149());
    replyRoute(2);OK(sync1149());
    OK(hipMemcpy(thirdRoute,buf,R*5904,hipMemcpyDeviceToDevice));
    OK(hipMemcpy(buf,holdSecond,R*5904,hipMemcpyDeviceToDevice));
    }
   }
 OK(sync1149());
 fprintf(stderr,"EARLY1149 %u %u %.6f\n",seq,initialSlots,chrono::duration<double,milli>(now1149()-layerStart1149).count());
 printf("ms 0 0\n");
 digest(st,4*R,D,S/640,D/640,"entryA");
 digest(st2,4*R,D,S/640,D/640,"entryB");
 digest((float*)ex,3*R,24,0,1,"entryMix");
 for(unsigned j=0;j<T;j+=R){
  unsigned start=j+(share359?offsets359[rank]:0),end=j+(share359?offsets359[rank+1]:R);
  for(unsigned r=start;r<end;r+=32){
   digest(iq359+r*4096,end-r,4096,r,1,"iq361");digest(iw359+r*32,end-r,32,r,1,"iw361");
  }
 }
 unsigned valid365=0;OK(hipMemcpy(&valid365,cv363.state_valid_out,4,hipMemcpyDeviceToHost));if(valid365!=(begins[initialSlots-1]+R)%2)return 95;
 if(odd366)digest(cv363.state_out,1,1024,0,1,"carry365");
 digest(ck,halfRows464,288,0,1,"compressed");digest(ic359,halfRows464,68,0,1,"ixcache");
 digest(ir,T,512,0,1,"selection");digest(count,T,1,0,1,"counts");
 OK(hipMemcpy(indices.data(),ir,T*512*4,hipMemcpyDeviceToHost));
 OK(hipMemcpy(counts.data(),count,T*4,hipMemcpyDeviceToHost));
 for(unsigned t=0;t<initialSlots*R;t++){
  if(counts[t]!=512)return 146;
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
  return req457[j]+".partial1149."+to_string(seq)+"."+to_string(end)+"."+to_string(rank);
 };
 char* fresh1149[3]={};size_t freshLen1149[3]={};FILE* saved464[3]={};
 auto snapshot464=[&](unsigned layer){
  for(unsigned j=0;j<3;j++){
   if(win1149!=38||group1149!=4||layer<2||layer>39)exit(244);
   auto ring=pool1149+(3*halves1149+full1149)*356+window1149*(layer-2);
   unsigned group=layer==2?0:layer==8?1:layer==14?2:3;
   auto ck=kv1149(group);auto ic359=ix1149(group);
   unsigned lane457=group==3?fullOffset464:stride455;
   // A padding ticket is never resumed as a client. All layers skip its compressed state.
   if(j>=active1149)continue;
   if(group<3 && ((begins[j]+real1149[j])&1)){
    unsigned row=real1149[j]-1;
    auto source=candidates1149+(group*3+j)*R*4096+row*2048;
    OK(hipMemcpy(pendingRow1149[j],source,2048,hipMemcpyDeviceToHost));
    OK(hipMemcpy(pendingRow1149[j]+2048,source+R*2048,2048,hipMemcpyDeviceToHost));
    memcpy(carry1149[group][id1149[j]],pendingRow1149[j],4096);
    carries1149[j]++;
   }
   if(!save1149[j])continue;
   auto put=[&](const unsigned char* src,size_t len){
    vector<unsigned char> data(min(len,size_t(1)<<20));
    for(size_t off=0;off<len;off+=data.size()){
     size_t n=min(len-off,data.size());
     OK(hipMemcpy(data.data(),src+off,n,hipMemcpyDeviceToHost));
     if(fwrite(data.data(),1,n,saved464[j])!=n)exit(224);
    }
   };
   unsigned end=begins[j]+real1149[j],at=(end-128)%cap;
   unsigned first1149=min(128u,cap-at);
   put(ring+(id1149[j]*cap+at)*528,first1149*528);
   if(first1149<128)put(ring+id1149[j]*cap*528,(128-first1149)*528);
   if(layer==2||layer==8||layer==14||layer==20){
    unsigned n=layer==20?end:end/2;
    unsigned old=bases[j]/(layer==20?1:2);
    put(ck+(id1149[j]*lane457+old)*288,(n-old)*288);
    put(ic359+(id1149[j]*lane457+old)*68,(n-old)*68);
    if(layer!=20&&(end&1)&&fwrite(pendingRow1149[j],1,4096,saved464[j])!=4096)exit(243);
   }
  }
 };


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

 OK(sync1149());
 next369=true;idx=0;
 input369[0]=early368;input369[1]=buf;
 unsigned active369=0;
 {
  vector<unsigned> used(384),ids369(N);
  for(unsigned slot=0;slot<initialSlots;slot++){auto src=input369[slot];
   OK(hipMemcpy(ids369.data(),src+R*(96+5760),N*4,hipMemcpyDeviceToHost));
   for(auto x:ids369){if(x>=384)return 98;used[x]++;}
  }
  for(auto x:used)active369+=x>0;
  fprintf(stderr,"ROUTES369 %u %u %u %u %u\n",rank,R,seed,odd366,active369);
 }


 vector<unsigned> selected1149(384);
 for(unsigned i=0;i<384;i++)selected1149[i]=i;
 auto load369=[&](unsigned k,size_t stride){
  auto begin1149=chrono::steady_clock::now();
  unsigned m=selected1149.size();
  if(!m||m>384||k>2||rank>2)exit(232);
  const unsigned layer=layer373?consumer377:2;
  if(layer<2||layer>39||k>2||m!=384)exit(244);
  auto& bank=expert1149[layer][k];
  if(bank){++hits1149;return bank;}
  if(seq)exit(245);
  auto ptr=importer1184.get(layer,k,size_t(m)*stride);
  if(!ptr||!live1149.insert(ptr).second||!sizes1149.emplace(ptr,size_t(m)*stride).second)exit(173);
  bank=ptr;
  if(!retained1149.insert(ptr).second)exit(246);
  bytes1149+=size_t(m)*stride;
  fprintf(stderr,"LOAD1149 %u %u %u %u %zu %.6f\n",layer373?consumer377:2,rank,k,m,stride,chrono::duration<double,milli>(chrono::steady_clock::now()-begin1149).count());
  return ptr;
 };
 for(auto z392:{sg,su,sd}){
  OK(hipFree(z392.out));
 }
 sg=proj("w1",I,H,istart,locI);su=proj("w3",I,H,istart,locI);sd=proj("w2",H,I,off,O);
 u.gate=v.gate=load369(0,u.expert_stride_bytes);
 u.up=v.up=load369(1,u.expert_stride_bytes);
 comb.out=result;co.out=second;
 gate(u,b,comb,0);gate(v,b2,co,1);OK(sync1149());

 d.weights=load369(2,d.expert_stride_bytes);
 if(split)exchange(parts);
 down(u,parts,comb);
 enqueue_hc_expand(result,residual368,(HcMix*)early368,R,D,st,nullptr);
 OK(sync1149());
 if(split)exchange(other);
 down(v,other,co);
 enqueue_hc_expand(second,state,(HcMix*)buf,R,D,st2,nullptr);
 OK(sync1149());
 gate(v,b2,co,2);OK(sync1149());exchange(other);down(v,other,co);
 enqueue_hc_expand(second,state3,(HcMix*)thirdRoute,R,D,st3,nullptr);OK(sync1149());
 digest(result,R,D,S/640,D/640,"firstMoe369");
 digest(second,R,D,S/640,D/640,"lastMoe369");
 digest(st,4*R,D,S/640,D/640,"firstPost369");
 digest(st2,4*R,D,S/640,D/640,"lastPost369");
 digest(sc,2*R,I,0,1,"sharedCodes369");
 digest(sl,2*R,I/32,0,1,"sharedScale369");
 digest(d.out,N,O,off/128,O/128,"raw369");
 digest(ck,halfRows464,288,0,1,"beforeCache373");
 OK(sync1149());

 layer373=true;next369=true;

 auto a373=alloc<HcMix>(R),b373=alloc<HcMix>(R);
 auto c373=alloc<HcMix>(R);
 auto cp373=[&](auto* dst,const auto* src,size_t n){OK(hipMemcpy(dst,src,n,hipMemcpyDeviceToDevice));};

 auto late373=alloc<unsigned char>(R*(96+5760+48));
 auto last373=alloc<float>(R*D*4),first373=alloc<float>(R*D*4);

 const unsigned R2=R*active1149,N2=N*active1149;
 fprintf(stderr,"WIDTH1149 %u %u\n",seq,active1149);
 auto joined385=makebuf();

 auto jointGate1149=alloc<float>(2*R2*locI);
 auto code385=alloc<int8_t>(R2*H);
 auto del385=alloc<float>(R2*H/32);
 auto ids385=alloc<unsigned>(N2),inverse387=alloc<unsigned>(N2);auto sorted387=alloc<float>(N2);
 auto wt385=alloc<float>(N2),raw385=alloc<float>(N2*O);
 auto sm385=alloc<int>(N2*local/32),ss385=alloc<int>(R2*locI/32);

 auto shared385=alloc<float>(R2*O),out385=alloc<float>(R2*O);
 auto async385=[](void* dst,const void* src,size_t bytes){
  OK(hipMemcpyAsync(dst,src,bytes,hipMemcpyDeviceToDevice,nullptr));
 };
 auto gate385=[&](){
  mark(0);
  if(R!=6||N!=36||O!=D||active1149<1||active1149>3)exit(251);
  pack1149<<<dim3((6*(5760+48)/16+255)/256,active1149),256>>>(input369[0],input369[1],input369[2],code385,del385,ids385,wt385);
  enqueue_build_prefill_expert_assignments(ids385,R2,K,384,(consumer377>=16?160:192),16,joined385,nullptr,0,384);
  mark(0);
 };
 unsigned rows388=R,slots388=N,groups390=3,cut1149=N;
 PrefillExpertAssignmentsBuffers queues388[8];
 const unsigned policy1149=0;
 const bool early1149=policy1149&1, joint1149=policy1149&2;
 Packet327 packets388[8][3];
 hipEvent_t ready388[8];
 for(unsigned j=0;j<8;j++){
  queues388[j]=makebuf();
  for(auto& packet:packets388[j])packet.resize((j<2?3:1)*(rows388+slots388)*864);
  OK(hipEventCreateWithFlags(&ready388[j],hipEventDisableTiming));
 }
 // First split exchange sends two thirds of routed results while the GPU computes
 // the rest. Final exchange includes all shared results.
 auto gate386=[&](unsigned j){
  const unsigned first1149=j?cut1149:0,slots388=groups390==1?N2:!j?cut1149:N2-cut1149;
  const unsigned rows388=slots388/K;
  mark(0);
  auto& queue=queues388[j];
  auto data=packets388[j][rank].gpu;
  if(narrow&&consumer377>3){
   filtered1056<<<1,128>>>(joined385,queue,first1149,slots388,keepMask);
   OK(hipGetLastError());
   OK(hipMemsetAsync(data,0,slots388*864,nullptr));
   OK(hipMemsetAsync(raw385+first1149*O,0,slots388*O*sizeof(float),nullptr));
   filteredCalls++;
  }else queues386<<<(max(slots388,N2/16+384)+255)/256,256>>>(joined385,queue,first1149,slots388);
  auto g=u;g.codes=code385;g.deltas=del385;
  g.routes=prefill_expert_assignments_view(queue,rows388,K,384,16);
  // queues386 keeps a contiguous list of nonempty intersections.
  // Each group consumes at least one of the slots in this packet.
  if(!slots388||slots388!=rows388*K||slots388>g.routes.max_batches)exit(247);
  g.routes.max_batches=slots388;
  g.act_codes=(int8_t*)data;g.act_deltas=(float*)(data+slots388*local);g.act_sums=sm385;
  static bool checkedG[4][2]={};
  bool audit=!checkedG[active1149][j] && consumer377==3;
  std::vector<unsigned char> gold;
  if(audit){
   setenv("ALT310","1",1);enqueue_prefill_gate_up(fmt,g,nullptr);unsetenv("ALT310");
   gold=snap1149(data,slots388*864);
   OK(hipMemset(data,0xff,slots388*864));
  }
  GateUpView q{};
  q.gate=g.gate;q.up=g.up;q.hidden=g.hidden;q.inter=g.inter;q.limit=g.limit;
  q.codes=g.codes;q.deltas=g.deltas;q.row_bytes=g.row_bytes;q.expert_stride_bytes=g.expert_stride_bytes;
  q.act_codes=g.act_codes;q.act_deltas=g.act_deltas;q.act_sums=g.act_sums;
  q.routes={queue.batch_expert,queue.batch_begin,queue.entry_rows,queue.entry_slots,slots388,16U,queue.batch_total};
  v954::gate608(q,nullptr,1);
  OK(hipGetLastError());
  if(audit){
   if(gold!=snap1149(data,slots388*864)){fprintf(stderr,"gate mismatch1149\n");exit(191);}
   checkedG[active1149][j]=true;fprintf(stderr,"GATE1149 %u %u %u\n",active1149,j,slots388);
  }
  if(R!=6||early1149||joint1149||sg.x_stride!=H||su.x_stride!=H||sg.out_stride!=locI||su.out_stride!=locI)exit(53);
  if(j+1==groups390){
   auto a=sg,c=su;a.rows=c.rows=R2;
   a.codes=c.codes=code385;a.deltas=c.deltas=del385;
   a.out=jointGate1149;c.out=jointGate1149+R2*locI;
   run352(a,nullptr);run352(c,nullptr);
   auto addr=data+slots388*864;
   enqueue_swiglu_a8(a.out,c.out,R2,locI,10.f,(int8_t*)addr,(float*)(addr+R2*locI),ss385,nullptr);
  }
  mark(0);
 };
 auto down386=[&](unsigned j){
  const unsigned first1149=j?cut1149:0,slots388=groups390==1?N2:!j?cut1149:N2-cut1149;
  const unsigned rows388=slots388/K;
  mark(8);
  auto p=packets388[j];
  auto x=p[0].gpu,y=p[1].gpu,z=p[2].gpu;
  const unsigned sharedRows1149=j+1==groups390?R2:0;
  static bool checkedCat1149[4][2]={};
  const bool checkCat1149=consumer377==3 && !checkedCat1149[active1149][j];
  auto readCat1149=[&](){
   auto a=snap1149(cc,slots388*2304);
   auto append=[&](const void* p,size_t n){auto b=snap1149(p,n);a.insert(a.end(),b.begin(),b.end());};
   append(dd,slots388*288);
   if(sharedRows1149){append(sc,R2*2304);append(sl,R2*288);}
   return a;
  };
  std::vector<unsigned char> expectedCat1149;
  if(checkCat1149){
  cat331<<<slots388,128>>>((uint4*)x,(uint4*)y,(uint4*)z,(uint4*)cc,48,48,48);
  cat331<<<slots388,32>>>((uint4*)(x+slots388*768),(uint4*)(y+slots388*768),(uint4*)(z+slots388*768),(uint4*)dd,6,6,6);
   if(sharedRows1149){
  auto a0=x+slots388*864,a1=y+slots388*864,a2=z+slots388*864;
  cat331<<<R2,128>>>((uint4*)a0,(uint4*)a1,(uint4*)a2,(uint4*)sc,48,48,48);
  cat331<<<R2,32>>>((uint4*)(a0+R2*768),(uint4*)(a1+R2*768),(uint4*)(a2+R2*768),(uint4*)sl,6,6,6);
   }
   expectedCat1149=readCat1149();
   OK(hipMemset(cc,0xff,slots388*2304));OK(hipMemset(dd,0xff,slots388*288));
   if(sharedRows1149){OK(hipMemset(sc,0xff,R2*2304));OK(hipMemset(sl,0xff,R2*288));}
  }
  assemble1149<<<slots388+sharedRows1149,192>>>((uint4*)x,(uint4*)y,(uint4*)z,(uint4*)cc,(uint4*)dd,(uint4*)sc,(uint4*)sl,slots388,sharedRows1149);
  OK(hipGetLastError());
  if(checkCat1149){
   if(expectedCat1149!=readCat1149())exit(193);
   checkedCat1149[active1149][j]=true;
   fprintf(stderr,"ASSEMBLE1149 %u %u %u %u\n",active1149,j,slots388,sharedRows1149);
  }
  auto dv=d;dv.codes=cc;dv.deltas=dd;dv.out=raw385+first1149*O;
  dv.routes=prefill_expert_assignments_view(queues388[j],rows388,K,384,16);
  // queues386 keeps a contiguous list of nonempty intersections.
  // Each group consumes at least one of the slots in this packet.
  if(!slots388||slots388!=rows388*K||slots388>dv.routes.max_batches)exit(247);
  dv.routes.max_batches=slots388;
  static bool checkedD[4][2]={};
  bool audit=!checkedD[active1149][j] && consumer377==3;
  std::vector<unsigned char> gold;
  if(audit){
   enqueue_prefill_down(fmt,dv,nullptr);
   gold=snap1149(dv.out,slots388*O*4);
   OK(hipMemset(dv.out,0xff,slots388*O*4));
  }
  auto& qd=queues388[j];
  RoutesProductView q{};q.weights=dv.weights;q.width=dv.width;q.outputs=dv.outputs;
  q.codes=dv.codes;q.deltas=dv.deltas;q.row_bytes=dv.row_bytes;q.expert_stride_bytes=dv.expert_stride_bytes;q.out=dv.out;
  q.routes={qd.batch_expert,qd.batch_begin,qd.entry_slots,qd.entry_slots,slots388,16U,qd.batch_total};
  v954::down608(q,nullptr,1);
  OK(hipGetLastError());
  if(audit){
   if(gold!=snap1149(dv.out,slots388*O*4)){fprintf(stderr,"down mismatch1149\n");exit(192);}
   checkedD[active1149][j]=true;fprintf(stderr,"DOWN1149 %u %u %u\n",active1149,j,slots388);
  }
  if(!j){
   invert387<<<(N2+255)/256,256>>>(N2,joined385.entry_slots,wt385,inverse387,sorted387);
   order387<<<(N2+255)/256,256>>>(N2,joined385.order,inverse387);
  }
  if(j+1!=groups390){mark(8);return;}
  auto sx=sd;sx.rows=R2;sx.codes=sc;sx.deltas=sl;sx.out=shared385;run352(sx,nullptr);
  auto cv=comb;cv.shared=shared385;cv.raw=raw385;cv.weights=sorted387;cv.rows=R2;
  cv.order=joined385.order;cv.low_counts=joined385.low_counts;cv.out=out385;
  enqueue_combine(cv,nullptr);
  // Expansion reads the combined output directly.
 };

 auto ck2_392=ck;
 auto ids2_392=ir;
 auto counts2_392=count;auto ixPrev403=ic359;
 auto fetch435=std::async(split?std::launch::async:std::launch::deferred,[&](){
   using namespace strix::deepseek41;
   const char* path="../target1214.partial";
   static const auto mdl=validate_target(strix::deepseek41::read_file(path));
   EngramHasher hasher(mdl.engram);
   if(hasher.layers()!=2||hasher.columns()!=24||mdl.engram.layer_ids.at(1)!=14)exit(186);
   vector<uint64_t> indices(48);
   FILE* file=fopen(path,"rb");if(!file)exit(187);
   auto read=[&](uint64_t offset,void* dst,size_t size){
    if(fseeko(file,offset,SEEK_SET)||fread(dst,1,size,file)!=size)exit(188);
   };
   vector<float> q,k;vector<uint8_t> packed1149;
   if(!seq){
   q.resize(4*H);k.resize(4*H);
   read(62475599872ULL,q.data(),16*H);read(62475681792ULL,k.data(),16*H);
   vector<uint16_t> weight(6144*5*D);
   for(unsigned j=0;j<5;j++)read(62475763712ULL+(j*H+S)*12288ULL,weight.data()+j*D*6144,2*D*6144);
   for(unsigned j=0;j<4;j++)for(unsigned i=0;i<D;i++){q[j*D+i]=q[j*H+S+i];k[j*D+i]=k[j*H+S+i];}
   q.resize(4*D);k.resize(4*D);
   auto packed=pack_f16_as_f8(weight,6144);if(!packed)exit(189);

   packed1149=move(*packed);
   }
   vector<uint8_t> bytes(3*R*24*264);
   vector<pair<uint64_t,unsigned>> requests;
   requests.reserve(3*R*24);
   if(!rank)for(unsigned t=0;t<3*R;t++){
    if(!(t%R)){hasher.reset();
     const unsigned span1149=mdl.engram.max_ngram_size;
     if(span1149<2)exit(186);
     unsigned end1149=begins[t/R];
     if(!seq&&!rank&&!t)fprintf(stderr,"HISTORY1149 %u %u\n",end1149,span1149-1);
     for(unsigned p=end1149>=span1149?end1149-(span1149-1):0;p<end1149;p++)hasher.push(history1149[t/R][p],indices);}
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
    for(int i=0;i<7;i++)threads.emplace_back(reader);
    reader();
    for(auto& t:threads)t.join();
    fprintf(stderr,"ROWS1149 %u %zu %zu %.3f\n",seq,requests.size(),groups.size()-1,chrono::duration<double,milli>(chrono::steady_clock::now()-ts).count());
   }
   fclose(file);
   return make_tuple(move(bytes),move(packed1149),move(q),move(k));
 });

 Packet327 taps1149[3];
 for(unsigned k=0;k<3;k++)taps1149[k].resize(3*R*3*(k==1?1280:1920)*4);
 unsigned ahead1149=0,deferred1409=0;
 // Only adjacent ordinary layers use the same ordered stream throughout.
 // Before any host reads the next mix, att373 synchronizes after prep373.
 auto ordinary1409=[](unsigned l){
  return l>=3&&l<=39&&l!=8&&l!=14&&l!=20&&!(l>=24&&l%4==0);
 };
 for(consumer377=3;consumer377<=39;consumer377++){fused1149=false;wide1149=false;
 if(consumer377>=37){
  for(unsigned j=0;j<3;j++){
   float* dst=(float*)taps1149[rank].gpu+j*R*3*D;
   tap1149<<<dim3((D+255)/256,R),256>>>(j==2?st3:j?st2:st,dst,D,consumer377-37);
   OK(hipGetLastError());
  }
 }
 auto begin1149=chrono::steady_clock::now();
 if(consumer377==8||consumer377==14)window413();
 string prefix377=consumer377==3?"../expert335/site373":"../expert335/site377_"+to_string(consumer377);
 fprintf(stderr,"START1149 %u %u %u %u\n",consumer377,rank,R,seed);
 // Keep these copies in stream order with prep373. No host access to the destinations.
 OK(hipMemcpyAsync(a373,early368,R*96,hipMemcpyDeviceToDevice,nullptr));
 OK(hipMemcpyAsync(b373,consumer377==3?buf:late373,R*96,hipMemcpyDeviceToDevice,nullptr));
 OK(hipMemcpyAsync(c373,thirdRoute,R*96,hipMemcpyDeviceToDevice,nullptr));


 if(consumer377==14&&split){
  if(pos366!=begins[0]||R!=6||loopback||!split)return 185;
  auto stamp=chrono::steady_clock::now();
  auto [bytes,packed,q,k]=fetch435.get();
  Packet327 rows435[3];rows435[0].resize(bytes.size());packet=rows435;
  if(!rank){memcpy(packet[0].cpu,bytes.data(),bytes.size());io(0,0,true);}
  if(rank==1){io(0,0,false);io(1,0,true);}
  if(rank==2)io(1,0,false);
  constexpr unsigned engRows1149=32;
  auto emb=alloc<float>(engRows1149*6144);auto kv435=alloc<float>(engRows1149*5*D);
  OK(hipMemset(emb+3*R*6144,0,(engRows1149-3*R)*6144*sizeof(float)));
  if(!seq){
   if(q.size()!=4*D||k.size()!=4*D||packed.empty())return 252;
   eq1149=gpu(q);ek1149=gpu(k);ew1149=gpu(packed);
   for(void* ptr:vector<void*>{eq1149,ek1149,ew1149})if(!retained1149.insert(ptr).second)return 253;
   fprintf(stderr,"ENG1149 packed %zu\n",packed.size()+8*D*sizeof(float));
  }else{
   if(!q.empty()||!k.empty()||!packed.empty()||!ew1149)return 254;
   fprintf(stderr,"ENG1149 reuse %u\n",seq);
  }
  auto qw=eq1149,kw=ek1149;auto wf=ew1149;
  Packet327 sums435[3];for(int j=0;j<3;j++)sums435[j].resize(3*R*4*(j==1?2:3)*3*4);
  OK(sync1149());
  auto start=chrono::steady_clock::now();
  enqueue_engram_rows_bf16(rows435[0].gpu,3*R*24,emb,nullptr);
  F16RowsView view{};view.weight_f8=wf;view.width=view.x_stride=6144;view.count=view.out_stride=5*D;
  view.x=emb;view.rows=engRows1149;view.out=kv435;
  enqueue_engram_group(view,nullptr);
  partial435<<<3*R,4*32*(D/640)>>>(st,st2,st3,kv435,qw,kw,(float*)sums435[rank].gpu,R,D);
  OK(sync1149());transfer(sums435);
  finish435<<<3*R,256>>>(st,st2,st3,kv435,(float*)sums435[0].gpu,(float*)sums435[1].gpu,(float*)sums435[2].gpu,R,D,strix::engram::inv_sqrt_hidden_of(H));
  OK(sync1149());packet=parts;
  auto end=chrono::steady_clock::now();
  fprintf(stderr,"EG435 %u %f %f\n",rank,chrono::duration<double,milli>(end-stamp).count(),chrono::duration<double,milli>(end-start).count());
  for(void* ptr:vector<void*>{emb,kv435}){
   if(retained1149.count(ptr)||!live1149.count(ptr))exit(249);
   recycle1149(ptr);++eng1360;
  }
 }
 if(consumer377==14&&!split){
  if(pos366!=begins[0]||R!=6||loopback)return 185;
  Packet327 p433[3];packet=p433;
  unsigned widths[]={1920,1280,1920},starts[]={0,1920,3200};
  if(split){
   for(int k=0;k<3;k++)p433[k].resize(size_t(8)*R*widths[k]*4);
   for(int j=0;j<3;j++)OK(hipMemcpy(p433[rank].cpu+j*R*D*16,j==2?st3:j?st2:st,R*D*16,hipMemcpyDeviceToHost));
   if(rank==2)io(1,2,true);
   if(rank==1){io(0,1,true);io(1,2,false);io(0,2,true);}
   if(rank==0){io(0,1,false);io(0,2,false);}
  }
  if(rank==0||rank==3){
   using namespace strix::deepseek41;
   const char* path="../target1214.partial";
   static const auto mdl=validate_target(strix::deepseek41::read_file(path));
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
    if(!(t%R)){hasher.reset();
     const unsigned span1149=mdl.engram.max_ngram_size;
     if(span1149<2)exit(186);
     unsigned end1149=begins[t/R];
     if(!seq&&!rank&&!t)fprintf(stderr,"HISTORY1149 %u %u\n",end1149,span1149-1);
     for(unsigned p=end1149>=span1149?end1149-(span1149-1):0;p<end1149;p++)hasher.push(history1149[t/R][p],indices);}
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
   }else for(int j=0;j<3;j++)cp373(whole+j*R*4*H,j==2?st3:j?st2:st,R*H*16);
   enqueue_engram_rows_bf16(rows,2*R*24,emb,nullptr);
   F16RowsView view{};view.weight_f8=wf;view.width=view.x_stride=6144;view.count=view.out_stride=25600;
   view.x=emb;view.rows=2*R;view.out=kv;
   enqueue_engram_group(view,nullptr);
   enqueue_engram_inject(whole,kv,qw,kw,2*R,H,1e-20F,nullptr);
   OK(sync1149());
   if(split){
    for(int a=0;a<3;a++)OK(hipMemcpy2D(p433[a].cpu,widths[a]*4,whole+starts[a],H*4,widths[a]*4,8*R,hipMemcpyDeviceToHost));
   }else for(int j=0;j<3;j++)cp373(j==2?st3:j?st2:st,whole+j*R*4*H,R*H*16);
   for(void* ptr:vector<void*>{rows,emb,kv,qw,kw,whole,wf})OK(hipFree(ptr));
  }
  if(split){
   if(rank==0){io(0,2,true);io(0,1,true);}
   if(rank==1){io(0,2,false);io(1,2,true);io(0,1,false);}
   if(rank==2)io(1,2,false);
   for(int j=0;j<3;j++)OK(hipMemcpy(j==2?st3:j?st2:st,p433[rank].cpu+j*R*D*16,R*D*16,hipMemcpyHostToDevice));
   packet=parts;
  }
 }
 if(consumer377==14){
  digest(st,4*R,D,S/640,D/640,"engA");digest(st2,4*R,D,S/640,D/640,"engB");
 }
 mix.stream=st;
 auto set373=[&](HcMixView& m){
  fn.clear();for(int k=0;k<96;k++)fn.insert(fn.end(),fns.begin()+k*H+S,fns.begin()+k*H+S+D);
  m.fn=gpu(fn);m.base=gpu(base);m.scale=gpu(scale);
 };

 struct Attention1149 {
  decltype(mix.fn) fn;
  decltype(mix.base) base;
  decltype(mix.scale) scale;
  decltype(nv.weight) norm;
  decltype(qnorm.weight) qw;
  decltype(kweight) kw;
  decltype(sinks) sinks_ptr;
 };
 static Attention1149 attention1149[40]{};
 auto& a1149=attention1149[consumer377];

 static void* fixed1149[40][14]{};
 auto frozen1149=[&](unsigned slot,const auto& source){
  auto& ptr=fixed1149[consumer377][slot];
  if(!seq){
   if(ptr)exit(241);
   ptr=(void*)gpu(source);
   if(!ptr||!retained1149.insert(ptr).second)exit(242);
  }
  if(!ptr)exit(243);
  return static_cast<decltype(gpu(source))>(ptr);
 };
 bool keep1149=consumer377!=8&&consumer377!=14&&consumer377!=20;
 if(seq&&keep1149){
  if(!a1149.fn)return 243;
  mix.fn=a1149.fn;mix.base=a1149.base;mix.scale=a1149.scale;
  nv.weight=a1149.norm;qnorm.weight=a1149.qw;kweight=a1149.kw;sinks=a1149.sinks_ptr;
 }else{
 if(!seq){
  file343=fopen((prefix377+"_343").c_str(),"rb");if(!file343)return 85;
  get343(fns);get343(base);get343(scale);get343(norm);get343(qn);get343(kn);fclose(file343);
 }
 if(keep1149){
  if(seq)exit(243);
  set373(mix);nv.weight=gpu(norm);
 }else{
  // Only immutable model constants are cached. Preserve rank-local slicing.
  if(!seq){
   fn.clear();for(int k=0;k<96;k++)fn.insert(fn.end(),fns.begin()+k*H+S,fns.begin()+k*H+S+D);
  }
  mix.fn=frozen1149(7,fn);mix.base=frozen1149(8,base);mix.scale=frozen1149(9,scale);
  nv.weight=frozen1149(10,norm)+S;
  if(seq==1)fprintf(stderr,"FIXED1149 %u %u\n",consumer377,rank);
 }
 if(consumer377==20){
  file343=fopen((prefix377+"_344").c_str(),"rb");if(!file343)return 121;
  get343(sink);get343(cn);get343(ik);get343(ikn);
  if(fgetc(file343)!=EOF)return 122;fclose(file343);
  if(!seq){
  file343=fopen("../expert335/site405_single","rb");if(!file343)return 123;
  get343(cw363);if(fgetc(file343)!=EOF)return 124;fclose(file343);
  }
  auto comp405=cv363;
  comp405.ratio=1;comp405.norm=frozen1149(0,cn);comp405.wk=frozen1149(1,ik);comp405.knorm=frozen1149(2,ikn);
  auto proj405=cu363;proj405.weight=frozen1149(3,cw363);
  auto cache405=kv1149(3),ix405=ix1149(3);
  for(unsigned j=0;j<3;j++){
   unsigned gap=id1149[j]*fullOffset464+begins[j]+R;
   OK(hipMemset(cache405+gap*288,0,128*288));
   OK(hipMemset(ix405+gap*68,0,128*68));
  }
  lane457=fullOffset464;window413();history413(cache405,ix405,1);
  comp405.kv_cache=cache405;comp405.idx_cache=ix405;
  auto spans405=warm_tp3::plan(pos366,R,1);
  Packet327 rows405[3];

  for(int pass=0;pass<1;pass++){
   selective405=false;
   unsigned lo=selective405?spans405[rank].compress_first:0;
   unsigned n=selective405?spans405[rank].compress_rows:R;
   auto prep405=[&](int j){
    nv.mixes=j==2?c373:j?b373:a373;nv.hc_stream=j==2?st3:j?st2:st;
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
     prep405(j);mix.stream=nv.hc_stream;mix.out=j==2?mixThird:j?mixLast:mixFirst;
     nv.out=sub;nv.codes=nullptr;nv.deltas=nullptr;
     direct419(mix);enqueue_norm(nv,nullptr);
    }
    proj405.x=sub;proj405.rows=n;
    enqueue_f16_rows(proj405,nullptr);
    unsigned base=j*R;
    comp405.kv_cache=cache405+id1149[j]*fullOffset464*288;comp405.idx_cache=ix405+id1149[j]*fullOffset464*68;comp405.rows=n;comp405.rope=rp+base+lo;comp405.pos=pos+base+lo;
    attn::hip::enqueue_compress(comp405,nullptr);
    if(selective405){
     unsigned slot=begins[j]+id1149[j]*fullOffset464+lo;
     auto dst=rows405[rank].gpu;
     OK(hipMemcpyAsync(dst,cache405+slot*288,n*288,hipMemcpyDeviceToDevice,nullptr));
     OK(hipMemcpyAsync(dst+n*288,ix405+slot*68,n*68,hipMemcpyDeviceToDevice,nullptr));
     OK(sync1149());
     exchange(rows405);
     for(unsigned k=0;k<3;k++)if(k!=rank){
      unsigned t=begins[j]+id1149[j]*fullOffset464+spans405[k].compress_first,c=spans405[k].compress_rows;
      auto src=rows405[k].gpu;
      OK(hipMemcpyAsync(cache405+t*288,src,c*288,hipMemcpyDeviceToDevice,nullptr));
      OK(hipMemcpyAsync(ix405+t*68,src+c*288,c*68,hipMemcpyDeviceToDevice,nullptr));
     }
    }
   };
   for(int i=0;i<1;i++){
    idx=0;
    for(unsigned j=0;j<3;j++)OK(hipMemset(cache405+(begins[j]+id1149[j]*fullOffset464)*288,0x31+pass,(R+1)*288));
    for(unsigned j=0;j<3;j++)OK(hipMemset(ix405+(begins[j]+id1149[j]*fullOffset464)*68,0x51+pass,(R+1)*68));
    OK(sync1149());
    auto start405=chrono::steady_clock::now();
    if(split){
     prep405(0);OK(sync1149());
     if(active1149>1)prep405(1);
     transfer(mp[0]);nv.mixes=a373;emit(0);
     if(active1149>1){transfer(mp[1]);nv.mixes=b373;emit(1);}
     else OK(sync1149());
     transfer(ap[0]);
    }
    finish405(0);
    if(active1149>1){
     if(split)transfer(ap[1]);
     finish405(1);
    }
    OK(sync1149());
    if(active1149==3){
     prep405(2);OK(sync1149());transfer(mp[2]);nv.mixes=c373;emit(2);OK(sync1149());transfer(ap[2],false);finish405(2);OK(sync1149());
    }
    if(i>=2)fprintf(stderr,"CACHE1149 %u %u %u %u %u %d %.6f\n",unsigned(selective405),rank,R,seed,odd366,i,chrono::duration<double,milli>(chrono::steady_clock::now()-start405).count()/2);
   }
   for(unsigned j=0;j<3;j++){
    unsigned t=begins[j]+id1149[j]*fullOffset464+R;
    unsigned char tmp[288];
    OK(hipMemcpy(tmp,cache405+t*288,288,hipMemcpyDeviceToHost));
    for(auto x:tmp)if(x!=0x31+pass)return 125;
    OK(hipMemcpy(tmp,ix405+t*68,68,hipMemcpyDeviceToHost));
    for(unsigned k=0;k<68;k++)if(tmp[k]!=0x51+pass)return 126;
   }
   digest(cache405+(id1149[0]*fullOffset464+pos366)*288,R,288,0,1,"firstKV");
   digest(cache405+(begins[1]+id1149[1]*fullOffset464)*288,R,288,0,1,"lastKV");
   digest(ix405+(id1149[0]*fullOffset464+pos366)*68,R,68,0,1,"firstIX");
   digest(ix405+(begins[1]+id1149[1]*fullOffset464)*68,R,68,0,1,"lastIX");
   digest(ck,halfRows464,288,0,1,"retainedKV");
   digest(ic359,halfRows464,68,0,1,"retainedIX");
  }
  if(!seq){
  file343=fopen("../expert335/index427","rb");if(!file343)return 175;
  get343(n361);get343(nq361);get343(qw361);get343(ww361);
  if(fgetc(file343)!=EOF||n361!=norm||nq361!=qn)return 176;
  fclose(file343);
  }
  qv361.weight=frozen1149(5,qw361);wv361.weight=frozen1149(6,ww361);
  qnorm.weight=frozen1149(11,qn);kweight=frozen1149(12,kn);sinks=frozen1149(13,sink);
   auto replace373=[&](Q8A8View& dst,string name,unsigned h,unsigned width,unsigned start,unsigned count){

  auto nw=proj(name,h,width,start,count);
  dst.weight=nw.weight;dst.scales=nw.scales;if(nw.out)OK(hipFree((void*)nw.out));
 };
 replace373(qa,"wq_a",1280,H,0,1280);replace373(kv,"wkv",512,H,0,512);
 replace373(qb,"wq_b",32768,1280,fg*4096,ng*4096);
 replace373(oa,"wo_a",8192,4096,fg*1024,ng*1024);
 replace373(z,"wo_b",5120,8192,offsetB,wo);

  for(unsigned j=0;j<3;j++)OK(hipMemset(cache405+(begins[j]+id1149[j]*fullOffset464+R)*288,0,288));
  for(unsigned j=0;j<3;j++)OK(hipMemset(ix405+(begins[j]+id1149[j]*fullOffset464+R)*68,0,68));
  ck=cache405;ic359=ix405;
  ir=alloc<unsigned>(T*512);count=alloc<unsigned>(T);
  OK(hipMemset(ir,255,T*512*4));

  selective405=false;overlap377=false;idx=0;
  for(unsigned j=0;j<active1149;j++){
   nv.mixes=j==2?c373:j?b373:a373;nv.hc_stream=j==2?st3:j?st2:st;
   mix.stream=nv.hc_stream;mix.out=j==2?mixThird:j?mixLast:mixFirst;
   if(split){
    // Both complete normalized activation shards remain in ap from KV preparation.
    cat340<<<R,256>>>((float*)ap[j][0].gpu,(float*)ap[j][1].gpu,(float*)ap[j][2].gpu,sub,640);
   }else{
    nv.out=sub;nv.codes=nullptr;nv.deltas=nullptr;direct419(mix);enqueue_norm(nv,nullptr);
   }
   enqueue_quantize_a8(sub,H,R,codes,deltas,totalSums,nullptr);
   qa.codes=kv.codes=codes;qa.deltas=kv.deltas=deltas;
   run352(qa,nullptr);run352(kv,nullptr);enqueue_norm(qnorm,nullptr);
   unsigned base=j*R;
   {
    qv361.x=qa.out;wv361.x=sub;qv361.rows=wv361.rows=R;
    qv361.out=iq359+base*4096;wv361.out=iw359+base*32;
    enqueue_f16_rows_pair(qv361,wv361,nullptr);
   }
   for(unsigned off=0;off<R;off+=R){
    unsigned t=base+off;
    attn::hip::SelectView sel{};sel.rows=R;sel.ratio=1;sel.max_count=begins[j]+R;sel.topk=512;
    sel.block_size=8;sel.cand_blocks=2048;sel.pool=attn::Pool::candidate_source;
    sel.pos=pos+t;sel.scores=scores427;sel.keys=keys427;sel.idx=ir+t*512;sel.idx_count=count+t;
    sel.candidates=cand427+base*(max457/8)+off*((begins[j]+R+7)/8);
    {
     attn::hip::IndexView v{};v.rows=R;v.ratio=1;v.max_count=begins[j]+R;
     v.q=iq359+t*4096;v.w=iw359+t*32;v.rope=rp+t;v.pos=pos+t;v.idx_cache=ic359+id1149[j]*lane457*68;
     v.scores=scores427;v.qprep=prep359;
     attn::hip::enqueue_index_scores(v,nullptr);attn::hip::enqueue_select(sel,nullptr);
    }
   }
   run352(qb,nullptr);setbuf(j);attend(j);OK(sync1149());
   projectOut(j);OK(sync1149());
   digest(att,R,hw,fg,ng,j?"lateAttention":"earlyAttention");
   digest(z.out,R,wo,offsetB/640,wo/640,j?"lateProjection":"earlyProjection");
  }
  OK(hipMemcpy(indices.data(),ir,T*512*4,hipMemcpyDeviceToHost));
  OK(hipMemcpy(counts.data(),count,T*4,hipMemcpyDeviceToHost));
  for(unsigned t=0;t<active1149*R;t++){
   if(counts[t]!=512)return 177;
   for(unsigned k=0;k<counts[t];k++){
    auto id=indices[t*512+k];
    if(id>begins[t/R]+t%R||(k&&id<=indices[t*512+k-1]))return 178;
   }
  }
  digest(cand427,T,max457/8,0,1,"candidateBlocks");
  digest(ir,T,512,0,1,"selected");digest(count,T,1,0,1,"visible");
  digest(ring,cap,528,0,1,"localWindow");
 }else{
 qnorm.weight=keep1149?gpu(qn):frozen1149(11,qn);kweight=keep1149?gpu(kn):frozen1149(12,kn);
 file343=fopen((prefix377+"_344").c_str(),"rb");if(!file343)return 86;
 get343(sink);
 if((consumer377==8||consumer377==14)){
  if(consumer377==14){

   ck2_392=ck;ids2_392=ir;counts2_392=count;ixPrev403=ic359;
  }
  for(const void* ptr:vector<const void*>{cv363.norm,cv363.wk,cv363.knorm,cu363.weight,cg363.weight,qv361.weight,wv361.weight,prev365})if(!retained1149.count((void*)ptr))OK(hipFree((void*)ptr));
  get343(cn);get343(ik);get343(ikn);
  if(fgetc(file343)!=EOF)return 103;
  cv363.norm=frozen1149(0,cn);cv363.wk=frozen1149(1,ik);cv363.knorm=frozen1149(2,ikn);
  ck=kv1149(group1149);ic359=ix1149(group1149);history413(ck,ic359,2);
  ir=alloc<unsigned>(T*512);count=alloc<unsigned>(T);
  OK(hipMemset(ir,255,T*512*4));OK(hipMemcpy(count,counts.data(),T*4,hipMemcpyHostToDevice));
  prev365=gpu(prior365);

  digest(ck,halfRows464,288,0,1,"seedKV");
 }
 fclose(file343);sinks=keep1149?gpu(sink):frozen1149(13,sink);
 if((consumer377==8||consumer377==14)){
  if(!seq){
  file343=fopen(consumer377==14?"../expert335/site403_comp363":"../expert335/site392_comp363","rb");if(!file343)return 104;
  get343(cw363);get343(gw363);if(fgetc(file343)!=EOF)return 105;fclose(file343);
  }
  cu363.weight=frozen1149(3,cw363);cg363.weight=frozen1149(4,gw363);
  if(!seq){
  file343=fopen(consumer377==14?"../expert335/site403_site361":"../expert335/site392_site361","rb");if(!file343)return 106;
  get343(n361);get343(nq361);get343(qw361);get343(ww361);
  if(fgetc(file343)!=EOF||n361!=norm||nq361!=qn)return 107;fclose(file343);
  }
  qv361.weight=frozen1149(5,qw361);wv361.weight=frozen1149(6,ww361);
 }
 }

 if(keep1149){
  a1149={mix.fn,mix.base,mix.scale,nv.weight,qnorm.weight,kweight,sinks};
  for(const void* ptr:vector<const void*>{mix.fn,mix.base,mix.scale,nv.weight,qnorm.weight,kweight,sinks})
   if(!ptr||!retained1149.insert((void*)ptr).second)return 244;
 }
 }
 if(consumer377>=24&&consumer377%4==0){

  static decltype(qv361.weight) q1149[40]{};
  static decltype(wv361.weight) w1149[40]{};

  if(!seq){
  file343=fopen(("../expert335/index432_"+to_string(consumer377)).c_str(),"rb");if(!file343)return 181;
  get343(n361);get343(nq361);get343(qw361);get343(ww361);
  if(fgetc(file343)!=EOF||n361!=norm||nq361!=qn)return 182;
  fclose(file343);

   q1149[consumer377]=gpu(qw361);w1149[consumer377]=gpu(ww361);
   for(const void* p:vector<const void*>{q1149[consumer377],w1149[consumer377]})
    if(!p||!retained1149.insert((void*)p).second)return 243;
  }
  qv361.weight=q1149[consumer377];wv361.weight=w1149[consumer377];
  if(!qv361.weight||!wv361.weight)return 244;
  OK(hipMemset(ir,255,T*512*4));OK(hipMemset(count,0,T*4));
 }
 struct Route1149 {
  decltype(fm.fn) fn;
  decltype(fm.base) base;
  decltype(fm.scale) scale;
  decltype(nn.weight) norm;
  decltype(router.weight) gate;
  decltype(router.bias) bias;
  decltype(router.bias_image) image;
 };
 static Route1149 routes1149[40]{};
 auto& rr1149=routes1149[consumer377];
 if(!seq){
 file343=fopen((prefix377+"_350").c_str(),"rb");if(!file343)return 87;
 get343(fns);get343(base);get343(scale);get343(norm);get343(gateweight);get343(bias);get343(img);fclose(file343);
 set373(fm);nn.weight=gpu(norm);router.weight=gpu(gateweight);router.bias=gpu(bias);router.bias_image=gpu(img);
  rr1149={fm.fn,fm.base,fm.scale,nn.weight,router.weight,router.bias,router.bias_image};
  for(const void* ptr:vector<const void*>{fm.fn,fm.base,fm.scale,nn.weight,router.weight,router.bias,router.bias_image})
   if(!ptr||!retained1149.insert((void*)ptr).second)return 246;
 }else{
  if(!rr1149.gate)return 247;
  fm.fn=rr1149.fn;fm.base=rr1149.base;fm.scale=rr1149.scale;nn.weight=rr1149.norm;
  router.weight=rr1149.gate;router.bias=rr1149.bias;router.bias_image=rr1149.image;
 }
 auto replace373=[&](Q8A8View& dst,string name,unsigned h,unsigned width,unsigned start,unsigned count){

  auto nw=proj(name,h,width,start,count);
  dst.weight=nw.weight;dst.scales=nw.scales;if(nw.out)OK(hipFree((void*)nw.out));
 };
 if(consumer377!=20){
 replace373(qa,"wq_a",1280,H,0,1280);replace373(kv,"wkv",512,H,0,512);
 replace373(qb,"wq_b",32768,1280,fg*4096,ng*4096);
 replace373(oa,"wo_a",8192,4096,fg*1024,ng*1024);
 replace373(z,"wo_b",5120,8192,offsetB,wo);
 }
 replace373(sg,"w1",I,H,istart,locI);replace373(su,"w3",I,H,istart,locI);replace373(sd,"w2",H,I,off,O);
 if(keep1149)nv.weight+=S;
 wide1149=consumer377==8||consumer377==14||(consumer377>=24&&consumer377%4==0);
 fused1149=active1149!=2&&keep1149&&!(consumer377>=24&&consumer377%4==0);
 if(consumer377!=20&&consumer377!=8&&consumer377!=14)window413();
 input369[1]=late373;
 auto prevMix=[&](int j){return j==2?c373:j?b373:a373;};
 auto prep373=[&](int j){mark(1);
  nv.mixes=prevMix(j);auto stream=j==2?st3:j?st2:st;

  nv.hc_stream=stream;
  if(split){
   hipLaunchKernelGGL((hcc::mix_partial_kernel<hc_spec>),dim3(4*D/640,(R+hcc::mix_tile-1)/hcc::mix_tile),dim3(800),0,0,stream,mix.fn,D,R,4*D/640,(float*)mp[j][rank].gpu);
   if(fused1149||wide1149)partial1149<<<R,D/20>>>(nv,(float*)mp[j][rank].gpu+R*(D/640)*100);
   else    partial340<<<R,D/20>>>(nv,(float*)mp[j][rank].gpu+R*(D/640)*100);
  }
 mark(1);};
 auto emit373=[&](int j){nv.mixes=prevMix(j);emit(j);};
 double stamp375[12];int step375;auto tick375=[&](){stamp375[step375++]=chrono::duration<double,milli>(chrono::steady_clock::now().time_since_epoch()).count();};
 const unsigned mode1149=2;
 auto att373=[&](){
  if(consumer377!=20){
  if(!split)return;
  if((fused1149||wide1149)&&active1149==3){
   for(int j=0;j<3;j++){
    for(int k=0;k<3;k++)mp[j][k].n=R*(k==1?2:3)*741*4;
    prep373(j);
   }
   OK(sync1149());
   for(int j=0;j<3;j++)joined1149[j]=mp[j];
   transfer(mp[0],false);
   for(auto& p:joined1149)p=nullptr;
   for(int j=0;j<3;j++)for(int k=0;k<3;k++)mp[j][k].n=R*(k==1?2:3)*101*4;
   if(R!=6||(!keep1149&&!wide1149)||qa.count!=1280||kv.count!=512||qb.count!=ng*4096||
      qa.a8_codes||kv.a8_codes||qb.a8_codes||qa.x_stride!=H||kv.x_stride!=H||qb.x_stride!=1280)exit(246);
   batch1149=true;
   for(int j=0;j<3;j++)emit373(j);
   batch1149=false;
   if(wide1149){
    if(share359||csplit||selective||fused1149||!split||H!=5120)exit(246);
    // Preserve the unquantized input for the request-specific index and compression kernels.
    for(unsigned j=0;j<3;j++){
     cat340<<<R,256>>>((float*)ap[j][0].gpu,(float*)ap[j][1].gpu,(float*)ap[j][2].gpu,wideInput1362+j*R*H,640);
    }
    enqueue_quantize_a8(wideInput1362,H,3*R,input1149,batchDelta1149,sum1149,nullptr);
   }
   // All emit kernels and the following projections share the default stream.
   tick375();
   auto a1149=qa,k1149=kv,b1149=qb;
   a1149.rows=k1149.rows=b1149.rows=3*R;
   a1149.codes=k1149.codes=input1149;a1149.deltas=k1149.deltas=batchDelta1149;
   a1149.out=qa1149;k1149.out=batchedKV1149;b1149.out=qb1149;
   run352(a1149,nullptr);run352(k1149,nullptr);
   auto norm1149=qnorm;
   norm1149.rows=3*R;norm1149.x=norm1149.out=qa1149;
   norm1149.codes=normCode1149;norm1149.deltas=normDelta1149;norm1149.sums=normSum1149;
   enqueue_norm(norm1149,nullptr);
   b1149.codes=normCode1149;b1149.deltas=normDelta1149;
   run352(b1149,nullptr);
   // Keep the original cache insertion, attention and output order.
   auto saveQ1149=qa.out,saveK1149=kv.out,saveB1149=qb.out;
   auto savedSub1362=sub;
   for(int j=0;j<3;j++){
    qa.out=qa1149+j*R*1280;kv.out=batchedKV1149+j*R*512;qb.out=qb1149+j*R*ng*4096;
    if(wide1149)sub=wideInput1362+j*R*H;
    nv.mixes=prevMix(j);setbuf(j);attend(j);
    // projectOut(0) reads mapped output on the CPU without another barrier.
    OK(hipEventRecord(ready388[j],nullptr));
   }
   // Reuse the event only after the earlier expert exchange has finished.
   OK(event1149(ready388[0]));
   qa.out=saveQ1149;kv.out=saveK1149;qb.out=saveB1149;
   sub=savedSub1362;
   if(wide1149)fprintf(stderr,"BATCH1362 %u %u %u\n",seq,consumer377,3*R);
   else fprintf(stderr,"TRIPLE1149 %u %u\n",seq,consumer377);
  }else  if(wide1149){
   for(int j=0;j<3;j++)for(int k=0;k<3;k++)mp[j][k].n=R*(k==1?2:3)*741*4;
   for(unsigned j=0;j<active1149;j++)prep373(j);
   OK(sync1149());
   if(active1149==3){
    for(int j=0;j<3;j++)joined1149[j]=mp[j];
    transfer(mp[0],false);
    for(auto& p:joined1149)p=nullptr;
   }else for(unsigned j=0;j<active1149;j++)transfer(mp[j],false);
   for(unsigned j=0;j<active1149;j++)emit373(j);
   for(int j=0;j<3;j++)for(int k=0;k<3;k++)mp[j][k].n=R*(k==1?2:3)*101*4;
   tick375();
   for(unsigned j=0;j<active1149;j++){
    // Wide attention reuses scratch on the default stream. No host exchange
    // inside finish is allowed while the three projections are pending.
    if(active1149==3&&(share359||csplit))exit(250);
    if(!j||active1149!=3){OK(sync1149());}
    nv.mixes=prevMix(j);finish(j);
    if(active1149==3){OK(hipEventRecord(ready388[j],nullptr));}
   }
   if(active1149==3){
    OK(event1149(ready388[0]));
   }
   fprintf(stderr,"WIDE1149 %u %u\n",seq,consumer377);
  }else if(active1149<3){
   prep373(0);OK(sync1149());
   if(active1149==2)prep373(1);
   if(fused1149)for(int k=0;k<3;k++)mp[0][k].n=R*(k==1?2:3)*741*4;
   transfer(mp[0]);emit373(0);
   if(fused1149){
    for(int k=0;k<3;k++)mp[0][k].n=R*(k==1?2:3)*101*4;
    fprintf(stderr,"FUSED1149 %u %u\n",seq,consumer377);
   }
   if(active1149==2){transfer(mp[1]);emit373(1);}else OK(sync1149());
   if(!fused1149)transfer(ap[0]);tick375();nv.mixes=a373;finish(0);
   if(active1149==2){transfer(ap[1]);nv.mixes=b373;finish(1);}
  }else{
  // Send the three independent partials in lane order over each socket.
  prep373(0);prep373(1);prep373(2);OK(sync1149());
  for(int j=0;j<3;j++)joined1149[j]=mp[j];
  transfer(mp[0],false);
  for(auto& p:joined1149)p=nullptr;
  emit373(0);emit373(1);emit373(2);OK(sync1149());
  transfer(ap[0]);tick375();nv.mixes=a373;finish(0);
  // Overlap both remaining activation transfers with lane zero attention.
  const bool paired1149=consumer377!=8&&consumer377!=14&&consumer377!=20&&!(consumer377>=24&&consumer377%4==0);
  if(paired1149){joined1149[0]=ap[1];joined1149[1]=ap[2];}
  transfer(ap[1]);
  if(paired1149){joined1149[0]=nullptr;joined1149[1]=nullptr;}
  nv.mixes=b373;finish(1);
  if(paired1149){OK(sync1149());}else transfer(ap[2]);
  nv.mixes=c373;finish(2);
  }
  }
  if(split){
  if(active1149==1){
   tick375();if(consumer377!=20){OK(sync1149());projectOut(0);}
   prepRoute(0,bundle);OK(sync1149());
   tick375();sendRoute(bundle);selectRoute(bundle);OK(sync1149());tick375();
   if(rank==1)snapshot368();
   replyRoute(0);
   return;
  }
tick375();
   const bool pipeline1149=(fused1149||wide1149)&&active1149==3&&consumer377!=20&&overlap377;
   routeReady1149=pipeline1149?ready388+3:nullptr;
   if(consumer377!=20)projectOut(0);prepRoute(0,bundle);
   // Each leaf sends the next attention result as soon as it is ready.
   // Its following route packet has a separate GPU completion fence.
   if(pipeline1149){
    if(rank!=1)OK(hipEventRecord(routeReady1149[0],nullptr));
    OK(event1149(ready388[1]));
   }else{OK(sync1149());}
tick375();   if(consumer377!=20)projectOut(1);prepRoute(1,extra);if(!overlap377)sendRoute(bundle);
tick375();   selectRoute(bundle);
   if(pipeline1149&&rank==1)OK(hipEventRecord(ready388[5],nullptr));
   if(pipeline1149){
    if(rank!=1)OK(hipEventRecord(routeReady1149[1],nullptr));
    OK(event1149(ready388[2]));
   }else{OK(sync1149());}
   // The route event or previous sync covers lane 1. Send that with lane 2
   // projection traffic. Layer 20 has its projections already computed.
   if(active1149==3&&overlap377){projectOut(2);prepRoute(2,thirdBundle);
    if(pipeline1149){
     if(rank!=1)OK(hipEventRecord(ready388[5],nullptr));
     else OK(event1149(ready388[5]));
     if(consumer377==3)fprintf(stderr,"OVER1149 %u %u\n",seq,rank);
    }else OK(sync1149());}
   routeReady1149=nullptr;
   Task1149 forward([&]{
    if(pipeline1149&&rank!=1&&event1149(ready388[5])!=hipSuccess)exit(249);
    sendRoute(active1149==3&&overlap377?thirdBundle:extra);});
   if(early381&&rank==1){
    snapshot368();
    if(!pair385)gate(u,b,comb,0);
   }
   // extra arrived with projection 2. Only thirdBundle is still in flight.
   // Preserve buf before overwriting it. Each compact reply owns its wire buffer.
   const bool ahead=rank==1&&active1149==3&&overlap377;
   if(ahead){
    if(!capture368||!early381||!pair385||!compact379)exit(248);
    selectRoute(extra);ahead1149++;
   }
   replyRoute(0);
   if(compact379&&rank!=1&&!pair385)gate(u,b,comb,0);
   forward.join();
   if(!ahead)selectRoute(extra);
   if(!compact379||rank==1)OK(sync1149());
  }else{
   if(consumer377!=20){projectOut(0);projectOut(1);}route(0);route(1);OK(sync1149());
  }
 };
 const bool staged468=rank==2&&!seq;
 auto middle1149=chrono::steady_clock::now();
 for(int pass377=0;pass377<1;pass377++){
 overlap377=split&&consumer377!=20;compact379=split;early381=split;alt383=split;bool alt390=split&&((pass377+seed+consumer377)%2);pair385=split;overlap398=false;
 // Preserve sorted slot order. A solo window sends 24 routed entries
 // during remaining gate work, then 12 routed and 6 shared entries.
 if(active1149<1||active1149>3||K!=6||R2!=6*active1149||N2!=K*R2)return 201;
 groups390=active1149==2?1:2;
 cut1149=active1149==1?24:72;
 if(!cut1149||cut1149%K||cut1149>N2||(groups390==2)==(cut1149==N2))return 201;
 rows388=R2;slots388=N2;
 if(!rows388||slots388!=N2||N!=36)return 101;
 for(unsigned j=0;j<groups390;j++)for(auto& p:packets388[j])p.n=(groups390==1?N2+R2:!j?cut1149:N2-cut1149+R2)*864;
 for(int i=0;i<(false?8:1);i++){
  idx=0;
  auto begin=chrono::steady_clock::now();
  loopback=false;step375=0;tick375();att373();
tick375();
  if(pair385){
   if(active1149>=2){
   if(rank!=1)replyRoute(1);
   if(rank==1)async385(late373,buf,R*(96+5760+48));
   if(rank==1){
    // Slot 1 was copied above and the final gather has joined.
    if(active1149==3&&overlap377){selectRoute(thirdBundle);ahead1149++;}
    replyRoute(1);
   }
   if(!(mode1149&2))OK(sync1149());
   }
   if(active1149==3){
   if(!overlap377){prepRoute(2,thirdBundle);OK(sync1149());sendRoute(thirdBundle);}
   if(rank!=1||!overlap377)selectRoute(thirdBundle);
   // Only rank 1 publishes GPU-produced wire data here. Leaf slot 2 owns a distinct input.
   if(rank==1)OK(sync1149());
   if(rank==1)async385(thirdRoute,buf,R*5904);
   replyRoute(2);
   }
   gate385();
   // Dense resident banks use the original router IDs directly.
   u.gate=v.gate=load369(0,u.expert_stride_bytes);
   u.up=v.up=load369(1,u.expert_stride_bytes);
   if(!staged468)d.weights=load369(2,d.expert_stride_bytes);
   for(unsigned j=0;j<groups390;j++){
    gate386(j);
    if(!early1149||j)OK(hipEventRecord(ready388[j],nullptr));
   }
   if(staged468){
    OK(sync1149());

    d.weights=load369(2,d.expert_stride_bytes);
   }
   tick375();
   const bool leaf1149=(active1149==1||active1149==3)&&(rank==0||rank==2);
   Task1149 sender1149;
   for(unsigned j=0;j<groups390;j++){
    OK(event1149(ready388[j]));
    if(leaf1149){
     Span1149 span1149(4);
     if(!j){
      if(groups390!=2||packets388[0][rank].size()!=20736*active1149||packets388[1][rank].size()!=15552*active1149)exit(248);
      // One writer per leaf socket. No use of the mutable exchange packet pointer.
      // Each source has its own mapped allocation and both events are recorded.
      sender1149=Task1149([&]{
       move353(packets388[0],rank/2,rank,true);
       if(event1149(ready388[1])!=hipSuccess)exit(249);
       move353(packets388[1],rank/2,rank,true);
      });
     }
     move353(packets388[j],rank/2,1,false);
     move353(packets388[j],rank/2,2-rank,false);
     if(j){
      sender1149.join();
      if(consumer377==39)fprintf(stderr,"SENDER1149 %u %u %zu %zu\n",seq,active1149,size_t(packets388[0][rank].size()),size_t(packets388[1][rank].size()));
     }
    }else{
     kind1149=4;exchange(packets388[j],true);kind1149=2;
    }
    down386(j);
    if(consumer377==39)fprintf(stderr,"GROUP1149 %u %u\n",seq,j);
    if(j==0||j==groups390/2)tick375();
   }
   enqueue_hc_expand(out385,residual368,(HcMix*)early368,R,D,first373,nullptr);
   if(active1149>=2)enqueue_hc_expand(out385+R*D,state,(HcMix*)late373,R,D,last373,nullptr);
   else {async385(last373,first373,R*D*16);async385(late373,early368,R*5904);}
   if(active1149==3)enqueue_hc_expand(out385+2*R*D,state3,(HcMix*)thirdRoute,R,D,post3,nullptr);
   else {async385(post3,first373,R*D*16);async385(thirdRoute,early368,R*5904);}
   mark(8);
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
   OK(sync1149());
   tick375();gate(v,b2,co,1);
  }
  if(split)transfer(parts);
  else{
   OK(sync1149());

   d.weights=load369(2,d.expert_stride_bytes);
  }
tick375();  mark(8);down(u,parts,comb);
  enqueue_hc_expand(result,residual368,(HcMix*)early368,R,D,first373,nullptr);mark(8);
  if(split)transfer(other);
tick375();  mark(8);down(v,other,co);
  enqueue_hc_expand(second,state,(HcMix*)late373,R,D,last373,nullptr);mark(8);
  }
  if(seq&&checkpointsOnly1149&&pair385&&ordinary1409(consumer377)&&ordinary1409(consumer377+1)){
   ++deferred1409;
  }else OK(sync1149());
  tick375();
  if(split){
   string record="PHASE1149 "+to_string(consumer377)+" "+to_string(alt390)+" "+to_string(rank)+" "+to_string(R)+" "+to_string(seed)+" "+to_string(i);
   for(int j=1;j<step375;j++)record+=" "+to_string(stamp375[j]-stamp375[j-1]);
   fprintf(stderr,"%s\n",record.c_str());
  }
  log395:
  if(i>=2&&i<7)fprintf(stderr,"LAYER1149 %u %u %u %u %u %u %d %.6f\n",consumer377,unsigned(alt390),rank,R,seed,odd366,i,chrono::duration<double,milli>(chrono::steady_clock::now()-begin).count()/2);

  loopback=false;
 }
 if((consumer377==8||consumer377==14)){
  unsigned valid=0;OK(hipMemcpy(&valid,cv363.state_valid_out,4,hipMemcpyDeviceToHost));
  if(valid!=(begins[active1149-1]+R)%2)return 108;
  if(valid)digest(cv363.state_out,1,1024,0,1,"pending");
  digest(ck2_392,halfRows464,288,0,1,"sourceKV");
  digest(ids2_392,T,512,0,1,"sourceIDs");digest(counts2_392,T,1,0,1,"sourceCounts");
  digest(ic359,halfRows464,68,0,1,"newIndexCache");
  OK(hipMemcpy(indices.data(),ir,T*512*4,hipMemcpyDeviceToHost));
  OK(hipMemcpy(counts.data(),count,T*4,hipMemcpyDeviceToHost));
  for(unsigned t=0;t<active1149*R;t++){
   if(counts[t]!=512)return 109;
   for(unsigned k=0;k<counts[t];k++){
    unsigned x=indices[t*512+k];
    if(x>=(begins[t/R]+t%R+1)/2||(k&&x<=indices[t*512+k-1]))return 110;
   }
  }
 }
 if(consumer377>=24&&consumer377%4==0){
  OK(hipMemcpy(indices.data(),ir,T*512*4,hipMemcpyDeviceToHost));
  OK(hipMemcpy(counts.data(),count,T*4,hipMemcpyDeviceToHost));
  for(unsigned t=0;t<active1149*R;t++){
   if(counts[t]!=512)return 183;
   for(unsigned k=0;k<counts[t];k++){
    auto id=indices[t*512+k];
    if(id>begins[t/R]+t%R||(k&&id<=indices[t*512+k-1]))return 184;
   }
  }
  digest(cand427,T,max457/8,0,1,"retainedCandidates");
 }
 if(consumer377==14)digest(ixPrev403,halfRows464,68,0,1,"sourceIndex");
 if(consumer377>=9&&consumer377!=14)digest(ic359,consumer377>=20?fullRows464:halfRows464,68,0,1,"retainedIndex");
 digest(ck,consumer377>=20?fullRows464:halfRows464,288,0,1,"afterCache373");
 digest(ir,T,512,0,1,"afterIndex373");digest(count,T,1,0,1,"afterCount373");
 digest(first373,4*R,D,S/640,D/640,"earlyPost373");digest(last373,4*R,D,S/640,D/640,"latePost373");
 digest(early368,R,96+5760+48,0,1,"earlyRouter373");digest(late373,R,96+5760+48,0,1,"lateRouter373");
 digest(obFirst,R,wo,offsetB/640,wo/640,"earlyOut373");digest(z.out,R,wo,offsetB/640,wo/640,"lateOut373");
 digest(qb.out,R,ng*4096,fg,ng,"qb373");digest(att,R,hw,fg,ng,"att373");

 digest(ring,cap,528,0,1,"window373");
 digest(out385,R,D,S/640,D/640,"earlyExpert373");if(active1149>=2)digest(out385+R*D,R,D,S/640,D/640,"lateExpert373");

 // Deferred expansions are ordered before the next prep on the default stream.
 } // schedule
 // All attention model constants now belong to the retained set.

 std::swap(first373,st);std::swap(last373,st2);
 std::swap(post3,st3);
 auto end1149=chrono::steady_clock::now();
 fprintf(stderr,"TIME1149 %u %u %.4f %.4f\n",seq,consumer377,chrono::duration<double,milli>(middle1149-begin1149).count(),chrono::duration<double,milli>(end1149-middle1149).count());
 }

 {
  fprintf(stderr,"DEFER1409 %u %u %u\n",seq,active1149,deferred1409);
  fprintf(stderr,"COMPACT1149 %u %u %u\n",seq,active1149,compactCount1149);
  fprintf(stderr,"MERGE1149 %u %u %u %u\n",seq,active1149,rows388,slots388);
  fprintf(stderr,"AHEAD1149 %u %u %u\n",seq,active1149,ahead1149);
  consumer377=40;
  constexpr unsigned V=129280,B=18;
  for(unsigned j=0;j<3;j++){
   if(resume1149[j])continue;
   if(!delta1149[j]||cursor1149[j]!=cache1149(j).bytes.size())return 201;
   fprintf(stderr,"BANK1149 %u %u %u %u %d\n",seq,j,id1149[j],pick1149[j],resident1149[id1149[j]]);
   resident1149[id1149[j]]=int(pick1149[j]);
   fprintf(stderr,"RESIDENT1149 %u %u %zu\n",seq,j,size_t(0));
  }
  const unsigned widths[3]={1920,1280,1920},offsets[3]={0,1920,3200};
  const unsigned vocab[3]={16384,60928,51968},start[3]={0,16384,77312};
  unsigned words=split?vocab[rank]:V,base438=split?start[rank]:0;
  if(!split||B!=3*R||D!=widths[rank])return 237;
  auto out=alloc<float>(B*H);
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
   if(!retained1149.insert(weight).second||!retained1149.insert(head).second)return 255;
   firstWord=base438;wordCount=words;
   fprintf(stderr,"HEAD1149 loaded %u %u\n",firstWord,wordCount);
  }else{
   if(!weight||!head||firstWord!=base438||wordCount!=words)return 255;
   fprintf(stderr,"HEAD1149 reuse %u\n",seq);
  }
  // Collapse the four residual channels in native FP32 before exchanging
  // hidden shards. The normalizer still sees all 5120 columns in order.
  auto beginHead1149=chrono::steady_clock::now();
  Packet327 pieces[3];
  for(int k=0;k<3;k++)pieces[k].resize(size_t(B)*widths[k]*sizeof(float));
  for(unsigned j=0;j<3;j++){
   auto state1149=j==2?st3:j?st2:st;
   auto mix1149=(HcMix*)(j==2?thirdRoute:j?late373:early368);
   enqueue_hc_collapse(state1149,mix1149,R,D,(float*)pieces[rank].gpu+j*R*D,nullptr);
  }
  OK(sync1149());
  transfer(pieces,false);
  cat340<<<B,256>>>((float*)pieces[0].gpu,(float*)pieces[1].gpu,(float*)pieces[2].gpu,out,640);
  enqueue_rms_norm(out,weight,B,H,H,1e-20F,out,nullptr);
  digest(out,B,H,0,1,"headInput");
  fprintf(stderr,"SHARD1149 %u %u %zu %.6f\n",seq,rank,pieces[rank].n,chrono::duration<double,milli>(chrono::steady_clock::now()-beginHead1149).count());
  auto logits=alloc<float>(B*words);
  if(R!=6||active1149<1||active1149>3)return 237;
  const unsigned rows1149=active1149*R;
  auto startVoc1149=chrono::steady_clock::now();
  if(words%16)return 254;
  {
   if(rows1149==6){vocab1197<6,2,4><<<words/8,128>>>(head,out,logits,words);}
   else if(rows1149==12){vocab1197<12,4,4><<<words/16,128>>>(head,out,logits,words);}
   else{vocab1197<18,4,4><<<words/16,128>>>(head,out,logits,words);}
  }
  OK(sync1149());
  fprintf(stderr,"VOCAB1149 %u %u %.6f\n",seq,rows1149,chrono::duration<double,milli>(chrono::steady_clock::now()-startVoc1149).count());

  if(!split||words<256)return 237;
  auto winners=alloc<Best1149>(B);
  if(!seq){
   vector<float> ties(1024,-2);
   ties[511]=ties[254]=ties[763]=1;
   ties[512+7]=numeric_limits<float>::quiet_NaN();
   auto test=gpu(ties);
   winner1149<<<2,256>>>(test,512,900,winners);
   Best1149 check[2];
   OK(hipMemcpy(check,winners,sizeof(check),hipMemcpyDeviceToHost));
   if(check[0].id!=1154||check[0].value!=1||check[1].id!=~0u||
      better1149(Best1149{1,86144},Best1149{1,43136}).id!=43136)return 238;
   fprintf(stderr,"TIES1149 ok\n");
  }
  auto startTop=chrono::steady_clock::now();
  Packet327 picks[3];
  for(auto& p:picks)p.resize(B*sizeof(Best1149));
  winner1149<<<rows1149,256>>>(logits,words,base438,winners);
  OK(hipMemcpy(picks[rank].cpu,winners,rows1149*sizeof(Best1149),hipMemcpyDeviceToHost));
  for(unsigned slot=active1149;slot<3;slot++)
   memcpy(picks[rank].cpu+slot*R*sizeof(Best1149),picks[rank].cpu,R*sizeof(Best1149));
  transfer(picks);
  Best1149 best[B];
  for(unsigned j=0;j<B;j++){
   for(int k=0;k<3;k++){
    Best1149 b;memcpy(&b,picks[k].cpu+j*sizeof(b),sizeof(b));
    if(!isfinite(b.value)||b.id<start[k]||b.id>=start[k]+vocab[k])return 239;
    best[j]=k?better1149(best[j],b):b;
   }
  }
  fprintf(stderr,"PICKS1149 %u %.6f\n",seq,chrono::duration<double,milli>(chrono::steady_clock::now()-startTop).count());
  for(unsigned j=0;j<3;j++){
   for(unsigned k=0;k<R;k++){
    // Shadow slots never commit a client token or inherit rejected scores.
    unsigned top=j>=active1149?0u:best[j*R+k].id;
    if(j>=active1149)cap1149[j]=1;
    if(forced1149[j] ? k+1==forced1149[j] : (k+1==cap1149[j]||top==stop1149[j]||top!=token408[j*R+k+1])){
     real1149[j]=k+1;
     // Each verified row predicts the next token. Only emit the accepted prefix.
     printf("emit %u",j);
     for(unsigned h=0;h<=k;h++)printf(" %u",j>=active1149?0u:best[j*R+h].id);
     printf("\n");
     next1149[j]=top;
     fprintf(stderr,"ACCEPT1149 %u %u %u %u\n",seq,j,k+1,top);
     printf("keep %u %u\nnext %u %u\n",j,k+1,j,top);
     break;
    }
   }
  }
  if(fflush(stdout))return 242;
 {
  auto stamp=chrono::steady_clock::now();
  if(!split||rank>2)return 240;
  for(unsigned j=0;j<active1149;j++){
   const auto& rec=records1149[pick1149[j]];
   bases[j]=rec.start;
   save1149[j]=finalRows[j] && real1149[j]==finalRows[j] && bases[j]<=rec.end && bases[j]<saveEnd1149(j) && !(bases[j]&1);
   if(save1149[j]&&!rank){
    if(dprintf(front958,"%s %u %u 2 %u\n",getenv(j==2?"TP3_SHA_C":j?"TP3_SHA_B":"TP3_SHA_A"),saveEnd1149(j),id1149[j],seq)<=0)return 142;
    unsigned ack=0;
    if(recv(front958,&ack,4,MSG_WAITALL)!=4||ack!=saveEnd1149(j))return 143;
   }
  }
  unsigned live=real1149[0]+(active1149>1?real1149[1]:0)+(active1149>2?real1149[2]:0);
  for(unsigned k=0;k<3;k++)taps1149[k].n=live*3*widths[k]*4;
  auto src=taps1149[rank].cpu;
  size_t pitch=3*D*4;
  memmove(src+real1149[0]*pitch,src+R*pitch,real1149[1]*pitch);
  memmove(src+(real1149[0]+real1149[1])*pitch,src+2*R*pitch,real1149[2]*pitch);
  if(rank==2)move353(taps1149,1,2,true);
  if(rank==0){
   move353(taps1149,0,0,true);
   if(recv(fd[0],predicted1149,sizeof predicted1149,MSG_WAITALL)!=sizeof predicted1149)return 152;
  }
  if(rank==1){
   Task1149 t([&]{move353(taps1149,1,2,false);});
   move353(taps1149,0,0,false);t.join();
   vector<float> hidden(live*3*H);
   for(unsigned k=0;k<3;k++)for(unsigned i=0;i<live*3;i++)
    memcpy(hidden.data()+i*H+offsets[k],taps1149[k].cpu+i*widths[k]*4,widths[k]*4);
   for(unsigned j=0;j<active1149;j++)for(unsigned r=0;r<real1149[j];r++){
    auto p=hidden.data()+((j==2?real1149[0]+real1149[1]:j?real1149[0]:0)+r)*3*H;
    for(unsigned i=0;i<3*H;i++)if(!std::isfinite(p[i]))return 211;
    unsigned char hash[32];SHA256((unsigned char*)p,3*H*4,hash);
    fprintf(stderr,"TAP1149 %u %u %u ",seq,j,r);for(auto v:hash)fprintf(stderr,"%02x",v);fprintf(stderr,"\n");
   }
   namespace ds1149=strix::ds41::dspark;
   static unique_ptr<ds1149::DeviceDrafter> drafter;
   const string home1149="../../sandbox317/weights/";
   if(!drafter){
    setenv("WM_MAP_DRAFT","1",1);
    setenv("STRIX_DS41_DSPARK_BATCH_1PASS","1",1);

    const auto io1449=chrono::steady_clock::now();
    auto source1449=home1149+"WARMIND-1214-DSpark.gguf";
    int file1449=open(source1449.c_str(),O_RDONLY|O_CLOEXEC);
    if(file1449<0)return 251;
    int stage1449=memfd_create("draft1449",MFD_CLOEXEC|MFD_ALLOW_SEALING);
    if(stage1449<0)return 252;
    {
     vector<unsigned char> block(4u<<20);
     SHA256_CTX ctx;SHA256_Init(&ctx);
     size_t total=0;
     for(;;){
      ssize_t n=read(file1449,block.data(),block.size());
      if(n<0)return 253;
      if(!n)break;
      if(write(stage1449,block.data(),n)!=n)return 254;
      SHA256_Update(&ctx,block.data(),size_t(n));
      total+=size_t(n);
     }
     close(file1449);
     unsigned char digest[32];SHA256_Final(digest,&ctx);
     const unsigned char expected[32]={53,14,221,27,130,213,159,254,196,88,156,185,110,199,132,227,50,96,91,254,19,141,28,6,118,103,250,93,144,91,125,93};
     if(total!=7966294016ULL||memcmp(digest,expected,32))return 255;
     if(fcntl(stage1449,F_ADD_SEALS,F_SEAL_SEAL|F_SEAL_SHRINK|F_SEAL_GROW|F_SEAL_WRITE)<0)return 252;
     fprintf(stderr,"DRAFT_STAGE1449 %zu %.5f\n",total,chrono::duration<double>(chrono::steady_clock::now()-io1449).count());fflush(stderr);
    }
    auto w=ds1149::load_weights(home1149+"WARMIND-1214.gguf","/proc/self/fd/"+to_string(stage1449));
    close(stage1449);

    // Use the stock full GPU embedding path for the three DSpark contexts.
    const auto elements1149=w->weights.token_embd.bits.size();
    if(elements1149!=size_t(129280)*5120)return 250;
    auto begin1149=chrono::steady_clock::now();
    {
     vector<unsigned char> bounce1440(chunk1440);
     staging1440=bounce1440.data();
     fprintf(stderr,"DRAFT_BEGIN1440\n");fflush(stderr);
    drafter=make_unique<ds1149::DeviceDrafter>(w->weights);
     staging1440=nullptr;
     fprintf(stderr,"DRAFT_END1440 %zu\n",staged1440);fflush(stderr);
     if(!staged1440)return 250;
    }
    fprintf(stderr,"EMBED1149 %zu %.4f\n",size_t(elements1149*2),chrono::duration<double,milli>(chrono::steady_clock::now()-begin1149).count());
    drafter->set_sequences(3);
   }
   auto startDraft=chrono::steady_clock::now();
   rusage ru1149[4]{};double dt1149[4]{};
   auto stamp1149=[&](int i){if(getrusage(RUSAGE_SELF,ru1149+i))exit(249);dt1149[i]=chrono::duration<double,milli>(chrono::steady_clock::now()-startDraft).count();};
   stamp1149(0);
   auto& d=*drafter;
   ds1149::DeviceDrafter::DraftRequest requests[3];
   for(unsigned j=0;j<active1149;j++){
    d.select(id1149[j]);
    if(!resume1149[j]){
     d.reset();
     if(records1149[pick1149[j]].start<records1149[pick1149[j]].end){
     auto ctx=d.export_context();
     auto f=fopen((req457[j]+".draft708").c_str(),"rb");
     if(!f)return 156;
     auto read1149=[&](void* p,size_t n){if(fread(p,1,n,f)!=n)exit(156);};
     uint64_t cursor=0;unsigned n=0;
     read1149(&cursor,8);read1149(&ctx.start,8);read1149(&ctx.next,8);read1149(&ctx.core,4);read1149(&n,4);
     if(ctx.next!=begins[j]||n>129280)return 157;
     ctx.extra.resize(n);read1149(ctx.extra.data(),4*n);
     for(auto& ring:ctx.rings){ring.resize(128*528);read1149(ring.data(),ring.size());}
     if(fgetc(f)!=EOF||fclose(f))return 158;
     ctx.validate();d.import_context(ctx);
     auto restored=d.export_context();
     if(restored.next!=ctx.next||restored.start!=ctx.start||restored.core!=ctx.core||restored.extra!=ctx.extra||restored.rings!=ctx.rings)return 159;
     }else{
      // reset() clears attention and position only. A fresh prompt must not inherit
      // the vocabulary of a previously restored agent on this sequence slot.
      auto ids1307=std::span<const unsigned>(history1149[j],begins[j]);
      // Immutable ranked draft rows only. Prompt-dependent additions always use this slot's history.
      static const auto core1308=ds1149::choose_vocabulary("files:"+home1149+"vocab/core48k.bin",std::span<const unsigned>{}).vocabulary;
      d.set_vocabulary(core1308);
      const auto added1308=d.add_vocabulary(ids1307);
      fprintf(stderr,"CHOICE1307 %u %u %u %u %zu %zu core1308\n",seq,j,begins[j],core1308.core,core1308.extra.size(),size_t(added1308));
      d.skip_to(begins[j]);
      fprintf(stderr,"FRESH1304 %u %u %u\n",seq,j,id1149[j]);
     }
     fprintf(stderr,"PROMPT1149 %u %u %u\n",seq,j,begins[j]);

    }
    (void)d.add_vocabulary(std::span(token408.data()+j*R,real1149[j]));
    (void)d.add_vocabulary(std::span(&next1149[j],1));
    d.append_hidden(std::span<const float>(hidden.data()+(j==2?real1149[0]+real1149[1]:j?real1149[0]:0)*3*H,real1149[j]*3*H),real1149[j]);
    if(save1149[j]){
     auto ctx=d.export_context();ctx.validate();
     if(ctx.next!=saveEnd1149(j)||ctx.extra.size()>129280)return 155;
     auto f=fopen(("../draft1149.pending."+fileTag(j)).c_str(),"wbx");
     if(!f)return 156;
     auto write1149=[&](const void* p,size_t n){if(n&&fwrite(p,1,n,f)!=n)exit(156);};
     uint64_t cursor=0;unsigned count=ctx.extra.size();
     write1149(&cursor,8);write1149(&ctx.start,8);write1149(&ctx.next,8);write1149(&ctx.core,4);
     write1149(&count,4);write1149(ctx.extra.data(),count*4);
     for(auto& ring:ctx.rings){if(ring.size()!=128*528)return 157;write1149(ring.data(),ring.size());}
     if(fflush(f)||fsync(fileno(f))||fclose(f))return 158;
    }
    requests[j]={id1149[j],next1149[j],5};
   }
   stamp1149(1);
   if(known1452){
    // All live lanes still have input left after these six rows.
    // Keep the target prediction as a one-token fallback. No draft will be consumed.
    for(unsigned j=0;j<active1149;j++){
     proposal[j]=1;
     fill_n(predicted1149[j],6,0u);
     predicted1149[j][0]=next1149[j];
    }
    stamp1149(2);
    fprintf(stderr,"KNOWN1452 %u %u\n",seq,active1149);
   }else{
   auto preds=d.draft_batch(std::span<const ds1149::DeviceDrafter::DraftRequest>(requests,active1149));
   stamp1149(2);
   auto stats1149=d.batch_stats();
   fprintf(stderr,"DPLAN1149 %u %u %llu %llu\n",seq,active1149,(unsigned long long)stats1149.lanes,(unsigned long long)stats1149.passes);
   if(preds.size()!=active1149)return 153;
   for(unsigned j=0;j<active1149;j++){
    if(preds[j].tokens[0]!=next1149[j])return 154;
    double survival=1.;
    proposal[j]=1;
    fprintf(stderr,"CONF1149 %u %u %u",seq,j,id1149[j]);
    for(int k=0;k<5;k++){
     double c=preds[j].confidence[k];
     if(!isfinite(c))return 253;
     const double z=std::exp(-std::abs(c));
     survival*=c>=0?1./(1.+z):z/(1.+z);
     // Widen verification only at long context. Target logits still gate every token.
     const double minimum1462=begins[j]>=131072 ? 0.05 : 0.15;
     if(k==0||survival>=minimum1462)proposal[j]++;
     fprintf(stderr," %.9g",c);
    }
    fprintf(stderr,"\n");
    // Keep all five DSpark proposals. The target still verifies each row.
    fprintf(stderr,"DRAFT1149 %u %u",seq,j);
    for(int k=0;k<6;k++){
     unsigned id=preds[j].tokens[k];
     if(id>=V)return 155;
     predicted1149[j][k]=id;
     fprintf(stderr," %u",id);
    }
    fprintf(stderr,"\n");
   }
   }
   for(unsigned j=active1149;j<3;j++)fill_n(predicted1149[j],6,0u);
   if(send(fd[0],predicted1149,sizeof predicted1149,MSG_NOSIGNAL)!=sizeof predicted1149)return 156;
   for(unsigned peer=0;peer<2;peer++)
    if(send(fd[peer],proposal,sizeof proposal,MSG_NOSIGNAL)!=sizeof proposal)return 254;
   stamp1149(3);
   for(int ii=1;ii<=3;ii++){
    auto& x=ru1149[ii-1];auto& y=ru1149[ii];
    fprintf(stderr,"COST1149 %u %d %.6f %ld %ld %ld %ld %ld\n",seq,ii,dt1149[ii]-dt1149[ii-1],y.ru_majflt-x.ru_majflt,y.ru_minflt-x.ru_minflt,y.ru_inblock-x.ru_inblock,y.ru_nvcsw-x.ru_nvcsw,y.ru_nivcsw-x.ru_nivcsw);
   }
   fprintf(stderr,"DRAFTMS1149 %u %.6f\n",seq,chrono::duration<double,milli>(chrono::steady_clock::now()-startDraft).count());
  }
  if(rank!=1&&recv(fd[rank/2],proposal,sizeof proposal,MSG_WAITALL)!=sizeof proposal)return 254;
  for(unsigned j=0;j<active1149;j++){
   if(!proposal[j]||proposal[j]>6||real1149[j]>6||!(keepMask&(1u<<(j*6+real1149[j]-1))))return 254;
   nextWidth[id1149[j]]=proposal[j];
   ownerTicket[id1149[j]]=seq?atoi(getenv(j==2?"TICKET_C":j?"TICKET_B":"TICKET_A")):j;
  }
  fprintf(stderr,"NARROW1149 %u %u %u %u\n",seq,missed1149,reducedA1149,reducedB1149);
  fprintf(stderr,"MASK1149 %u %u %u %u %u %u\n",seq,keepMask,filteredCalls,proposal[0],proposal[1],proposal[2]);
  fprintf(stderr,"TAPMS1149 %u %u %.6f\n",seq,live,chrono::duration<double,milli>(chrono::steady_clock::now()-stamp).count());
 }
 for(unsigned j=0;j<3;j++){
  if(!save1149[j])continue;
  saved464[j]=open_memstream(&fresh1149[j],&freshLen1149[j]);
  if(!saved464[j]||fwrite(history1149[j]+bases[j],4,begins[j]-bases[j],saved464[j])!=begins[j]-bases[j]||fwrite(token408.data()+j*R,4,real1149[j],saved464[j])!=real1149[j])return 223;
 }
  for(unsigned layer=2;layer<=39;layer++)snapshot464(layer);
  for(unsigned j=0;j<3;j++){
   if(held1277[j]){
    if(j<active1149 || !resume1149[j] || save1149[j] || forced1149[j] ||
       carries1149[j] || tokens1149[id1149[j]].size()!=begins[j])return 244;
    fprintf(stderr,"HELD1277 %u %u %u %u\n",seq,j,id1149[j],begins[j]);
    continue;
   }
   unsigned end=begins[j]+real1149[j];
   ends1149[id1149[j]]=end;nextId1149[id1149[j]]=next1149[j];copy_n(predicted1149[j],6,draftIds1149[id1149[j]]);
   auto partialName=file464(j,end);
   auto fp=saved464[j];
   if(carries1149[j]!=(j<active1149?3:0)*(end%2))return 244;
   fprintf(stderr,"CARRY1149 %u %u %u %u %u\n",seq,j,id1149[j],end,carries1149[j]);
   if(tokens1149[id1149[j]].size()!=begins[j])return 158;
   tokens1149[id1149[j]].insert(tokens1149[id1149[j]].end(),token408.begin()+j*R,token408.begin()+j*R+real1149[j]);
   key1149[j]=req457[j];end1149[j]=end;
   if(!save1149[j])continue;
   size_t bytes=4*end+38*128*528+356*(3*(end/2)+end)+4096*carries1149[j]-894*bases[j];
   if(ftell(fp)!=long(bytes)||fclose(fp)||freshLen1149[j]!=bytes)return 245;
   const auto path1149="../delta1149.pending."+fileTag(j)+"."+to_string(rank);
   auto file1149=fopen(path1149.c_str(),"wbx");
   if(!file1149||fwrite(fresh1149[j],1,bytes,file1149)!=bytes||fflush(file1149)||fsync(fileno(file1149))||fclose(file1149))return 246;
   free(last1149[j]);last1149[j]=fresh1149[j];size1149[j]=bytes;
   key1149[j]=req457[j];end1149[j]=end;
   {
    unsigned char hash[32];SHA256((unsigned char*)last1149[j],bytes,hash);
    fprintf(stderr,"STATE1149 %u %u ",seq,j);for(auto c:hash)fprintf(stderr,"%02x",c);fprintf(stderr,"\n");
   }
  }
  OK(sync1149());
  for(unsigned j=0;j<B;j++)
   fprintf(stderr,"GREEDY1149 %u %u %u %u %.9g\n",rank,j,begins[j/R]+j%R,best[j].id,best[j].value);
 }
 OK(sync1149());

 OK(hipEventDestroy(ready362));
  fprintf(stderr,"GROUP1149 %u %lu\n",seq,calls1149.load());
  fprintf(stderr,"TRIM1149 %u %u %zu %zu\n",seq,unsigned(trim1149),trimBytes1149[0],trimBytes1149[1]);
 for(auto t:ready388)OK(hipEventDestroy(t));
 return 0;
}
int main(int argc,char**argv){
 const char* path=getenv("SHARE1184");
 if(!path||argc!=5)return 171;
 auto f=fopen(path,"rb");
 if(!f||!importer1184.read(f,atoi(argv[1]))||fgetc(f)!=EOF||fclose(f))return 172;
 if(argc==5&&atoi(argv[1])==0){
  int pair[2];if(socketpair(AF_UNIX,SOCK_STREAM,0,pair))return 201;
  child1149=fork();if(child1149<0)return 202;
  if(!child1149){
   close(pair[0]);
   if(dup2(pair[1],0)<0||dup2(pair[1],1)<0||chdir("../capture407"))_exit(203);
   close(pair[1]);setenv("STRIX_DS41_PREFILL_SLABS","1",1);setenv("WM_BIG_PROMPT","1",1);
   execl(getenv("FRONT1188"),"front1149",(char*)nullptr);_exit(204);
  }
  front958=pair[0];close(pair[1]);
 }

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

 active1149=atoi(getenv("LIVE1149"));if(!active1149||active1149>3)return 241;
 arena1149.init();
 pulse1149::Worker bridge1149;
 const bool m5732=atoi(argv[1])==0||atoi(argv[1])==2;
 for(unsigned seq=0;;seq++){
  auto begin=chrono::steady_clock::now();
  if(seq)argv[3][0]=(atoi(getenv("TP3_POS_A"))/512)%2+'0';
  fprintf(stderr,"MODE1149 %u %u\n",seq,(seq/15+seq%15/5)%4);
  meter=Meter1149{};for(auto& x:obs1149)x=0;int rc=block1149(argc,argv,seq);
  if(rc)return rc;
  OK(sync1149());
  fprintf(stderr,"ARENA1149 %u %zu %zu\n",seq,arena1149.count,arena1149.used);
  arena1149.clear();
  vector<void*> discard;
  for(auto p:live1149)if(!retained1149.count(p))discard.push_back(p);
  for(auto p:discard)recycle1149(p);
  fprintf(stderr,"POOL1149 %u %zu %zu %zu %zu\n",seq,hitsPool1149,saved1149,fresh1149,spare1149);
  fprintf(stderr,"RECYCLE1360 %u %zu %zu\n",seq,tiny1360,eng1360);
  tiny1360=eng1360=0;
  hitsPool1149=saved1149=fresh1149=0;
  fprintf(stderr,"PACK1149 %u %zu %zu %u\n",seq,projected1149.size(),packedBytes1149,packedHits1149);
  if(projected1149.size()!=307||packedHits1149!=(seq?307:0))return 251;
  packedHits1149=0;
  constexpr size_t retainedExpected1149=1266+3*7;
  if(!seq)fprintf(stderr,"OWNED1149 %zu %zu %zu\n",live1149.size(),retained1149.size(),retainedExpected1149);
  if(live1149.size()!=retainedExpected1149||retained1149.size()!=retainedExpected1149||hits1149!=(seq?114:0))return 240;
  fprintf(stderr,"BANK1149 %u %zu %u\n",seq,bytes1149,hits1149);
  hits1149=0;
  fprintf(stderr,"BOUNDARY1149 %u %zu %.6f\n",seq,live1149.size(),chrono::duration<double>(chrono::steady_clock::now()-begin).count());
  if(meter.depth)return 250;
  string stats="OBS1149 "+to_string(seq);
  for(auto x:obs1149)stats+=" "+to_string(x);
  fprintf(stderr,"%s\n",stats.c_str());
  fprintf(stderr,"ORDER1324 %u %u\n",seq,unsigned(atoi(argv[1])));
  string perf="METER1149 "+to_string(seq);
  for(int i=0;i<9;i++)perf+=" "+to_string(meter.ns[i])+" "+to_string(meter.count[i]);
  fprintf(stderr,"%s\n",perf.c_str());
  if(bridge1149.failed)return 252;
  fprintf(stderr,"BRIDGE1149 %u %llu\n",seq,bridge1149.submissions.load());
  if(m5732)bridge1149.touch();
  printf("done1149 %u\n",seq);fflush(stdout);
  if(false){
   setenv("TP3_POS_A",to_string(end1149[0]).c_str(),1);
   setenv("TP3_POS_B",to_string(end1149[1]).c_str(),1);
   continue;
  }
  char line[330],a[65],b[65],c[65],extra;unsigned x,y,z,ta,tb,tc;
  if(!fgets(line,sizeof line,stdin)||!strcmp(line,"stop\n"))break;
  if(!strcmp(line,"release1238\n")){
   OK(hipDeviceSynchronize());
   if(front958>=0){
    unsigned ack=0;
    if(dprintf(front958,"0 0 0 3\n")<=0||recv(front958,&ack,4,MSG_WAITALL)!=4||ack!=1238)return 208;
   }
   printf("released1238 %u\n",seq);fflush(stdout);
   if(!fgets(line,sizeof line,stdin)||!strcmp(line,"stop\n"))break;
   if(!strcmp(line,"prepare1248\n")){
    if(front958<0)return 209;
    unsigned ack=0;
    if(dprintf(front958,"0 0 0 4\n")<=0||recv(front958,&ack,4,MSG_WAITALL)!=4||ack!=1248)return 210;
    printf("prepared1248 %u\n",seq);fflush(stdout);
    if(!fgets(line,sizeof line,stdin)||!strcmp(line,"stop\n"))break;
   }
  }
  if(sscanf(line,"%64[0-9a-f] %u %64[0-9a-f] %u %64[0-9a-f] %u %u %u %u %u %c",a,&x,b,&y,c,&z,&ta,&tb,&tc,&active1149,&extra)!=10||!active1149||active1149>3)return 241;
  setenv("TICKET_A",to_string(ta).c_str(),1);setenv("TICKET_B",to_string(tb).c_str(),1);setenv("TICKET_C",to_string(tc).c_str(),1);
  setenv("TP3_SHA_A",a,1);setenv("TP3_SHA_B",b,1);setenv("TP3_SHA_C",c,1);
  setenv("TP3_POS_A",to_string(x).c_str(),1);setenv("TP3_POS_B",to_string(y).c_str(),1);setenv("TP3_POS_C",to_string(z).c_str(),1);
 }
 if(front958>=0){close(front958);int status=0;if(waitpid(child1149,&status,0)!=child1149||status!=0)return 207;}
 Task1149::shutdown();
 OK(hipHostFree(arena1149.cpu));
 for(auto p:last1149)free(p);
 for(int f:fd)if(f>=0)close(f);

 OK(hipDeviceSynchronize());
 for(auto p:importer1184.ptr){
  if(!p||!retained1149.erase(p)||!live1149.erase(p)||!sizes1149.erase(p))return 174;
 }
 if(!importer1184.close())return 175;
 for(auto p:retained1149)OK(hipFree(p));
 drain1149();
 return live1149.empty()?0:242;
}
