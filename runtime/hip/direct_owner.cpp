// Warmind direct TP3 expert owner. Adapted from shared1383-773.hip.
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
}

#include <future>
#include <thread>
#include <chrono>
#include <cstring>
#include <unistd.h>
#include "source430.hpp"
using namespace std;
#define OK(call) do { auto rc=(call); if(rc!=hipSuccess){fprintf(stderr,"%s failed: %s\n",#call,hipGetErrorString(rc));exit(88);} } while(0)

int main(int argc,char** argv){
 if(argc!=5||strlen(argv[1])!=1||argv[1][0]<'0'||argv[1][0]>'2')return 91;
 const unsigned rank=argv[1][0]-'0';
 const char* path=getenv("SHARE1184");
 if(!path||!*path||access(path,F_OK)==0)return 92;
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


 puts("ready");fflush(stdout);
 share1183::Manifest manifest;
 manifest.rank=rank;
 vector<unsigned char*> bank;
 size_t total=0;
 const char* names[]={"gate","up","down"};
 const size_t gate_stride=share1183::expected(rank,0)/384;
 const size_t down_stride=share1183::expected(rank,2)/384;
 vector<unsigned> selected773(384);
 for(unsigned i=0;i<384;i++)selected773[i]=i;
 for(unsigned consumer377=2;consumer377<40;consumer377++)for(unsigned k=0;k<3;k++){
  auto begin=chrono::steady_clock::now();
  const unsigned m=384;
  const size_t stride=k==2?down_stride:gate_stride;
  unsigned char* ptr=nullptr;
  OK(hipMalloc((void**)&ptr,m*stride));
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
   auto path=local404?(string(consumer377>=20?"../native429/blk.":"../native404/blk.")+to_string(consumer377)+".ffn_"+names[k]+"_exps.weight"):(consumer377>3?"../expert377_"+to_string(consumer377)+"/":string(consumer377==3?"../expert373/":"../expert369/"))+to_string(rank);
   FILE* f=fopen(path.c_str(),"rb");if(!f)exit(81);
   const size_t width=local404?2304ULL*2720:stride;
   const size_t offset=local404?0:k*384ULL*gate_stride;
   const size_t length=local404?384ULL*width:384ULL*(2*gate_stride+down_stride);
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

  if(!share1183::publish(manifest,consumer377,k,ptr,m*stride))return 172;
  bank.push_back(ptr);
  total+=m*stride;
  fprintf(stderr,"LOAD773 %u %u %u %u %zu %.6f\n",consumer377,rank,k,m,stride,chrono::duration<double,milli>(chrono::steady_clock::now()-begin).count());
 }
 OK(hipDeviceSynchronize());
 if(bank.size()!=114||total!=(rank==1?83825786880ULL:95256576000ULL))return 174;
 auto f=fopen(path,"wbx");
 if(!f||fwrite(&manifest,sizeof(manifest),1,f)!=1||fclose(f))return 176;
 malloc_trim(0);
 printf("parked1184 %zu\n",total);fflush(stdout);
 char line[32];
 bool stopped=fgets(line,sizeof line,stdin)&&!strcmp(line,"stop\n");
 for(auto ptr:bank)OK(hipFree(ptr));
 return stopped?0:177;
}
