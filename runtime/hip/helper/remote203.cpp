// Warmind 1214 DSpark helper. Modified for the three-node Strix Halo runtime.
#include "link_config.hpp"
#include "strix/deepseek41/dspark/ds41_dspark_files.hpp"
#include "strix/deepseek41/dspark/ds41_dspark_vocab.hpp"
#include "strix/deepseek41/dspark/hip_ds41_dspark.hpp"
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <unistd.h>
#include <cstdio>
#include <fstream>
#include <cstring>
#include <chrono>
using namespace strix::ds41::dspark;
using U=uint32_t;
int fd=-1;
void need(bool ok){if(!ok)throw std::runtime_error("invalid draft protocol");}
void io(void* p,size_t n,bool tx=false){
 auto b=(char*)p;while(n){auto k=tx?send(fd,b,n,MSG_NOSIGNAL|MSG_MORE):recv(fd,b,n,0);need(k>0);b+=k;n-=k;}
}
template<class T> void wr(T &x){io(&x,sizeof x,true);}
void ans(Draft d){wr(d.tokens);wr(d.confidence);wr(d.candidates);}
void snapshot(ContextSnapshot &s,bool tx){
 io(&s.start,8,tx);io(&s.next,8,tx);io(&s.core,4,tx);
 U n=s.extra.size();io(&n,4,tx);need(n<=129280);s.extra.resize(n);io(s.extra.data(),n*4,tx);
 for(auto& r:s.rings){r.resize(128*528);io(r.data(),r.size(),tx);}
 s.validate();
}
void init203();void expert203(unsigned,const void*,float*,float);
int main(int argc,char**){
 try{
 auto w=load_weights("weights/WARMIND-1214.gguf","weights/WARMIND-1214-DSpark.gguf");
 auto it=w->mappings.find("token_embd.weight");
 DeviceDrafter d(w->weights,it==w->mappings.end()?std::shared_ptr<void>{}:it->second);
 w.reset();init203();d.set_sequences(3);
 auto begin=[&](std::vector<U> ids,U first){
  auto choice=choose_vocabulary("auto:weights/vocab",ids);
  d.set_vocabulary(choice.vocabulary);(void)d.add_vocabulary(ids);
  (void)d.add_vocabulary(std::span(&first,1));
 };
 std::vector<float> x(128*main_width);
 if(argc>1){
  for(U lane=0;lane<3;lane++){
   d.select(lane);d.reset();begin({1,42,100+lane},700+lane);
   for(U j=0;j<5;j++){
    for(U i=0;i<x.size();i++)x[i]=float(int((i+j*13+lane*7)%251)-125)/512;
    d.append_hidden(x,128);
   }
   auto s=d.export_context();auto a=d.draft(700+lane,false,nullptr,5);
   std::ofstream f("tp3test/ref61-"+std::to_string(lane),std::ios::binary);
   f.write((char*)&a.tokens,sizeof a.tokens);f.write((char*)&a.confidence,sizeof a.confidence);f.write((char*)&a.candidates,sizeof a.candidates);
   for(auto& r:s.rings)f.write((char*)r.data(),r.size());
   for(U k=0;k<12;k++){
    const U n=1+(k+lane)%5;
    for(U i=0;i<n*main_width;i++)x[i]=float(int((i+k*17+lane*31)%251)-125)/512;
    d.append_hidden(std::span<const float>(x.data(),n*main_width),n);
    U token=710+k+lane;
    (void)d.add_vocabulary(std::span(&token,1));
    auto q=d.draft(token,false,nullptr,5);
    f.write((char*)&q.tokens,sizeof q.tokens);f.write((char*)&q.confidence,sizeof q.confidence);f.write((char*)&q.candidates,sizeof q.candidates);
   }
   auto last=d.export_context();for(auto& r:last.rings)f.write((char*)r.data(),r.size());
   d.reset();
  }
  d.select(0);
 }
 std::array<char,32> key{},got{};
 std::ifstream f("session155",std::ios::binary);need(bool(f.read(key.data(),32)));
 int l=socket(AF_INET,SOCK_STREAM,0),one=1;need(l>=0);
 sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_port=htons(50997);addr.sin_addr.s_addr=link_config::address(true,0);
 need(!setsockopt(l,SOL_SOCKET,SO_REUSEADDR,&one,sizeof one));
 need(!setsockopt(l,SOL_SOCKET,SO_BINDTODEVICE,link_config::nic(0,0),strlen(link_config::nic(0,0))+1));
 need(!bind(l,(sockaddr*)&addr,sizeof addr)&&!listen(l,1));
 puts("ready60");fflush(stdout);
 sockaddr_in peer{};socklen_t z=sizeof peer;fd=accept(l,(sockaddr*)&peer,&z);close(l);
 need(fd>=0&&peer.sin_addr.s_addr==link_config::address(false,0));
 setsockopt(fd,IPPROTO_TCP,TCP_NODELAY,&one,sizeof one);
 io(got.data(),32);need(got==key);U seq=0;
 for(;;){
  U h[6];auto first=recv(fd,h,sizeof h,0);
  if(first==0){puts("peer closed between requests");break;}
  need(first>0);io((char*)h+first,sizeof h-first);need(h[0]==0x44533630&&h[1]==++seq&&h[2]<3);
  d.select(h[2]);U op=h[3],n=h[4],arg=h[5];
  if(op==0)break;
  if(op==1)d.reset();
  else if(op==2||op==3){
   need(n<=262144&&arg<129280);std::vector<U> ids(n);io(ids.data(),4*n);
   for(auto id:ids)need(id<129280);
   if(op==2)begin(ids,arg);else (void)d.add_vocabulary(ids);
  }else if(op==4){
   need(n>0&&n<=128&&arg<=262144&&(!arg||n==128));
   io(x.data(),size_t(n)*main_width*4);
   if(arg){
    auto state=d.export_context();state.next+=arg;d.import_context(state);
   }
   d.append_hidden(std::span<const float>(x.data(),n*main_width),n);
  }else if(op==5){need(n>=1&&n<=5&&arg<129280);ans(d.draft(arg,false,nullptr,n));}
  else if(op==6){auto s=d.export_context();snapshot(s,true);}
  else if(op==7){ContextSnapshot s;snapshot(s,false);d.import_context(s);}
  else if(op==8){
   need(n>=1 && n<=512);
   static std::vector<U> buf(512*5808/4);
   static std::vector<float> res(512*10240);
   io(buf.data(),5808*n);
   for(unsigned j=0;j<6*n;j++)need(buf[j]<384);
   float limit;memcpy(&limit,&arg,4);
   expert203(n,buf.data(),res.data(),limit);
   io(res.data(),n*40960,true);
  }
  else need(false);
  auto next=d.next();wr(seq);
  auto ptr=reinterpret_cast<const char*>(&next);
  for(size_t left=sizeof next;left;){auto sent=send(fd,ptr,left,MSG_NOSIGNAL);need(sent>0);left-=sent;ptr+=sent;}
 }
 close(fd);return 0;
 }catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
}
