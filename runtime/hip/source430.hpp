#pragma once
#include <array>
#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <memory>
namespace native430 {
struct Span { uint64_t weight, scale; };
struct Source {
 using File=std::unique_ptr<FILE,decltype(&fclose)>;
 File file{nullptr,&fclose};
 std::array<Span,3*384> map{};
 std::vector<uint8_t> data,scales;
 static void read(FILE* f,uint64_t off,void* dst,size_t n){
  if(!f||fseeko(f,off,SEEK_SET)||fread(dst,1,n,f)!=n)throw std::runtime_error("expert source short read");
 }
 Source(std::string root,unsigned layer){
  if(layer<20||layer>=40)throw std::runtime_error("bad layer");
  File idx(fopen((root+"/source430/layer"+std::to_string(layer)).c_str(),"rb"),&fclose);
  uint64_t hdr[2];
  read(idx.get(),0,hdr,sizeof hdr);
  if(hdr[0]!=layer)throw std::runtime_error("expert source layer mismatch");
  read(idx.get(),sizeof hdr,map.data(),sizeof map);
  if(fgetc(idx.get())!=EOF)throw std::runtime_error("expert map trailing bytes");
  char name[128];snprintf(name,sizeof name,"/model-%05u-of-00048.safetensors",layer+3);
  file.reset(fopen((root+name).c_str(),"rb"));
  if(!file||fseeko(file.get(),0,SEEK_END)||ftello(file.get())!=(off_t)hdr[1])throw std::runtime_error("expert source size mismatch");
 }
 void rows(unsigned k,unsigned expert,unsigned first,unsigned count,uint8_t* out){
  unsigned height=k==2?5120:2304,blocks=k==2?72:160;
  if(k>=3||expert>=384||first>=height||!count||count>height-first)throw std::runtime_error("bad expert slice");
  auto a=map[384*k+expert];
  size_t n=count*blocks;
  data.resize(n*16);scales.resize(n);
  read(file.get(),a.weight+first*blocks*16,data.data(),data.size());
  read(file.get(),a.scale+first*blocks,scales.data(),n);
  for(size_t i=0;i<n;i++){
   auto x=data.data()+16*i;
   auto y=out+17*i;
   y[0]=scales[i];
   for(int j=0;j<8;j++){
    y[2*j+1]=(x[j]&15)|(x[j+8]<<4);
    y[2*j+2]=(x[j]>>4)|(x[j+8]&240);
   }
  }
 }
};
}
