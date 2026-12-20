typedef union { unsigned u; float x; } F;
int cast1214(void *dst,const void *src,const unsigned char *sc,unsigned rows,unsigned width,int dt,int half){
 for(unsigned i=0;i<rows*width;i++){
  float x;
  if(dt==4)x=((const float*)src)[i];
  else if(dt==2)x=(F){.u=(unsigned)((const unsigned short*)src)[i]<<16}.x;
  else{
   unsigned b=((const unsigned char*)src)[i],e=(b>>3)&15;
   unsigned scale=sc[(i/width/32)*(width/32)+(i%width)/32];
   if((b&127)==127||scale==255)return 1;
   int p=(int)scale-127+(e?e:1)-10;
   if(p < -126 || p>127)return 2;
   x=(F){.u=(unsigned)(p+127)<<23}.x*((b&7)+(e?8:0));
   if(b&128)x=-x;
  }
  if(!__builtin_isfinite(x))return 3;
  if(half){
   _Float16 y=(_Float16)x;
   if(!__builtin_isfinite((float)y))return 4;
   ((_Float16*)dst)[i]=y;
  }else ((float*)dst)[i]=x;
 }
 return 0;
}

int q8(unsigned char *o,const unsigned short *w,unsigned blocks){
 for(unsigned i=0;i<blocks;i++,o+=34,w+=32){
  float x[32],mx=0;
  for(int j=0;j<32;j++){
   x[j]=(F){.u=((unsigned)w[j])<<16}.x;
   if(!__builtin_isfinite(x[j]))return 1;
   float a=__builtin_fabsf(x[j]);
   if(a>mx)mx=a;
  }
  float d=mx/127.0f,inv=d?1.0f/d:0;
  _Float16 scale=(_Float16)d;
  if(!__builtin_isfinite((float)scale)||(d!=0&&scale==0))return 2;
  __builtin_memcpy(o,&scale,2);
  for(int j=0;j<32;j++){
   float q=x[j]*inv;
   int t=(int)(q+(q<0?-0.5f:0.5f));
   if(t>127||t< -127)return 3;
   o[2+j]=(unsigned char)t;
  }
 }
 return 0;
}
