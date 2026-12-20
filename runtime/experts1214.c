int convert(unsigned char *restrict o,const unsigned char *restrict w,const unsigned char *restrict s,unsigned n){
 for(unsigned i=0;i<n;i++,o+=17,w+=16){
  o[0]=s[i];
  for(int j=0;j<8;j++){
   o[1+2*j]=(w[j]&15)|(w[j+8]<<4);
   o[2+2*j]=(w[j]>>4)|(w[j+8]&240);
  }
 }
 return 0;
}
int verify(const unsigned char *o,const unsigned char *w,const unsigned char *s,unsigned n){
 for(unsigned i=0;i<n;i++,o+=17,w+=16){
  if(*o!=s[i])return 1;
  for(int j=0;j<16;j++)
   if(w[j]!=(((o[1+2*(j%8)]>>(4*(j/8)))&15)|(((o[2+2*(j%8)]>>(4*(j/8)))&15)<<4)))return 2;
 }
 return 0;
}
