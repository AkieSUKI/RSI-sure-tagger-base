#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
static inline float bf(uint16_t h) { uint32_t x=(uint32_t)h<<16; float f;memcpy(&f,&x,4);return f; }
static inline uint16_t round_bf(float f) {uint32_t u;memcpy(&u,&f,4);return (u+0x7fff+((u>>16)&1))>>16;}
int merge(uint16_t *out,const uint16_t *base,const uint16_t *v1,const uint16_t *v2,const uint16_t *v3,size_t n,float a,float b,float c){
 for(size_t i=0;i<n;i++) {
  const float x=bf(base[i]);
  float y=x+(a*(bf(v1[i])-x)+b*(bf(v2[i])-x)+c*(bf(v3[i])-x));
  if(!isfinite(y))return -1;
  out[i]=round_bf(y);
 }
 return 0;
}
