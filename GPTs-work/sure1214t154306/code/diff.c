#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>
static inline float f(uint16_t h){ uint32_t u=(uint32_t)h<<16; float x; memcpy(&x,&u,4); return x; }
int compare(const uint16_t* a,const uint16_t* b,const uint16_t* c,size_t n,double *v){
 for(size_t i=0;i<n;i++){
  double x=f(a[i]),y=f(b[i]),z=f(c[i]);
  if(!isfinite(x)||!isfinite(y)||!isfinite(z)) return -1;
  v[0]+=x!=y;v[1]+=x!=z;v[2]+=y!=z;
  v[3]+=x*x;v[4]+=(y-x)*(y-x);v[5]+=(z-x)*(z-x);v[6]+=(y-z)*(y-z);
 }
 return 0;
}
