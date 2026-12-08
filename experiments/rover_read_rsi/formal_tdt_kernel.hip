#include <hip/hip_runtime.h>
#include <math.h>

// One block processes an utterance. States on each (t+u) diagonal are independent.
// W = padded label width including blank position; K = [blank,label,duration...].
__device__ inline float plus(float a,float b) {
    if(a==-INFINITY)return b;
    if(b==-INFINITY)return a;
    return fmaxf(a,b)+log1pf(expf(-fabsf(a-b)));
}
__global__ void transducer(const float* arc,const int* lens,const int* dims,const int* ds,
                           float* alpha,float* beta,float* grad,float* loss,
                           int maxT,int W,int D,int rnnt) {
    int n=blockIdx.x,T=lens[n],U=dims[n],K=2+D,size=maxT*W,offset=n*size;
    arc+=offset*K;grad+=offset*K;alpha+=offset;beta+=offset;
    for(int diag=0;diag<T+U;diag++){
        for(int u=threadIdx.x;u<=U;u+=blockDim.x){
            int t=diag-u;if(t<0||t>=T)continue;
            float a=(t==0&&u==0)?0.f:-INFINITY;
            if(rnnt){
                if(t){int s=(t-1)*W+u;a=plus(a,alpha[s]+arc[s*K]);}
                if(u){int s=t*W+u-1;a=plus(a,alpha[s]+arc[s*K+1]);}
            }else for(int k=0;k<D;k++){
                int d=ds[k];if(t<d)continue; int s=(t-d)*W+u;
                if(d)a=plus(a,alpha[s]+arc[s*K]+arc[s*K+2+k]);
                if(u){s--;a=plus(a,alpha[s]+arc[s*K+1]+arc[s*K+2+k]);}
            }
            alpha[t*W+u]=a;
        }
        __syncthreads();
    }
    for(int diag=T+U-1;diag>=0;diag--){
        for(int u=threadIdx.x;u<=U;u+=blockDim.x){
            int t=diag-u;if(t<0||t>=T)continue; int s=t*W+u;const float* p=arc+s*K;
            float b=-INFINITY;
            if(rnnt){
                if(t+1<T)b=p[0]+beta[s+W];else if(u==U)b=p[0];
                if(u<U)b=plus(b,p[1]+beta[s+1]);
            }else for(int k=0;k<D;k++){
                int d=ds[k],tt=t+d;
                if(d && (tt<T || (tt==T && u==U)))b=plus(b,(p[0]+p[2+k])+(tt==T?0.f:beta[tt*W+u]));
                if(u<U && tt<T)b=plus(b,(p[1]+p[2+k])+beta[tt*W+u+1]);
            }
            beta[s]=b;
        }
        __syncthreads();
    }
    // Normalize by the log probability from the same backward recurrence.
    float z=beta[0]; if(!threadIdx.x)loss[n]=-z;
    for(int j=threadIdx.x;j<T*(U+1);j+=blockDim.x){
        int t=j/(U+1),u=j%(U+1),s=t*W+u;const float* p=arc+s*K;float* g=grad+s*K;
        float a=alpha[s]-z,gb=0.f,gt=0.f;
        if(rnnt){
            if(t+1<T || u==U) gb=-expf(a+p[0]+(t+1==T?0.f:beta[s+W]));
            if(u<U) gt=-expf(a+p[1]+beta[s+1]);
        }else for(int k=0;k<D;k++){
            int d=ds[k],tt=t+d;float bd=0.f,td=0.f;
            if(d && (tt<T || (tt==T && u==U)))bd=-expf(a+p[0]+p[2+k]+(tt==T?0.f:beta[tt*W+u]));
            if(u<U && tt<T)td=-expf(a+p[1]+p[2+k]+beta[tt*W+u+1]);
            gb+=bd;gt+=td;g[2+k]=bd+td;
        }
        g[0]=gb;g[1]=gt;
    }
}

extern "C" int lattice(const float* arc,const int* lens,const int* dims,const int* ds,
                       float* alpha,float* beta,float* grad,float* loss,
                       int batch,int maxT,int W,int D,int rnnt,void* stream){
    hipLaunchKernelGGL(transducer,dim3(batch),dim3(64),0,(hipStream_t)stream,
                       arc,lens,dims,ds,alpha,beta,grad,loss,maxT,W,D,rnnt);
    return (int)hipGetLastError();
}
