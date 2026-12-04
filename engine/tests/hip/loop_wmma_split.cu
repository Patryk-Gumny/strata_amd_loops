// Actual narrow-LoRA split-K kernel: model-free coverage, FP64 oracle and graph replay.
#include "strata/kernels/loop_rdna_wmma.cuh"
#include "strata/kernels/gfx_arch.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace strata::kernels;
#define CHECK(x) do { auto err=(x); if(err!=hipSuccess) { std::fprintf(stderr,"%s: %s\n",#x,hipGetErrorString(err)); return 2; } } while(0)
int main(int argc, char** argv) {
    int count=0;
    if(hipGetDeviceCount(&count)!=hipSuccess || count==0) return 77;
    hipDeviceProp_t prop{}; CHECK(hipGetDeviceProperties(&prop,0));
    if(!gfx_arch_is(prop.gcnArchName,"gfx1100") && !gfx_arch_is(prop.gcnArchName,"gfx1151")) return 77;
    const bool bench=argc>1 && std::strcmp(argv[1],"--bench")==0;
    constexpr int R=16, maxT=256, maxK=10240, maxS=8, pad=8;
    uint16_t *dx=nullptr,*da=nullptr; float* dp=nullptr;
    CHECK(hipMalloc((void**)&dx,(size_t)maxT*(maxK+pad)*2));
    CHECK(hipMalloc((void**)&da,(size_t)R*maxK*2));
    CHECK(hipMalloc((void**)&dp,((size_t)maxT*R*maxS+64)*4));
    hipStream_t stream; CHECK(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
    std::mt19937 rng(17011);
    // Values exactly representable in half, with both signs and cancellation.
    auto sample=[&](){return (float)(int(rng()%2049)-1024)/2048.0f;};
    auto hbits=[](float f){auto h=__float2half(f); uint16_t u; std::memcpy(&u,&h,2); return u;};
    int cases=0;
    for(int K:{48,144,2560,10240}) for(int T:{1,15,16,17,63,64,127,255,256}) {
        const int ld=K+pad;
        std::vector<uint16_t> x((size_t)T*ld),a((size_t)R*K);
        std::vector<float> xf(x.size()),af(a.size());
        for(size_t i=0;i<x.size();++i){xf[i]=sample();x[i]=hbits(xf[i]);}
        for(size_t i=0;i<a.size();++i){af[i]=sample();a[i]=hbits(af[i]);}
        CHECK(hipMemcpyAsync(dx,x.data(),x.size()*2,hipMemcpyHostToDevice,stream));
        CHECK(hipMemcpyAsync(da,a.data(),a.size()*2,hipMemcpyHostToDevice,stream));
        for(int S:{2,4,8}) {
            if(K/16<S) continue;
            const size_t n=(size_t)T*R*S;
            std::vector<float> got(n+64);
            CHECK(hipMemsetAsync(dp,0xff,(n+64)*4,stream));
            // Capture and replay twice; no allocation or host synchronization inside launch.
            hipGraph_t graph; hipGraphExec_t exec;
            CHECK(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));
            if(!loop_rdna::launch_wmma_a_split(dx,ld,da,dp,T,K,S,stream)) return 3;
            CHECK(hipStreamEndCapture(stream,&graph));
            CHECK(hipGraphInstantiateWithFlags(&exec,graph,0));
            CHECK(hipGraphLaunch(exec,stream)); CHECK(hipGraphLaunch(exec,stream));
            CHECK(hipStreamSynchronize(stream));
            CHECK(hipMemcpy(got.data(),dp,got.size()*4,hipMemcpyDeviceToHost));
            for(int t=0;t<T;++t) for(int r=0;r<R;++r) for(int s=0;s<S;++s){
                double ref=0, abs_sum=0;
                const int start=(K/16*s/S)*16, end=(K/16*(s+1)/S)*16;
                for(int k=start;k<end;++k){const double v=double(xf[(size_t)t*ld+k])*af[(size_t)r*K+k];ref+=v;abs_sum+=std::abs(v);}
                float actual=got[((size_t)t*R+r)*S+s];
                if(!std::isfinite(actual)||std::abs(actual-ref)>1e-5+2e-6*abs_sum){
                    std::fprintf(stderr,"bad partial K=%d T=%d S=%d t=%d r=%d s=%d got=%g ref=%g\n",K,T,S,t,r,s,actual,ref);return 1;
                }
            }
            for(size_t i=n;i<got.size();++i) if(!std::isnan(got[i])) {std::fprintf(stderr,"guard overwritten\n");return 1;}
            if(bench && T>=64 && K>=2560){
                hipEvent_t start,stop; CHECK(hipEventCreate(&start));CHECK(hipEventCreate(&stop));
                CHECK(hipEventRecord(start,stream));
                for(int j=0;j<100;++j) CHECK(hipGraphLaunch(exec,stream));
                CHECK(hipEventRecord(stop,stream));CHECK(hipEventSynchronize(stop));
                float ms=0;CHECK(hipEventElapsedTime(&ms,start,stop));
                std::printf("%s K=%d T=%d splits=%d us=%.3f\n",prop.gcnArchName,K,T,S,ms*10);
                CHECK(hipEventDestroy(start));CHECK(hipEventDestroy(stop));
            }
            CHECK(hipGraphExecDestroy(exec));CHECK(hipGraphDestroy(graph));++cases;
        }
    }
    CHECK(hipStreamDestroy(stream));CHECK(hipFree(dx));CHECK(hipFree(da));CHECK(hipFree(dp));
    std::printf("PASS %s: %d split-WMMA cases, all partials and guards checked\n",prop.gcnArchName,cases);
    return 0;
}
