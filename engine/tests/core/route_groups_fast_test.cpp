// CPU-only differential and optional microbenchmark for the decode routing fast path.
#include "strata/core/route_groups_fast.hpp"
#include <array>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>
using strata::core::RouteGroupsFast;
struct Result {
    int groups = 0;
    int entries = 0;
    std::array<int,257> start{};
    std::array<int,256> expert{}, dst{};
    bool operator==(const Result& r) const {
        return groups == r.groups && entries == r.entries && start == r.start && expert == r.expert && dst == r.dst;
    }
};
static Result legacy(const int32_t* ids, int n) {
    int first[256], distinct[256], nd=0;
    Result r;
    for(int i=0;i<n;++i){
        first[i]=i;
        for(int j=0;j<i;++j) if(ids[j]==ids[i]) { first[i]=first[j]; break; }
        if(first[i]==i) distinct[nd++]=i;
    }
    for(int q=0;q<nd;++q){
        const int i0=distinct[q];
        r.expert[q]=ids[i0]; r.start[q]=r.entries;
        for(int i=i0;i<n;++i) if(first[i]==i0) r.dst[r.entries++]=i;
    }
    r.groups=nd; r.start[nd]=r.entries;
    return r;
}
static Result fast(const int32_t* ids,int n,int ne) {
    RouteGroupsFast<256> g;
    if(!g.build(ids,n,ne)) return legacy(ids,n);
    Result r;
    for(int q=0;q<g.groups;++q){
        int i0=g.head[q]; r.expert[q]=ids[i0]; r.start[q]=r.entries;
        g.visit(i0,[&](int i){r.dst[r.entries++]=i;});
        if(r.entries-r.start[q]!=g.count[q]) {r.groups=-1;return r;}
    }
    r.groups=g.groups; r.start[g.groups]=r.entries;
    return r;
}
static int checks=0;
#define CHECK(x) do { ++checks; if(!(x)) {std::fprintf(stderr,"FAIL %d: %s\n",__LINE__,#x); return 1;} } while(0)
int main(int argc,char** argv){
    using namespace strata::core;
    CHECK(host_route_feature_enabled(nullptr, "1")); CHECK(!host_route_feature_enabled("0", "1")); CHECK(host_route_feature_enabled("1", "0")); CHECK(!host_route_feature_enabled("bad", "1"));
    CHECK(!host_route_fast_enabled(nullptr)); CHECK(!host_route_fast_enabled("0")); CHECK(!host_route_fast_enabled("10")); CHECK(host_route_fast_enabled("1"));
    std::mt19937 rng(309981u);
    for(int ne:{1,8,64,512,1024,1025}) for(int n:{0,1,10,19,20,30,40,80,128,160,256}){
        for(int rep=0;rep<100;++rep){
            int32_t ids[256];
            for(int i=0;i<n;++i) ids[i]=(int32_t)(rng()%ne);
            CHECK(fast(ids,n,ne)==legacy(ids,n));
            if(n){ids[n/2]=-1;CHECK(fast(ids,n,ne)==legacy(ids,n));ids[n/2]=ne;CHECK(fast(ids,n,ne)==legacy(ids,n));}
        }
    }
    for(int k:{1,10,16,32}) for(int rep=0;rep<500;++rep){
        int32_t kind[32]; bool expected=false;
        for(int i=0;i<k;++i){kind[i]=(int)(rng()%5)-2;expected|=kind[i]==-1;}
        CHECK(route_token_needs_cpu(kind,k)==expected);
    }
    for (int ne : {1, 8, 512, 1024, 1025}) for (int n : {0, 10, 64, 256}) {
        for (int rep = 0; rep < 100; ++rep) {
            int32_t ids[256], kind[256];
            std::vector<int64_t> expected, got;
            for (int i = 0; i < n; ++i) {
                ids[i] = static_cast<int>(rng() % (ne + 2)) - 1;
                kind[i] = static_cast<int>(rng() % 5) - 2;
                if (kind[i] == -1 && ids[i] >= 0 && ids[i] < ne &&
                    std::find(expected.begin(), expected.end(), ids[i]) == expected.end())
                    expected.push_back(ids[i]);
            }
            CpuMissIndex<> idx;
            const bool ok = idx.build(ids, kind, n, ne, got);
            CHECK(ok == (ne <= 1024));
            if (ok) {
                CHECK(got == expected);
                for (int e = 0; e < ne; ++e) {
                    const auto it = std::find(expected.begin(), expected.end(), e);
                    CHECK(idx.index[e] == (it == expected.end() ? -1 : it - expected.begin()));
                }
            } else CHECK(got.empty());
        }
    }
    std::printf("route_groups_fast_test: %d checks passed\n",checks);
    if(argc>1){
        // Binary routing trace: one group per consecutive physical layer visit.
        std::FILE* f=std::fopen(argv[1],"rb"); if(!f) return 2;
        std::vector<std::vector<int32_t>> windows; int32_t last=-1, header[2];
        while(std::fread(header,sizeof(int32_t),2,f)==2){
            if(header[0]<0 || header[0]>=48 || header[1]<=0 || header[1]>256){std::fclose(f);return 2;}
            if(last!=header[0]) {windows.emplace_back(); last=header[0];}
            auto& w=windows.back(); const size_t off=w.size(); w.resize(off+header[1]);
            if(w.size()>256 || std::fread(w.data()+off,4,header[1],f)!=(size_t)header[1] || std::fseek(f,4L*header[1],SEEK_CUR)){std::fclose(f);return 2;}
        }
        std::fclose(f); if(windows.empty())return 2;
        size_t eligible=0;
        for(auto& w:windows){CHECK(fast(w.data(),(int)w.size(),512)==legacy(w.data(),(int)w.size()));eligible+=w.size()>=20;}
        std::printf("Trace layer visits %zu, fast eligible %zu\n",windows.size(),eligible);
        uint64_t sums[2]{}; double best[2]={1e99,1e99};
        for(int trial=0;trial<5;++trial) for(int order=0;order<2;++order){
            const int mode=(trial+order)%2;
            auto t0=std::chrono::steady_clock::now(); uint64_t sum=0;
            for(int rep=0;rep<500;++rep) for(const auto& w:windows){
                Result r=mode?fast(w.data(),(int)w.size(),512):legacy(w.data(),(int)w.size());
                // Consume the actual group plan, not just its count.
                for(int q=0;q<r.groups;++q)sum+=(uint64_t)(r.expert[q]+1)*(r.start[q]+1);
                for(int i=0;i<r.entries;++i)sum+=(uint64_t)(r.dst[i]+1)*(i+1);
            }
            const double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count()/(500.0*windows.size());
            if(us<best[mode]) best[mode]=us;
            sums[mode]=sum;
        }
        CHECK(sums[0]==sums[1]);
        std::printf("Legacy %.3f us/visit; fast %.3f us/visit; speedup %.3fx (best of five; grouping microbenchmark only)\n",best[0],best[1],best[0]/best[1]);
    }
    return 0;
}
