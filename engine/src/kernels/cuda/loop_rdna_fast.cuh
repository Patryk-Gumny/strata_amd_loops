// MIT, same license as Strata. Included inside loop_adapter.cu's anonymous namespace.
// gfx1100/gfx1151 Wave32 implementation. No allocations or library calls on launch path.
// A: row-major [rank,in], B: transposed [rank,out], FP32 partials and accumulation.
// A split-K partials: [token, rank, split]. B reduces them once per output block.
// TILE=2/4 prefill reuses each matrix load across multiple tokens.
#pragma once

template <bool H> __device__ __forceinline__ float rdna_weight(const void* ptr, size_t i) {
    if constexpr (H) return __half2float(static_cast<const __half*>(ptr)[i]);
    else return static_cast<const float*>(ptr)[i];
}

template <bool H, bool XH, bool CONCAT, int TILE, int THREADS, bool VEC = false, bool PAIR = false>
__global__ __launch_bounds__(THREADS) void rdna_a_kernel(
    const void* __restrict__ x, int x_ld, const float* __restrict__ x2,
    const void* __restrict__ a, float* __restrict__ tmp, int in_dim, int rank, int nt, int splits,
    const void* a2, float* tmp2) {
    const int r = blockIdx.x, t0 = blockIdx.y * TILE;
    int split = blockIdx.z;
    if constexpr (PAIR) { if (split >= splits) { split -= splits; a = a2; tmp = tmp2; } }
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    // Interleave chunks of THREADS lanes across splits for contiguous accesses.
    const int width = CONCAT ? in_dim / 2 : in_dim;
    const size_t ar = (size_t) r * in_dim;
    float acc[TILE] = {};
    if constexpr (VEC) {
        float acc2[TILE] = {};
        for (int k = 2 * (split * THREADS + tid); k < width; k += 2 * THREADS * splits) {
            const float2 w = __half22float2(reinterpret_cast<const __half2*>(a)[(ar+k)/2]);
            #pragma unroll
            for (int t = 0; t < TILE; ++t) {
                if (t0 + t >= nt) continue;
                const size_t ix = (size_t)(t0+t)*x_ld+k;
                float2 xv;
                if constexpr (XH) xv = __half22float2(reinterpret_cast<const __half2*>(x)[ix/2]);
                else xv = reinterpret_cast<const float2*>(x)[ix/2];
                acc[t] = fmaf(xv.x, w.x, acc[t]);
                acc2[t] = fmaf(xv.y, w.y, acc2[t]);
            }
        }
        #pragma unroll
        for (int t = 0; t < TILE; ++t) acc[t] += acc2[t];
    } else for (int k = split * THREADS + tid; k < width; k += THREADS * splits) {
        const float w = rdna_weight<H>(a, ar + k);
        float w2 = 0;
        if constexpr (CONCAT) w2 = rdna_weight<H>(a, ar + width + k);
        #pragma unroll
        for (int t = 0; t < TILE; ++t) {
            if (t0 + t < nt) {
                const size_t ix = (size_t) (t0 + t) * x_ld + k;
                acc[t] = fmaf(rdna_weight<XH>(x, ix), w, acc[t]);
                if constexpr (CONCAT) acc[t] = fmaf(x2[(size_t) (t0 + t) * width + k], w2, acc[t]);
            }
        }
    }
    __shared__ float partial[TILE][THREADS / 32];
    #pragma unroll
    for (int t = 0; t < TILE; ++t) {
        float sum = warp_sum_f(acc[t]);
        if (lane == 0) partial[t][wave] = sum;
    }
    __syncthreads();
    if (wave == 0) {
        #pragma unroll
        for (int t = 0; t < TILE; ++t) {
            float v = lane < THREADS / 32 ? partial[t][lane] : 0.0f;
            v = warp_sum_f(v);
            if (lane == 0 && t0 + t < nt) tmp[((size_t)(t0+t)*rank+r)*splits+split] = v;
        }
    }
}

// EP=0: LoRA residual add; EP=1: workspace entry; EP=2: cross-pass mixer.
// Shared FP32 rank vector also folds split-K, eliminating a separate reduction launch.
template <bool H, int EP, int TILE, int RANK, bool PAIR = false>
__global__ __launch_bounds__(128) void rdna_b_kernel(
    const float* __restrict__ tmp, const void* __restrict__ b, float* y, int y_ld,
    int out_dim, int rank, int nt, int splits, const float* base,
    const float* ns, const float* rms, const float* g1, const float* g2, int n_embd, int hc, const float* tmp2,
    const void* b2, float* y2, int y2_ld) {
    if constexpr (PAIR) if (blockIdx.z) { tmp = tmp2; b = b2; y = y2; y_ld = y2_ld; }
    const int t0 = blockIdx.y * TILE;
    const int tid = threadIdx.x;
    __shared__ float tr[TILE][128];
    for (int q = tid; q < TILE * rank; q += blockDim.x) {
        const int t = q / rank, r = q % rank;
        float v = 0.0f;
        if (t0 + t < nt) {
            const size_t off = ((size_t)(t0+t)*rank+r)*splits;
            for (int k = 0; k < splits; ++k) v += tmp[off+k];
        }
        tr[t][r] = v;
    }
    __syncthreads(); // even out-of-range output lanes must participate
    const int o = blockIdx.x * blockDim.x + tid;
    if (o >= out_dim) return;
    float acc[TILE] = {};
    // Rank 16 specialization allows compile-time unrolling. Rank 128 / other
    // shapes use a bounded unroll to avoid register pressure / code explosion.
    #pragma unroll 4
    for (int r = 0; r < (RANK ? RANK : rank); ++r) {
        const float w = rdna_weight<H>(b, (size_t)r*out_dim+o);
        #pragma unroll
        for (int t = 0; t < TILE; ++t) acc[t] = fmaf(tr[t][r], w, acc[t]);
    }
    #pragma unroll
    for (int t = 0; t < TILE; ++t) {
        if (t0+t >= nt) continue;
        const size_t i = (size_t)(t0+t)*y_ld+o;
        if constexpr (EP == 0) y[i] += acc[t];
        else if constexpr (EP == 1) {
            const float a = base[i];
            const float shat = ns[i] * rms[(size_t)(t0+t)*hc + o/n_embd];
            y[i] = a + g1[o]*(shat-a) + g2[o]*acc[t];
        } else {
            const float v = base[i];
            y[i] = v + g2[o]*v + g1[o]*acc[t];
        }
    }
}

template <bool H, bool XH, int EP, int TILE, int THREADS>
void rdna_launch(const LoopLoraPair& p, const void* x, int x_ld, const float* x2,
                 float* tmp, float* y, int y_ld, int nt, int splits, cudaStream_t cs,
                 const float* base, const float* ns, const float* rms, const float* g1,
                 const float* g2, int n_embd, int hc) {
    const unsigned tiles = (nt+TILE-1)/TILE;
    // Only aligned, even-width ordinary LoRAs use paired loads; entry CONCAT stays scalar.
    if constexpr (H && EP == 0) {
        if (p.vector_a && !(p.in_dim & 1) && !(x_ld & 1) &&
            reinterpret_cast<uintptr_t>(p.packed_a) % 4 == 0 &&
            reinterpret_cast<uintptr_t>(x) % (XH ? 4 : 8) == 0) {
            rdna_a_kernel<H,XH,false,TILE,THREADS,true><<<dim3(p.rank,tiles,splits),THREADS,0,cs>>>(
                x,x_ld,x2,p.packed_a,tmp,p.in_dim,p.rank,nt,splits,nullptr,nullptr);
        } else rdna_a_kernel<H,XH,false,TILE,THREADS><<<dim3(p.rank,tiles,splits),THREADS,0,cs>>>(
                x,x_ld,x2,p.packed_a,tmp,p.in_dim,p.rank,nt,splits,nullptr,nullptr);
    } else rdna_a_kernel<H, XH, EP == 1, TILE, THREADS><<<dim3(p.rank,tiles,splits), THREADS, 0, cs>>>(
        x,x_ld,x2,p.packed_a,tmp,p.in_dim,p.rank,nt,splits,nullptr,nullptr);
    const dim3 grid((p.out_dim+127)/128,tiles);
    if (p.rank == 16)
        rdna_b_kernel<H,EP,TILE,16><<<grid,128,0,cs>>>(tmp,p.packed_b,y,y_ld,p.out_dim,p.rank,nt,splits,base,ns,rms,g1,g2,n_embd,hc,nullptr,nullptr,nullptr,0);
    else
        rdna_b_kernel<H,EP,TILE,0><<<grid,128,0,cs>>>(tmp,p.packed_b,y,y_ld,p.out_dim,p.rank,nt,splits,base,ns,rms,g1,g2,n_embd,hc,nullptr,nullptr,nullptr,0);
}

template <bool H, bool XH, int EP>
void rdna_dispatch(const LoopLoraPair& p, const void* x, int x_ld, const float* x2,
                   float* tmp, float* y, int y_ld, int nt, int decode_splits, int tile, cudaStream_t cs,
                   const float* base, const float* ns, const float* rms, const float* g1,
                   const float* g2, int n_embd, int hc) {
    // At most 4*8*128 floats in split decode; prefill uses <=256*128.
    // Large ranks already provide parallel blocks; avoid gratuitous splitting.
    if (nt <= 4) {
        int splits = p.rank >= 64 ? 1 : decode_splits;
        const int width = EP == 1 ? p.in_dim/2 : p.in_dim;
        while (splits > 1 && width < splits*128) splits /= 2;
        rdna_launch<H,XH,EP,1,64>(p,x,x_ld,x2,tmp,y,y_ld,nt,splits,cs,base,ns,rms,g1,g2,n_embd,hc);
    } else if (tile == 8) {
        rdna_launch<H,XH,EP,8,128>(p,x,x_ld,x2,tmp,y,y_ld,nt,1,cs,base,ns,rms,g1,g2,n_embd,hc);
    } else if (tile == 4) {
        rdna_launch<H,XH,EP,4,128>(p,x,x_ld,x2,tmp,y,y_ld,nt,1,cs,base,ns,rms,g1,g2,n_embd,hc);
    } else if (tile == 2) {
        rdna_launch<H,XH,EP,2,128>(p,x,x_ld,x2,tmp,y,y_ld,nt,1,cs,base,ns,rms,g1,g2,n_embd,hc);
    } else {
        rdna_launch<H,XH,EP,1,128>(p,x,x_ld,x2,tmp,y,y_ld,nt,1,cs,base,ns,rms,g1,g2,n_embd,hc);
    }
}

template <bool XH, int EP>
void rdna_project(const LoopLoraPair& p, const void* x, int x_ld, const float* x2,
                  float* tmp, float* y, int y_ld, int nt, int splits, int tile, cudaStream_t cs,
                  const float* base = nullptr, const float* ns = nullptr, const float* rms = nullptr,
                  const float* g1 = nullptr, const float* g2 = nullptr, int n_embd = 0, int hc = 0) {
    if (p.packed_half) rdna_dispatch<true,XH,EP>(p,x,x_ld,x2,tmp,y,y_ld,nt,splits,tile,cs,base,ns,rms,g1,g2,n_embd,hc);
    else rdna_dispatch<false,XH,EP>(p,x,x_ld,x2,tmp,y,y_ld,nt,splits,tile,cs,base,ns,rms,g1,g2,n_embd,hc);
}

#if !defined(STRATA_HIP_GFX906)
__global__ void rdna_f32_to_f16(const float* x, int ld, uint16_t* dst, int width, int nt) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)width * nt)
        reinterpret_cast<__half*>(dst)[i] = __float2half_rn(x[(i / width) * ld + i % width]);
}

// A uses native Wave32 WMMA with FP32 accumulators; B consumes FP32 rank values
// in the existing epilogue, so there is no intermediate FP16 rounding of A's output.
template<bool XH>
bool rdna_wmma_a(const LoopLoraPair& p, const void* x, int x_ld, float* tmp,
                 float* y, int y_ld, int nt, LoopAdapterStore& st, bool shared, cudaStream_t cs) {
    if (!p.packed_half || p.rank != 16 || st.wmma_min_rows == 0 || nt < st.wmma_min_rows ||
        (p.in_dim % 16) || x_ld < p.in_dim || y_ld < p.out_dim ||
        reinterpret_cast<uintptr_t>(p.packed_a) % 16 != 0) return false;
    const uint16_t* xh = nullptr;
    int ld = x_ld;
    if constexpr (XH) {
        if ((x_ld % 8) || reinterpret_cast<uintptr_t>(x) % 16 != 0) return false;
        xh = static_cast<const uint16_t*>(x);
    } else {
        // FP32 conversion is explicitly requested, never implicit. Shared expert
        // side streams retain the ordinary kernel; the staging buffer is main-stream only.
        if (!st.wmma_f32 || shared || !st.d_wmma_x || p.in_dim > st.wmma_x_width) return false;
        const size_t n = (size_t)nt * p.in_dim;
        rdna_f32_to_f16<<<(unsigned)((n+255)/256),256,0,cs>>>(static_cast<const float*>(x),x_ld,st.d_wmma_x,p.in_dim,nt);
        xh = st.d_wmma_x; ld = p.in_dim;
    }
    int splits = st.wmma_splits;
    while (splits > 1 && (p.in_dim / 16 < splits ||
           (size_t)nt * p.rank * splits > (size_t)kChunkTok * kMaxRank)) splits /= 2;
    // Wide K and narrow N underfill the generic GEMM (one wave per M tile).
    // Increase the number of independent waves; B folds the partials in FP32.
    if (splits > 1 && !loop_rdna::launch_wmma_a_split(xh, ld,
        static_cast<const uint16_t*>(p.packed_a), tmp, nt, p.in_dim, splits, cs)) splits = 1;
    if (splits == 1 && !hip_unsloth::hip_unsloth_wmma_gemm_f16(xh, ld,
        static_cast<const uint16_t*>(p.packed_a), p.in_dim, tmp, nt, p.rank,
        p.in_dim, p.rank, 0.0f, cs)) return false;
    const dim3 grid((p.out_dim+127)/128,(nt+1)/2);
    rdna_b_kernel<true,0,2,16><<<grid,128,0,cs>>>(tmp,p.packed_b,y,y_ld,p.out_dim,p.rank,nt,splits,
                                                    nullptr,nullptr,nullptr,nullptr,nullptr,0,0,nullptr,nullptr,nullptr,0);
    return true;
}
#endif

// A pair is a single same-input dispatch, NOT a sharing of recurrent state.
// Rank-16 compatible projections use separate scratch regions in the existing
// 256*128 buffer. Each block keeps the scalar kernel's arithmetic order.
template<bool H, int TILE, int THREADS>
void rdna_pair_launch(const LoopLoraPair& a, const LoopLoraPair& b, const float* x, int x_ld,
                      float* y1, int ld1, float* y2, int ld2, float* tmp, int nt, int splits,
                      cudaStream_t cs) {
    float* second = tmp + (size_t)kChunkTok*kMaxRank/2;
    const unsigned tiles = (nt+TILE-1)/TILE;
    const dim3 ga(a.rank,tiles,2*splits), gb((a.out_dim+127)/128,tiles,2);
    if constexpr (H) {
        if (a.vector_a && b.vector_a && !(a.in_dim&1) && !(x_ld&1) &&
            reinterpret_cast<uintptr_t>(x)%8 == 0 && reinterpret_cast<uintptr_t>(a.packed_a)%4 == 0 &&
            reinterpret_cast<uintptr_t>(b.packed_a)%4 == 0)
            rdna_a_kernel<H,false,false,TILE,THREADS,true,true><<<ga,THREADS,0,cs>>>(x,x_ld,nullptr,a.packed_a,tmp,a.in_dim,a.rank,nt,splits,b.packed_a,second);
        else rdna_a_kernel<H,false,false,TILE,THREADS,false,true><<<ga,THREADS,0,cs>>>(x,x_ld,nullptr,a.packed_a,tmp,a.in_dim,a.rank,nt,splits,b.packed_a,second);
    } else rdna_a_kernel<H,false,false,TILE,THREADS,false,true><<<ga,THREADS,0,cs>>>(x,x_ld,nullptr,a.packed_a,tmp,a.in_dim,a.rank,nt,splits,b.packed_a,second);
    rdna_b_kernel<H,0,TILE,16,true><<<gb,128,0,cs>>>(tmp,a.packed_b,y1,ld1,a.out_dim,a.rank,nt,splits,
                  nullptr,nullptr,nullptr,nullptr,nullptr,0,0,second,b.packed_b,y2,ld2);
}
template<bool H>
void rdna_pair_dispatch(const LoopLoraPair& a,const LoopLoraPair& b,const float* x,int x_ld,
                        float* y1,int ld1,float* y2,int ld2,float* tmp,int nt,int splits,int tile,cudaStream_t cs) {
    if (nt <= 4) {
        while (splits > 1 && a.in_dim < splits*128) splits /= 2;
        rdna_pair_launch<H,1,64>(a,b,x,x_ld,y1,ld1,y2,ld2,tmp,nt,splits,cs);
    } else if (tile == 8) rdna_pair_launch<H,8,128>(a,b,x,x_ld,y1,ld1,y2,ld2,tmp,nt,1,cs);
    else if (tile == 4) rdna_pair_launch<H,4,128>(a,b,x,x_ld,y1,ld1,y2,ld2,tmp,nt,1,cs);
    else if (tile == 2) rdna_pair_launch<H,2,128>(a,b,x,x_ld,y1,ld1,y2,ld2,tmp,nt,1,cs);
    else rdna_pair_launch<H,1,128>(a,b,x,x_ld,y1,ld1,y2,ld2,tmp,nt,1,cs);
}
