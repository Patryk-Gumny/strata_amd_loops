// MIT, same license as Strata. Narrow rank-16 LoRA A, wave32 WMMA split-K.
// A and X are row-major FP16, partials are FP32 [token,rank,split].
#pragma once
#include "strata/kernels/hip_unsloth_wmma.hpp"
#if defined(__HIPCC__)
namespace strata::kernels::loop_rdna {
inline constexpr int kRank = 16;
inline constexpr int kMaxSplits = 8;

// One wave per 16 tokens, one rank tile, one contiguous K interval. The
// producer uses the existing B epilogue's interleaved split layout, so the
// split reduction doesn't need a separate kernel or device allocation.
static __global__ __launch_bounds__(32) void wmma_a_split_kernel(
    const uint16_t* x, int ld, const uint16_t* a, float* partial,
    int nt, int width, int splits) {
#if STRATA_HIP_UNSLOTH_HAS_WMMA
    using namespace hip_unsloth;
    using Traits = WmmaWave32<_Float16>;
    const int lane = threadIdx.x;
    const int lo = lane & 15, hi = lane >> 4;
    const int t0 = 16 * blockIdx.x, split = blockIdx.y;
    const int t = t0 + lo;
    const int tiles = width / 16;
    const int begin = (tiles * split / splits) * 16;
    const int end = (tiles * (split + 1) / splits) * 16;
    const auto* xh = reinterpret_cast<const _Float16*>(x);
    const auto* ah = reinterpret_cast<const _Float16*>(a);
    f32x8_t acc = {0,0,0,0,0,0,0,0};
    const int sub = wmma_k_offset(hi);
    for (int k = begin; k < end; k += 16) {
        const auto af = t < nt ? Traits::load_frag(xh + (size_t)t * ld + k + sub) : Traits::zero_frag();
        const auto bf = Traits::load_frag(ah + (size_t)lo * width + k + sub);
        acc = Traits::mma(af, bf, acc);
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = t0 + wmma_d_row(i, hi);
        if (row < nt) partial[((size_t)row * kRank + lo) * splits + split] = acc[i];
    }
#else
    (void)x; (void)ld; (void)a; (void)partial; (void)nt; (void)width; (void)splits;
#endif
}

// Callers select only gfx1100 / gfx1151 before graph capture. The default
// split=1 uses the existing GEMM dispatch in the adapter; this is the opt-in
// narrow-N candidate. All loads are 16-byte aligned; the last M tile is masked.
inline bool launch_wmma_a_split(const uint16_t* x, int ld, const uint16_t* a,
                                float* partial, int nt, int width, int splits,
                                hipStream_t stream) {
    if (!x || !a || !partial || nt <= 0 || width <= 0 || width % 16 ||
        ld < width || ld % 8 || ((uintptr_t)x & 15) || ((uintptr_t)a & 15) ||
        (splits != 2 && splits != 4 && splits != 8) || width / 16 < splits) return false;
    wmma_a_split_kernel<<<dim3((nt + 15) / 16, splits),32,0,stream>>>(x,ld,a,partial,nt,width,splits);
    return hipGetLastError() == hipSuccess;
}
} // namespace strata::kernels::loop_rdna
#endif
