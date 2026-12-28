#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include "r2d_common.h"
#include "r2d_wmma.h"

namespace r2d_gfx12 {

typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
typedef short  v8s  __attribute__((ext_vector_type(8)));
typedef float  v8f  __attribute__((ext_vector_type(8)));

// Exact wave32 emulation of __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12 on gfx1030,
// built on r2d::mma (quad_perm + v_permlane16 + dpp8).
//
// gfx1201 wave32 layout:
//   A (v8bf): lane l holds row (l & 15), 8 bf16 elements of k-slice (hh = l >> 4)
//   B (v8bf): lane l holds col (l & 15), 8 bf16 elements of k-slice (hh = l >> 4)
//   D (v8f):  lane l holds col (l & 15), rows 8*hh + 0..7
//
// r2d::mma (gfx11/gfx1030 emulated) layout:
//   A (v16bf): lane l holds row (l & 15), all 16 k elements (replicated in both halves)
//   B (v16bf): lane l holds col (l & 15), all 16 k elements (replicated in both halves)
//   D (v8f):   lane l holds col (l & 15), rows 2*e + hh for e = 0..7
//
// Dot product is permutation-invariant over k as long as A and B apply the identical
// k-permutation (combining hh=0 as aw[0..3] and hh=1 as aw[4..7] for both A and B).

// Gather a gfx12 8-bf16 k-slice fragment into a full r2d::mma 16-bf16 fragment.
// Reusing a pre-gathered fragment across multiple MMAs avoids repeating 4x ds_bpermute.
__device__ __forceinline__ v16bf gather_k16_u4(r2d_u32x4 a4) {
    const int hh = (int)(threadIdx.x & 31) >> 4;
    uint32_t aw[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t ao = __shfl_xor(a4[i], 16, 32);
        aw[i]     = hh ? ao    : a4[i];
        aw[i + 4] = hh ? a4[i] : ao;
    }
    return r2d::mk<v16bf>(aw);
}

__device__ __forceinline__ v16bf gather_k16(v8bf a) {
    return gather_k16_u4(__builtin_bit_cast(r2d_u32x4, a));
}

__device__ __forceinline__ v16bf gather_k16(v8s a) {
    return gather_k16_u4(__builtin_bit_cast(r2d_u32x4, a));
}

// Convert an accumulator from native r2d::mma layout (row 2*e + hh) to gfx12 layout (row 8*hh + e).
__device__ __forceinline__ v8f r2d_to_gfx12(v8f d) {
    const int hh = (int)(threadIdx.x & 31) >> 4;
    v8f out;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float lo_me  = d[i];
        const float hi_me  = d[i + 4];
        const float lo_oth = __shfl_xor(lo_me, 16, 32);
        const float hi_oth = __shfl_xor(hi_me, 16, 32);
        out[2 * i]     = hh ? hi_oth : lo_me;
        out[2 * i + 1] = hh ? hi_me  : lo_oth;
    }
    return out;
}

// Raw MMA accumulating directly in native r2d::mma layout (zero output shuffles, zero extra adds).
__device__ __forceinline__ v8f wmma_bf16_raw(v16bf a16, v16bf b16, v8f c_r2d) {
    return r2d::mma(a16, b16, c_r2d);
}
__device__ __forceinline__ v8f wmma_bf16_raw(v8bf a, v16bf b16, v8f c_r2d) {
    return r2d::mma(gather_k16(a), b16, c_r2d);
}
__device__ __forceinline__ v8f wmma_bf16_raw(v8s a, v16bf b16, v8f c_r2d) {
    return r2d::mma(gather_k16(a), b16, c_r2d);
}
__device__ __forceinline__ v8f wmma_bf16_raw(v16bf a16, v8bf b, v8f c_r2d) {
    return r2d::mma(a16, gather_k16(b), c_r2d);
}
__device__ __forceinline__ v8f wmma_bf16_raw(v8bf a, v8bf b, v8f c_r2d) {
    return r2d::mma(gather_k16(a), gather_k16(b), c_r2d);
}
__device__ __forceinline__ v8f wmma_bf16_raw(v8s a, v8s b, v8f c_r2d) {
    return r2d::mma(gather_k16(a), gather_k16(b), c_r2d);
}

__device__ __forceinline__ v8f wmma_bf16_u4(r2d_u32x4 a4, r2d_u32x4 b4, v8f c) {
    const v8f z = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    const v8f d = r2d_to_gfx12(r2d::mma(gather_k16_u4(a4), gather_k16_u4(b4), z));
    return c + d;
}

__device__ __forceinline__ v8f wmma_bf16(v8bf a, v8bf b, v8f c) {
    return wmma_bf16_u4(__builtin_bit_cast(r2d_u32x4, a), __builtin_bit_cast(r2d_u32x4, b), c);
}

__device__ __forceinline__ v8f wmma_bf16(v8s a, v8s b, v8f c) {
    return wmma_bf16_u4(__builtin_bit_cast(r2d_u32x4, a), __builtin_bit_cast(r2d_u32x4, b), c);
}

} // namespace r2d_gfx12
