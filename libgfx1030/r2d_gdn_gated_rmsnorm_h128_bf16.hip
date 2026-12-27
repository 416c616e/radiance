/* Derived from libr4d/r4d_gdn_gated_rmsnorm_h128_bf16.hip by the libr2d rename transform (2026-10-26),
 * then ported to gfx1151; see libr2d/README.md. */
// r2d_gdn_gated_rmsnorm_h128_bf16.hip -- the gated RMS norm a gated-delta-net layer applies to its own
// output before the output projection:
//
//     out[r][d] = x[r][d] . rsqrt(mean_d(x[r][:]^2) + eps) . w[d] . act(z[r][d])
//
// one row per (token, head), 128 wide. Replaces FLA's `rmsnorm_fn` (mamba/ops/layernorm_gated).
//
// A separate kernel because the chunked scan's workgroup owns only 64 of a row's 128 v channels
// (BV=64; 128 would leave 24 workgroups on 64 CUs). The decode recurrent update owns whole rows and
// fuses this into its epilogue (r2d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip).
//
// One wave per row, four channels per lane: a barrier-free five-shuffle reduction, and one 8-byte
// access per lane for each load and the store.
#include <hip/hip_runtime.h>
#include "r2d.h"
#include "r2d_gdn_args.h"
#include "r2d_common.h"   // r2d_wave_sum, r2d_wave_max, bf16_to_f32 / f32_to_bf16
#include "r2d_fwht.h"     // r2d_fwht_wave<128>

#define GN_D    128             // channels per row
#define GN_DPL    4             // channels per lane
#define GN_NW     8             // rows in flight per workgroup

__device__ __forceinline__ float gn_act(float z, int kind) {
  const float s = 1.0f / (1.0f + __expf(-z));
  return kind ? s : z * s;      // 1 = sigmoid, 0 = silu / swish
}

template <int ACT>
__global__ __launch_bounds__(GN_NW * 32)
void r2d_gdn_gated_rmsnorm_kernel(const unsigned short* __restrict__ x,
                                  const unsigned short* __restrict__ z,
                                  const float* __restrict__ w,
                                  unsigned short* __restrict__ o,
                                  long rows, long xrow, long zrow, long orow,
                                  long zheads, long ztok, float eps)
{
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const long r = (long)blockIdx.x * GN_NW + warp;
  if (r >= rows) return;
  const int d0 = lane * GN_DPL;
  // The gate may be a column view of a fused [q|k|v|z] projection: within a token the `zheads`
  // gate rows are `zrow` apart and the next token is `ztok` away. zheads <= 0 is the flat case.
  const long zoff = zheads > 0 ? (r / zheads) * ztok + (r % zheads) * zrow : r * zrow;

  const ushort4 xv = *(const ushort4*)(x + r * xrow + d0);
  float v[GN_DPL] = {bf16_to_f32(xv.x), bf16_to_f32(xv.y), bf16_to_f32(xv.z),
                     bf16_to_f32(xv.w)};

  float ss = 0.0f;
#pragma unroll
  for (int c = 0; c < GN_DPL; ++c) ss += v[c] * v[c];
  ss = r2d_wave_sum(ss);
  const float scale = __frsqrt_rn(ss * (1.0f / GN_D) + eps);

  const ushort4 zv = *(const ushort4*)(z + zoff + d0);
  const float zz[GN_DPL] = {bf16_to_f32(zv.x), bf16_to_f32(zv.y), bf16_to_f32(zv.z),
                            bf16_to_f32(zv.w)};
  const float4 ww = *(const float4*)(w + d0);
  const float wv[GN_DPL] = {ww.x, ww.y, ww.z, ww.w};

  unsigned short out[GN_DPL];
#pragma unroll
  for (int c = 0; c < GN_DPL; ++c)
    out[c] = f32_to_bf16(v[c] * scale * wv[c] * gn_act(zz[c], ACT));
  *(ushort4*)(o + r * orow + d0) = make_ushort4(out[0], out[1], out[2], out[3]);
}

extern "C" int r2d_gdn_gated_rmsnorm_h128_bf16(const void* x, const void* z, const void* w,
                                               void* o, long rows, long xrow, long zrow,
                                               long orow, long zheads, long ztok, int width,
                                               float eps, int act, void* stream)
{
  if (width != GN_D) return -1;
  dim3 grid((unsigned)((rows + GN_NW - 1) / GN_NW)), blk(GN_NW * 32);
  if (act)
    hipLaunchKernelGGL((r2d_gdn_gated_rmsnorm_kernel<1>), grid, blk, 0, (hipStream_t)stream,
                       (const unsigned short*)x, (const unsigned short*)z, (const float*)w,
                       (unsigned short*)o, rows, xrow, zrow, orow, zheads, ztok, eps);
  else
    hipLaunchKernelGGL((r2d_gdn_gated_rmsnorm_kernel<0>), grid, blk, 0, (hipStream_t)stream,
                       (const unsigned short*)x, (const unsigned short*)z, (const float*)w,
                       (unsigned short*)o, rows, xrow, zrow, orow, zheads, ztok, eps);
  return (int)hipGetLastError();
}

// ============================================================== the plugin ABI entry points
// Shared operand helpers: r2d_gdn_args.h.
/* ------------------------------------------------------------------ gated rms norm */

enum { GN_X = 0, GN_Z, GN_W, GN_O };

extern "C" int r2d_rad_gdn_gated_rmsnorm(const RadArgs* a, RadStream s) {
    const RadTensor* x = r2d_opt(a, GN_X);
    const RadTensor* z = r2d_opt(a, GN_Z);
    const RadTensor* w = r2d_opt(a, GN_W);
    const RadTensor* o = r2d_opt(a, GN_O);
    /* bf16 x, z, out; fp32 weight. */
    R2D_DT(x, RAD_BF16); R2D_DT(z, RAD_BF16); R2D_DT(o, RAD_BF16); R2D_DT(w, RAD_F32);
    if (!x || !z || !w || !o) return R2D_NO(RAD_E_INVAL);
    if (x->rank < 2 || z->rank < 2 || o->rank < 2) return R2D_NO(RAD_E_SHAPE);

    if (!r2d_contig(w)) return R2D_NO(RAD_E_STRIDE);

    /* One row is one (token, head). x and out are [tokens, heads, channels] (rank 3, as the chunk
     * scan requires) while the gate may be the flat [tokens, heads*channels] projection. So the
     * width comes from `channels` (or x's last axis), the row count from x, and each operand's
     * pitch between consecutive (token, head) rows is read per its shape. */
    const long long width = r2d_geti_or(a, "channels", x->shape[x->rank - 1]);
    if (width <= 0 || r2d_numel(x) % width) return R2D_NO(RAD_E_SHAPE);
    const long long rows = r2d_numel(x) / width;
    if (r2d_numel(z) < rows * width || r2d_numel(o) < rows * width) return R2D_NO(RAD_E_SHAPE);

    const long long xrow = gn_row_pitch(x, width);
    const long long orow = gn_row_pitch(o, width);
    if (xrow < 0 || orow < 0) return R2D_NO(RAD_E_STRIDE);

    /* The gate may also be a column slice of a wider [q|k|v|z] row (fp8 delta net): heads are
     * `width` apart within a token and tokens are the slice's stride apart, so the kernel also
     * takes the head count. zheads stays 0 for the flat layouts. */
    long long zrow = gn_row_pitch(z, width), zheads = 0, ztok = 0;
    if (zrow < 0 && z->rank == 2 && z->stride[1] == 1 && z->shape[1] % width == 0) {
        zheads = z->shape[1] / width;
        ztok   = z->stride[0];
        zrow   = width;
        /* The gate's head count must divide the row count and match x's head axis if it has one;
         * a mismatch would silently interleave rows. */
        if (zheads <= 0 || rows % zheads) return R2D_NO(RAD_E_SHAPE);
        if (x->rank >= 3 && x->shape[x->rank - 2] != zheads) return R2D_NO(RAD_E_SHAPE);
    }
    if (zrow < 0) return R2D_NO(RAD_E_STRIDE);

    const float eps = (float)r2d_getf(a, "eps", 1e-6);
    /* "silu" (0) or "sigmoid" (1). */
    const int   act = r2d_act_code(a, "act", nullptr, -1);
    if (act != 0 && act != 1) return R2D_NO(RAD_E_INVAL);

    return R2D_RAW(r2d_gdn_gated_rmsnorm_h128_bf16(x->data, z->data, w->data, o->data,
                                                   (long)rows, (long)xrow, (long)zrow,
                                                   (long)orow, (long)zheads, (long)ztok,
                                                   (int)width, eps, act, s));
}

/* ------------------------------------------------------------------ fused gated rms norm + fwht128 + i8g quant */
template <int ACT>
__global__ __launch_bounds__(GN_NW * 32)
void r2d_gdn_gated_rmsnorm_had_quant_i8g_kernel(const unsigned short* __restrict__ x,
                                                const unsigned short* __restrict__ z,
                                                const float* __restrict__ w,
                                                uint8_t* __restrict__ q,
                                                float* __restrict__ sc_out,
                                                long rows, long xrow, long zrow,
                                                long zheads, long ztok,
                                                long qrow, long qheads, long qtok,
                                                long s_tok_stride, float eps)
{
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const uint32_t r = blockIdx.x * GN_NW + warp;
  if (r >= (uint32_t)rows) return;
  const int d0 = lane * GN_DPL;
  uint32_t ztok_i = 0, zh_i = 0;
  if (zheads > 0) {
    ztok_i = r / (uint32_t)zheads;
    zh_i   = r - ztok_i * (uint32_t)zheads;
  }
  const size_t zoff = zheads > 0 ? (size_t)ztok_i * ztok + (size_t)zh_i * zrow : (size_t)r * zrow;

  const ushort4 xv = *(const ushort4*)(x + (size_t)r * xrow + d0);
  float v[GN_DPL] = {bf16_to_f32(xv.x), bf16_to_f32(xv.y), bf16_to_f32(xv.z),
                     bf16_to_f32(xv.w)};

  float ss = 0.0f;
#pragma unroll
  for (int c = 0; c < GN_DPL; ++c) ss += v[c] * v[c];
  ss = r2d_wave_sum(ss);
  const float scale = __frsqrt_rn(ss * (1.0f / GN_D) + eps);

  const ushort4 zv = *(const ushort4*)(z + zoff + d0);
  const float zz[GN_DPL] = {bf16_to_f32(zv.x), bf16_to_f32(zv.y), bf16_to_f32(zv.z),
                            bf16_to_f32(zv.w)};
  const float4 ww = *(const float4*)(w + d0);
  const float wv[GN_DPL] = {ww.x, ww.y, ww.z, ww.w};

  /* Exact bf16 rounding in registers before FWHT-128 matches unfused gnorm -> had_quant_act_i8g. */
  float rv[GN_DPL];
#pragma unroll
  for (int c = 0; c < GN_DPL; ++c) {
    const unsigned short h = f32_to_bf16(v[c] * scale * wv[c] * gn_act(zz[c], ACT));
    rv[c] = bf16_to_f32(h);
  }
  r2d_fwht_wave<GN_D>(rv, lane);
  float m = fmaxf(fmaxf(fabsf(rv[0]), fabsf(rv[1])), fmaxf(fabsf(rv[2]), fabsf(rv[3])));
  m = r2d_wave_max(m);
  const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
  size_t qoff, soff;
  if (qheads > 0) {
    const bool same_h = (qheads == zheads);
    const uint32_t qtok_i = same_h ? ztok_i : (r / (uint32_t)qheads);
    const uint32_t qh_i   = same_h ? zh_i   : (r - qtok_i * (uint32_t)qheads);
    qoff = (size_t)qtok_i * qtok + (size_t)qh_i * qrow;
    soff = (size_t)qtok_i * s_tok_stride + (size_t)qh_i;
  } else {
    qoff = (size_t)r * qrow;
    soff = (size_t)r;
  }
  if (lane == 0) sc_out[soff] = sc;
  const float inv = 1.0f / sc;
  uint32_t b = 0;
#pragma unroll
  for (int c = 0; c < GN_DPL; ++c) {
    const int qc = (int)rintf(fminf(fmaxf(rv[c] * inv, -127.0f), 127.0f));
    b |= ((uint32_t)qc & 0xFFu) << (8 * c);
  }
  *(uint32_t*)(q + qoff + d0) = b;
}

extern "C" int r2d_rad_gdn_gated_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s) {
    const RadTensor* x  = r2d_opt(a, 0);
    const RadTensor* z  = r2d_opt(a, 1);
    const RadTensor* w  = r2d_opt(a, 2);
    const RadTensor* q  = r2d_opt(a, 3);
    const RadTensor* sc = r2d_opt(a, 4);
    R2D_DT(x, RAD_BF16); R2D_DT(z, RAD_BF16); R2D_DT(w, RAD_F32);
    R2D_DT(q, RAD_I8);   R2D_DT(sc, RAD_F32);
    if (!x || !z || !w || !q || !sc) return R2D_NO(RAD_E_INVAL);
    if (x->rank < 2 || z->rank < 2 || q->rank < 2) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_contig(w)) return R2D_NO(RAD_E_STRIDE);

    const long long width = r2d_geti_or(a, "channels", x->shape[x->rank - 1]);
    const long long group = r2d_geti_or(a, "group", GN_D);
    if (width != GN_D || group != GN_D) return R2D_NO(RAD_E_SHAPE);
    if (r2d_numel(x) % width) return R2D_NO(RAD_E_SHAPE);
    const long long rows = r2d_numel(x) / width;
    if (r2d_numel(z) < rows * width || r2d_numel(q) < rows * width || r2d_numel(sc) < rows)
        return R2D_NO(RAD_E_SHAPE);

    const long long xrow = gn_row_pitch(x, width);
    if (xrow < 0) return R2D_NO(RAD_E_STRIDE);

    long long zrow = gn_row_pitch(z, width), zheads = 0, ztok = 0;
    if (zrow < 0 && z->rank == 2 && z->stride[1] == 1 && z->shape[1] % width == 0) {
        zheads = z->shape[1] / width;
        ztok   = z->stride[0];
        zrow   = width;
        if (zheads <= 0 || rows % zheads) return R2D_NO(RAD_E_SHAPE);
        if (x->rank >= 3 && x->shape[x->rank - 2] != zheads) return R2D_NO(RAD_E_SHAPE);
    }
    if (zrow < 0) return R2D_NO(RAD_E_STRIDE);

    long long qrow = gn_row_pitch(q, width), qheads = 0, qtok = 0, s_tok_stride = 1;
    if (q->rank == 2 && q->stride[1] == 1 && q->shape[1] % width == 0) {
        qheads = q->shape[1] / width;
        qtok   = q->stride[0];
        qrow   = width;
        if (qheads <= 0 || rows % qheads) return R2D_NO(RAD_E_SHAPE);
        s_tok_stride = (sc->rank >= 2) ? sc->stride[0] : qheads;
    } else if (qrow < 0) {
        return R2D_NO(RAD_E_STRIDE);
    }

    const float eps = (float)r2d_getf(a, "eps", 1e-6);
    const int   act = r2d_act_code(a, "act", nullptr, -1);
    if (act != 0 && act != 1) return R2D_NO(RAD_E_INVAL);

    dim3 grid((unsigned)((rows + GN_NW - 1) / GN_NW)), blk(GN_NW * 32);
    if (act)
        hipLaunchKernelGGL((r2d_gdn_gated_rmsnorm_had_quant_i8g_kernel<1>), grid, blk, 0,
                           (hipStream_t)s, (const unsigned short*)x->data,
                           (const unsigned short*)z->data, (const float*)w->data,
                           (uint8_t*)q->data, (float*)sc->data,
                           (long)rows, (long)xrow, (long)zrow, (long)zheads, (long)ztok,
                           (long)qrow, (long)qheads, (long)qtok, (long)s_tok_stride, eps);
    else
        hipLaunchKernelGGL((r2d_gdn_gated_rmsnorm_had_quant_i8g_kernel<0>), grid, blk, 0,
                           (hipStream_t)s, (const unsigned short*)x->data,
                           (const unsigned short*)z->data, (const float*)w->data,
                           (uint8_t*)q->data, (float*)sc->data,
                           (long)rows, (long)xrow, (long)zrow, (long)zheads, (long)ztok,
                           (long)qrow, (long)qheads, (long)qtok, (long)s_tok_stride, eps);
    return R2D_RAW((int)hipGetLastError());
}

