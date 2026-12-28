/* Derived from libr4d/r4d_gemm_bf16_nt_bias.hip by the libr2d rename transform (2026-10-26),
 * then ported to gfx1151; see libr2d/README.md. */
// r2d_gemm_nt_bias.hip - gemm_bf16_nt_bias_tiled: biased GEMM C = res + act(A @ W^T + bias)
// over 64-deep K tiles, the K tail staged as zeros (r2d_gemm_bf16_nt_tiled's tile, with the
// epilogue libr4d's row promises):
//
//     t = bf16(acc + bias);  if act: t = bf16(act(t));  if res: t = bf16(res + t)
//
// three RNE roundings in the store, as the unfused chain's tensors would round. The f32
// accumulation order is the kernel's own (the row's tolerance allows it); what is pinned is
// the roundings and the activation forms (gelu erf, gelu_tanh). `res` may be the output
// itself: each element is read by the lane that overwrites it.
#include "r2d.h"
#include "r2d_chain.h"
#include "r2d_emit.h"
#include "r2d_gemm_args.h"
#include "r2d_common.h"
#include "r2d_gdn_wmma.h"
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cmath>

#define NB_BK 32                // K per staged tile: two 16-K units (matches K % 8 tail)

typedef unsigned int nb_v4u __attribute__((ext_vector_type(4)));
typedef __attribute__((address_space(1))) const r2d_u32x4* nb_g4u;
typedef _Float16 nb_f16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ unsigned int nb_bf2_to_f16x2(unsigned int w) {
  return __builtin_bit_cast(unsigned int,
      (nb_f16x2)__builtin_amdgcn_cvt_pkrtz(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u)));
}
__device__ __forceinline__ float nb_fdot2(unsigned int a, unsigned int b, float c) {
  return __builtin_amdgcn_fdot2(__builtin_bit_cast(nb_f16x2, a),
                                __builtin_bit_cast(nb_f16x2, b), c, false);
}

__device__ __forceinline__ float nb_act(int act, float t) {
  if (act == 1) return 0.5f * t * (1.0f + erff(t * 0.70710678118654752f));
  if (act == 2) {
    const float u = 0.7978845608028654f * (t + 0.044715f * t * t * t);
    return 0.5f * t * (1.0f + tanhf(u));
  }
  if (act == 3) return t < 0.0f ? __fmul_rn(0.2f, t) : t;
  if (act == 4) return t * tanhf(t > 20.0f ? t : log1pf(expf(t)));
  if (act == 5) return 1.0f / (1.0f + expf(-t));
  if (act == 6) return t < 0.0f ? __fmul_rn(0.01f, t) : t;
  return t;
}

// 64 x (WN*32) x 32 non-DPP full-rate v_dot2c_f32_f16 double-buffered LDS prefill kernel.
// WN=4 -> 64x128 (256 thr, 24 KiB LDS), WN=2 -> 64x64 (128 thr, 16 KiB LDS).
template <int WN, class CH = R2dUnchained>
__global__ __launch_bounds__(2 * WN * 32) __attribute__((amdgpu_waves_per_eu(4, 8)))
void r2d_gemm_nt_bias_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    const void* __restrict__ Bias, const unsigned short* __restrict__ Res,
    __hip_bfloat16* __restrict__ C, int M, int K, int N,
    int lda, int ldw, int ldc, int ldr, int act, int bias_f32, int has_res) {
  if constexpr (CH::on) r2d_chain_wait();
  constexpr int BM = 64, BN = WN * 32, NTHR = 2 * WN * 32, AL = 256 / NTHR;
  __shared__ __attribute__((aligned(16))) unsigned int sA[2][16][64];
  __shared__ __attribute__((aligned(16))) unsigned int sW[2][16][BN];

  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int wm = wave / WN, wn = wave % WN;
  const int lm = lane >> 2, ln = lane & 3;

  constexpr unsigned kGroupM = 8;
  const unsigned per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
  const unsigned first = lin / per * kGroupM, r = lin % per;
  const unsigned gm = min(gridDim.y - first, kGroupM);
  const int m0 = (int)(first + r % gm) * BM, n0 = (int)(r / gm) * BN;

  const int ak = tid & 3;
  const unsigned short* ap[AL];
  int acol[AL];
#pragma unroll
  for (int i = 0; i < AL; ++i) {
    const int ar = (tid >> 2) + i * (NTHR >> 2);
    const int agr = m0 + ar < M ? m0 + ar : M - 1;
    ap[i] = A + (size_t)agr * lda + ak * 8;
    acol[i] = ar ^ (ak << 3);
  }
  const int wr0 = tid >> 2, wr1 = wr0 + (BN >> 1);
  const int wgr0 = n0 + wr0 < N ? n0 + wr0 : N - 1;
  const int wgr1 = n0 + wr1 < N ? n0 + wr1 : N - 1;
  const unsigned short* wp0 = W + (size_t)wgr0 * ldw + ak * 8;
  const unsigned short* wp1 = W + (size_t)wgr1 * ldw + ak * 8;
  const int wcol0 = wr0 ^ (ak << 3), wcol1 = wr1 ^ (ak << 3);

  const int a_col0 = wm * 32 + lm * 4;
  const int w_col0 = wn * 32 + ln * 4;
  const int w_col1 = w_col0 + 16;

  float acc[4][8];
#pragma unroll
  for (int im = 0; im < 4; ++im)
#pragma unroll
    for (int in = 0; in < 8; ++in) acc[im][in] = 0.f;

  // A staged chunk is eight elements; chunks starting past K stage zeros (K % 8 == 0).
  auto load_tile = [&](int kt, r2d_u32x4* ra, r2d_u32x4& rw0, r2d_u32x4& rw1) {
    const int k0 = kt * NB_BK;
    const bool valid = (k0 + ak * 8 < K);
#pragma unroll
    for (int i = 0; i < AL; ++i)
      ra[i] = valid ? *(nb_g4u)(ap[i] + k0) : (r2d_u32x4)0u;
    rw0 = valid ? *(nb_g4u)(wp0 + k0) : (r2d_u32x4)0u;
    rw1 = valid ? *(nb_g4u)(wp1 + k0) : (r2d_u32x4)0u;
  };
  auto store_lds = [&](int buf, const r2d_u32x4* ta, const r2d_u32x4& tw0, const r2d_u32x4& tw1) {
#pragma unroll
    for (int d = 0; d < 4; ++d) {
#pragma unroll
      for (int i = 0; i < AL; ++i)
        sA[buf][ak * 4 + d][acol[i]] = nb_bf2_to_f16x2(ta[i][d]);
      sW[buf][ak * 4 + d][wcol0] = nb_bf2_to_f16x2(tw0[d]);
      sW[buf][ak * 4 + d][wcol1] = nb_bf2_to_f16x2(tw1[d]);
    }
  };

  r2d_u32x4 ra[AL], rw0{}, rw1{};
  load_tile(0, ra, rw0, rw1);
  store_lds(0, ra, rw0, rw1);
  lds_barrier();

  const int nk = (K + NB_BK - 1) / NB_BK;
  if (1 < nk) load_tile(1, ra, rw0, rw1);

  for (int kt = 0; kt < nk; ++kt) {
    const int buf = kt & 1;
#pragma unroll 1
    for (int kg = 0; kg < 4; ++kg) {
      const int sw = kg << 3;
      const unsigned int* pa  = &sA[buf][kg * 4][a_col0 ^ sw];
      const unsigned int* pw0 = &sW[buf][kg * 4][w_col0 ^ sw];
      const unsigned int* pw1 = &sW[buf][kg * 4][w_col1 ^ sw];
      nb_v4u av_c  = *(const nb_v4u*)pa;
      nb_v4u wv0_c = *(const nb_v4u*)pw0;
      nb_v4u wv1_c = *(const nb_v4u*)pw1;
#pragma unroll
      for (int kh = 0; kh < 4; ++kh) {
        const unsigned int au[4] = { av_c[0], av_c[1], av_c[2], av_c[3] };
        const unsigned int wu[8] = {
          wv0_c[0], wv0_c[1], wv0_c[2], wv0_c[3],
          wv1_c[0], wv1_c[1], wv1_c[2], wv1_c[3]
        };
        if (kh + 1 < 4) {
          av_c  = *(const nb_v4u*)(pa  + (kh + 1) * 64);
          wv0_c = *(const nb_v4u*)(pw0 + (kh + 1) * BN);
          wv1_c = *(const nb_v4u*)(pw1 + (kh + 1) * BN);
        }
#pragma unroll
        for (int im = 0; im < 4; ++im)
#pragma unroll
          for (int in = 0; in < 8; ++in)
            acc[im][in] = nb_fdot2(au[im], wu[in], acc[im][in]);
      }
    }
    if (kt + 1 < nk) {
      store_lds(buf ^ 1, ra, rw0, rw1);
      lds_barrier();
      if (kt + 2 < nk) load_tile(kt + 2, ra, rw0, rw1);
    }
  }

  const int mbase = m0 + wm * 32 + lm * 4;
  const int ncol0 = n0 + w_col0, ncol1 = n0 + w_col1;
  float bv[8];
#pragma unroll
  for (int in = 0; in < 8; ++in) {
    const int n = (in < 4) ? (ncol0 + in) : (ncol1 + in - 4);
    bv[in] = (n < N)
        ? (bias_f32 ? ((const float*)Bias)[n] : bf16_to_f32(((const unsigned short*)Bias)[n]))
        : 0.f;
  }
#pragma unroll
  for (int im = 0; im < 4; ++im) {
    const int m = mbase + im;
    if (m < M) {
#pragma unroll
      for (int in = 0; in < 8; ++in) {
        const int n = (in < 4) ? (ncol0 + in) : (ncol1 + in - 4);
        if (n < N) {
          float t = bf16_to_f32(f32_to_bf16(acc[im][in] + bv[in]));
          if (act) t = bf16_to_f32(f32_to_bf16(nb_act(act, t)));
          if (has_res)
            t = bf16_to_f32(f32_to_bf16(bf16_to_f32(Res[(size_t)m * ldr + n]) + t));
          C[(size_t)m * ldc + n] = (__hip_bfloat16)t;
        }
      }
    }
  }
  if constexpr (CH::on) r2d_chain_done();
}

/* Decode kernel (M <= 16, K % 8 == 0): 8 waves/block (256 threads), 1 output column per wave,
 * non-temporal 16-byte global weight loads (preserving L0 for A), shared-memory A staging for
 * MT >= 4 (473 GB/s on cold GDDR6 at M=8), pre-chain weight prefetch, exact BF16->FP32 FMA
 * accumulation, DPP r2d_wave_sum, and exact 3-RNE-rounding bias + act + res epilogue. */
template <int MT, bool LDS_A, class CH>
__global__ __launch_bounds__(256)
void r2d_gemm_nt_bias_decode_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    const void* __restrict__ Bias, const unsigned short* __restrict__ Res,
    __hip_bfloat16* __restrict__ C, int M, int K, int N,
    int lda, int ldw, int ldc, int ldr, int act, int bias_f32, int has_res) {
  __shared__ __attribute__((aligned(16))) unsigned short sA[LDS_A ? MT : 1][LDS_A ? 256 : 1];
  const int tid  = (int)threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int n    = (int)blockIdx.x * 8 + wave;
  const bool live = (n < N);
  const int n_safe = live ? n : (N - 1);

  typedef __bf16 nb_bf162 __attribute__((ext_vector_type(2)));
  const unsigned short* wn = W + (size_t)n_safe * ldw;
  const unsigned short* ar[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i)
    ar[i] = A + (size_t)(i < M ? i : M - 1) * lda;

  float acc[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) acc[i] = 0.0f;

  const int k_off = lane * 8;
  const int niter = K / 256;
  const int rem   = K - niter * 256;

  /* Prefetch the first weight tile before waiting on the chain: W is static, A is producer output. */
  r2d_u32x4 wv0{};
  if (niter > 0) wv0 = __builtin_nontemporal_load((nb_g4u)(wn + k_off));
  else if (rem > 0 && k_off < rem) wv0 = __builtin_nontemporal_load((nb_g4u)(wn + k_off));

  if constexpr (CH::on) r2d_chain_wait_vec();

  auto dot_vec8_g = [&](const r2d_u32x4& wv, int k) {
    const nb_bf162* wp = (const nb_bf162*)&wv;
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      const r2d_u32x4 av = *(nb_g4u)(ar[i] + k);
      const nb_bf162* ap = (const nb_bf162*)&av;
#pragma unroll
      for (int p = 0; p < 4; ++p)
        acc[i] = r2d_fdot2_f32_bf16(ap[p], wp[p], acc[i]);
    }
  };

  if constexpr (LDS_A) {
    if (niter > 0) {
      r2d_u32x4 wv = wv0;
      for (int t = 0; t < niter; ++t) {
        const int kb = t * 256;
        r2d_u32x4 wv_next{};
        if (t + 1 < niter) wv_next = __builtin_nontemporal_load((nb_g4u)(wn + kb + 256 + k_off));
        for (int idx = tid; idx < MT * 32; idx += 256) {
          const int r = idx >> 5, c = (idx & 31) * 8;
          *(r2d_u32x4*)(&sA[r][c]) = *(nb_g4u)(ar[r] + kb + c);
        }
        __syncthreads();
        const nb_bf162* wp = (const nb_bf162*)&wv;
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          const r2d_u32x4 av = *(const r2d_u32x4*)(&sA[i][k_off]);
          const nb_bf162* ap = (const nb_bf162*)&av;
#pragma unroll
          for (int p = 0; p < 4; ++p)
            acc[i] = r2d_fdot2_f32_bf16(ap[p], wp[p], acc[i]);
        }
        if (t + 1 < niter) __syncthreads();
        wv = wv_next;
      }
    }
    if (rem > 0 && k_off < rem) {
      const int k = niter * 256 + k_off;
      const r2d_u32x4 wv = (niter > 0) ? __builtin_nontemporal_load((nb_g4u)(wn + k)) : wv0;
      dot_vec8_g(wv, k);
    }
  } else {
    if (niter > 0) {
      r2d_u32x4 wv = wv0;
      for (int t = 0; t < niter; ++t) {
        const int k = t * 256 + k_off;
        r2d_u32x4 wv_next{};
        if (t + 1 < niter) wv_next = __builtin_nontemporal_load((nb_g4u)(wn + k + 256));
        dot_vec8_g(wv, k);
        wv = wv_next;
      }
    }
    if (rem > 0 && k_off < rem) {
      const int k = niter * 256 + k_off;
      const r2d_u32x4 wv = (niter > 0) ? __builtin_nontemporal_load((nb_g4u)(wn + k)) : wv0;
      dot_vec8_g(wv, k);
    }
  }

  if (live) {
    const float bv = bias_f32 ? ((const float*)Bias)[n]
                              : bf16_to_f32(((const unsigned short*)Bias)[n]);
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      if (i < M) {
        const float v = r2d_wave_sum(acc[i]);
        if (lane == 0) {
          float t = bf16_to_f32(f32_to_bf16(v + bv));
          if (act) t = bf16_to_f32(f32_to_bf16(nb_act(act, t)));
          if (has_res)
            t = bf16_to_f32(f32_to_bf16(bf16_to_f32(Res[(size_t)i * ldr + n]) + t));
          C[(size_t)i * ldc + n] = (__hip_bfloat16)t;
        }
      }
    }
  }
  if constexpr (CH::on) r2d_chain_done();
}

static int gemm_nt_bias_launch(long a, long w, long bias, long res, long c, int M, int K, int N,
                               int lda, int ldw, int ldc, int ldr, int act, int bias_f32,
                               int has_res, RadStream st, bool chain) {
  if (M < 1 || N < 1 || K < 8 || (K % 8)) return -1;
  if ((long long)M * lda >= (1ll << 32) || (long long)N * ldw >= (1ll << 32)) return -1;
  auto Ap = (const unsigned short*)a; auto Wp = (const unsigned short*)w;
  auto Rp = (const unsigned short*)res; auto Cp = (__hip_bfloat16*)c;
  if (M <= 16 && (lda % 8 == 0) && (ldw % 8 == 0) && ((a & 15L) == 0) && ((w & 15L) == 0)) {
    dim3 grid((unsigned)((N + 7) / 8), 1u), block(256u);
#define NB_EMIT(MT_, LA_)                                                                          \
    (chain ? R2D_EMIT(st, (r2d_gemm_nt_bias_decode_kernel<MT_, LA_, r4dchain>), grid, block, 0,    \
                      Ap, Wp, (const void*)bias, Rp, Cp, M, K, N, lda, ldw, ldc, ldr, act,         \
                      bias_f32, has_res)                                                           \
           : R2D_EMIT(st, (r2d_gemm_nt_bias_decode_kernel<MT_, LA_, R2dUnchained>), grid, block, 0,\
                      Ap, Wp, (const void*)bias, Rp, Cp, M, K, N, lda, ldw, ldc, ldr, act,         \
                      bias_f32, has_res))
    int rc = RAD_OK;
    if (M == 1)       rc = NB_EMIT(1,  false);
    else if (M == 2)  rc = NB_EMIT(2,  false);
    else if (M <= 4)  rc = NB_EMIT(4,  true);
    else if (M <= 8)  rc = NB_EMIT(8,  true);
    else              rc = NB_EMIT(16, true);
#undef NB_EMIT
    if (rc != RAD_OK) return 1;
    return (int)hipGetLastError();
  }
  const long long g128 = (long long)((N + 127) / 128) * ((M + 63) / 64);
  if (g128 >= 36) {
    dim3 grid((unsigned)((N + 127) / 128), (unsigned)((M + 63) / 64)), block(256u);
    int rc = chain
        ? R2D_EMIT(st, (r2d_gemm_nt_bias_kernel<4, r4dchain>), grid, block, 0,
                   Ap, Wp, (const void*)bias, Rp, Cp, M, K, N, lda, ldw, ldc, ldr, act,
                   bias_f32, has_res)
        : R2D_EMIT(st, (r2d_gemm_nt_bias_kernel<4, R2dUnchained>), grid, block, 0,
                   Ap, Wp, (const void*)bias, Rp, Cp, M, K, N, lda, ldw, ldc, ldr, act,
                   bias_f32, has_res);
    if (rc != RAD_OK) return 1;
  } else {
    dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64)), block(128u);
    int rc = chain
        ? R2D_EMIT(st, (r2d_gemm_nt_bias_kernel<2, r4dchain>), grid, block, 0,
                   Ap, Wp, (const void*)bias, Rp, Cp, M, K, N, lda, ldw, ldc, ldr, act,
                   bias_f32, has_res)
        : R2D_EMIT(st, (r2d_gemm_nt_bias_kernel<2, R2dUnchained>), grid, block, 0,
                   Ap, Wp, (const void*)bias, Rp, Cp, M, K, N, lda, ldw, ldc, ldr, act,
                   bias_f32, has_res);
    if (rc != RAD_OK) return 1;
  }
  return (int)hipGetLastError();
}

// ============================================================== the plugin ABI entry point
extern "C" int r2d_rad_gemm_nt_bias(const RadArgs* a, RadStream s) {
    enum { GF_A = 0, GF_W, GF_BIAS, GF_RES, GF_Y };
    const RadTensor* A = r2d_opt(a, GF_A);
    const RadTensor* W = r2d_opt(a, GF_W);
    const RadTensor* B = r2d_opt(a, GF_BIAS);
    const RadTensor* R = r2d_opt(a, GF_RES);
    const RadTensor* Y = r2d_opt(a, GF_Y);
    if (!A || !W || !B || !Y) return R2D_NO(RAD_E_INVAL);
    if (A->dtype != RAD_BF16 || W->dtype != RAD_BF16 || Y->dtype != RAD_BF16)
        return R2D_NO(RAD_E_DTYPE);
    if (B->dtype != RAD_F32 && B->dtype != RAD_BF16) return R2D_NO(RAD_E_DTYPE);
    const bool has_res = R && R->data;
    if (has_res && R->dtype != RAD_BF16) return R2D_NO(RAD_E_DTYPE);
    if (!r2d_contig(W) || !r2d_contig(B)) return R2D_NO(RAD_E_STRIDE);

    const char* act_s = r2d_gets(a, "act");
    int act = 0;
    if (act_s && *act_s) {
        if (!std::strcmp(act_s, "gelu")) act = 1;
        else if (!std::strcmp(act_s, "gelu_tanh")) act = 2;
        else if (!std::strcmp(act_s, "lrelu")) act = 3;
        else if (!std::strcmp(act_s, "mish")) act = 4;
        else if (!std::strcmp(act_s, "sigmoid")) act = 5;
        else if (!std::strcmp(act_s, "lrelu001")) act = 6;
        else if (std::strcmp(act_s, "none")) return R2D_NO(RAD_E_SCHEMA);
    }
    const char* dt = r2d_gets(a, "dtype");
    if (dt && *dt && std::strcmp(dt, "bf16")) return R2D_NO(RAD_E_DTYPE);

    const long long K = r2d_geti_or(a, "K", r2d_dim(W, (int)W->rank - 1));
    const long long N = r2d_geti_or(a, "N", K > 0 ? r2d_numel(W) / K : 0);
    if (K <= 0 || N <= 0 || r2d_numel(W) < N * K || r2d_numel(B) < N)
        return R2D_NO(RAD_E_SHAPE);
    long long M = 0, Ma = 0, Mw = 0, Mr2 = 0;
    const long long ldc = r2d_rows_pitch(Y, N, &M);
    const long long lda = r2d_rows_pitch(A, K, &Ma);
    const long long ldw = r2d_rows_pitch(W, K, &Mw);
    const long long ldr = has_res ? r2d_rows_pitch(R, N, &Mr2) : 0;
    if (ldc < 0 || lda < 0 || ldw < 0 || ldr < 0) return R2D_NO(RAD_E_STRIDE);
    if (M <= 0 || Ma < M || Mw < N || (has_res && Mr2 < M)) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_aligned(A->data, 16)) return R2D_NO(RAD_E_ALIGN);

    const bool chain = r2d_geti_or(a, "chain", 0) != 0 && M <= 64;
    const int e = gemm_nt_bias_launch(r2d_addr(A), r2d_addr(W), r2d_addr(B),
                                      has_res ? r2d_addr(R) : 0, r2d_addr(Y),
                                      (int)M, (int)K, (int)N, (int)lda, (int)ldw, (int)ldc,
                                      (int)ldr, act, B->dtype == RAD_F32, has_res ? 1 : 0,
                                      s, chain);
    return e == 0 ? RAD_OK : R2D_NO(e < 0 ? RAD_E_SHAPE : RAD_E_DEVICE);
}
