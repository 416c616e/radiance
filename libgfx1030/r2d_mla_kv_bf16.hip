// r2d_mla_kv_bf16.hip -- Hy4-flash's kv_b read apart from the sink attention kernels:
// mla_project_kv (absorbed MLA's per-head projections with unequal K and V widths) and
// mla_kv_split (the kv_b output laid out as k and v heads for the non-absorbed prefill), and
// mla_expand_gate (the expansion with the attention gate's product folded into its store).
//
// mla_project_kv: head h's rows of the checkpoint's kv_b start at h * (k_dim + v_dim), its k_dim key
// rows first and then its v_dim value rows (kernels/mla_sink_attn.md section 5). Compiled for
// (k_dim, v_dim, latent) = (192, 256, 512), up to 64 heads.
//   absorb: y[m,h,j] = sum_{c<192} a[m,h,c] * b[h*448 + c][j]            [M,H,192] -> [M,H,512]
//   expand: y[m,h,c] = sum_{j<512} a[m,h,j] * b[h*448 + 192 + c][j]      [M,H,512] -> [M,H,256]
// mla_expand_gate is expand with gate_mul's epilogue: ag = bf16(f32(bf16(sum)) * sigmoid(f32(g))),
// byte-equal to the expand followed by gate_mul (r2d_ihc_bf16.hip's formula, the same expf).
//
// The law: gfx12's bf16 WMMA, 16x16x16, the output columns
// as the A operand's rows and the tokens as B's columns, f32 accumulators, one rounding at the
// store. absorb: the 192 in steps of 16 ascending, one chain. expand: the 512 in four quarters,
// each a chain of eight steps ascending from zero, the quarters added in order ((q0 + q1) + q2) + q3
// in f32. A token's 16 products of a step and the accumulator it adds them to are its own, so its
// bytes depend on its own input row only: not on M, on the tile it shares (a token column past M
// reads the last row and is never stored), on `mb` (token tiles a wave, a rad-tune axis), on the
// column tiles a wave takes, on `stage` (expand's staged kernel below or kvp_body's) or on the
// grid. A different sum order from the scalar kernel this replaced (an fma chain): within one
// bf16 ulp of libref's, as that one was. On gfx1030, absorb at decode heights (M <= 8)
// dispatches kv_absorb_gemv_kernel (coalesced ascending fmaf chain, within 1 bf16 ULP of the
// M > 8 WMMA/DPP path) for decode HBM bandwidth efficiency.
//
// Fragments (gfx12 wave32): a lane holds row (A) / column (B) lane % 16 and the eight k
// 8 * (lane / 16) + e. Absorb's A is the key block read across its rows, Wk[c][col] at c along
// the fragment: global_load_tr_b128 gives it from eight 16-byte row pieces, one load a lane, which
// is what a latent-major copy of the key block (perf.md's phase B) would give, without a second
// stored form of kv_b. Expand's A rows are kv_b's value rows (contiguous). The tokens' fragments are
// 16-byte loads of the token's own row. Operands off the 16-byte grid (a pitched view, a slice
// starting off it) take every fragment element by element: the same fragments into the same WMMAs
// (perf.md's phase A), so the same bytes.
//
// A workgroup is four waves. absorb: a wave takes NC column tiles of 16 (two past 16 rows) and MB
// token tiles; expand: the workgroup takes one column tile, a wave a quarter of the contraction
// and MB token tiles, the partial sums meeting in LDS. Each A fragment is loaded once for its MB
// token tiles, each token fragment once for its NC column tiles, two chunks of steps in flight.
//
// Expand at four token tiles, aligned and unchained (kv_expand_staged; `stage` 1 keeps the
// form above): a workgroup is sixteen waves, four column tiles by the four quarters. It loads its
// 64 tokens' block into LDS once (all 64 KiB; the partial sums overlay it after a barrier), so a
// head's block is read four times a call, not sixteen, and each wave runs the same fragments
// through the same chain.
//
// Chained forms (r2d_chain.h): the aligned path at NC 1, chosen at decode heights (M <= 64).
// `kv_rot`: `wht128` says the KV cache's latent rows are stored in the
// rotated frame (r2d_row_i8.h), so the query has to be read in that frame too: the absorb's
// epilogue rotates each (token, head) row's four 128-column blocks by the same WHT and
// r2d_row_i8::kRotScale the store folds into its scales, before the one rounding at the store. The
// scores are then the plain ones, (R q)(R x) = q x. `none` (the default, and `kv_rot` absent) is
// today's bytes. The expansion reads a latent the sink already un-rotated after the fold (§5), so
// the flag cannot change its bytes: it is accepted and inert there.
//
// mla_kv_split is a copy: k[i,h,0:kd] = kvb[i, h*(kd+vd) : +kd], k[i,h,kd:kd+r] = k_rope[i],
// v[i,h,:] = kvb[i, h*(kd+vd)+kd : +vd]. One thread a 16 bytes of output.
#include <hip/hip_runtime.h>
#include "r2d_hy4_wmma.h"
#include "r2d_args.h"
#include "r2d_chain.h"
#include "r2d_common.h"
#include "r2d_emit.h"
#include "r2d_fwht.h"
#include "r2d_q8.h"
#include "r2d_row_i8_geom.h"
#include <cstdint>

namespace {

constexpr int kKd = 192, kVd = 256, kLatent = 512, kRows = kKd + kVd;

struct KvProjectMeta {
    long xr, xh, wp, yr, yh, gr;
    int rows;
};

__device__ __forceinline__ v8f kvp_wmma(v8s a, v8s b, v8f c) {
    return r2d_wmma_f16_gfx12_emu(a, b, c);
}
/* gate_mul's sigmoid (r2d_ihc_bf16.hip ihc_sigmoid), for the fused store */
__device__ __forceinline__ float kvp_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

/* Eight consecutive bf16: one 16-byte load (VEC) or eight. */
template <bool VEC>
__device__ __forceinline__ v8s kvp_ld8(const uint16_t* p) {
    if constexpr (VEC) {
        return *(const v8s*)p;
    } else {
        v8s v;
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = (short)p[e];
        return v;
    }
}
template <bool VEC>
__device__ __forceinline__ v8s kvp_ld8_f16(const uint16_t* p) {
    return _hy4_frag_bf16_to_f16(kvp_ld8<VEC>(p));
}

/* The weight's fragment for output columns [o0, o0 + 16) at contraction step k0. `wb` is the
 * head's first row of the block read (its key rows for absorb, its value rows for expand). */
template <bool ABSORB, bool VEC>
__device__ __forceinline__ v8s kvp_wfrag(const uint16_t* wb, long wp, int o0, int k0, int lane) {
    if constexpr (ABSORB) {
        /* A[col][c] = Wk[c][col]: lane l names row c = k0 + 8 (l / 16) + l % 8 at columns
         * o0 + 8 ((l / 8) % 2), and receives column o0 + l % 16 across its group's eight rows */
        if constexpr (VEC) {
            return _hy4_frag_bf16_to_f16(load_tr_b128(wb + (long)(k0 + 8 * (lane >> 4) + (lane & 7)) * wp + o0 +
                                8 * ((lane >> 3) & 1)));
        } else {
            const uint16_t* p = wb + (long)(k0 + 8 * (lane >> 4)) * wp + o0 + (lane & 15);
            v8s v;
#pragma unroll
            for (int e = 0; e < 8; ++e) v[e] = (short)p[(long)e * wp];
            return _hy4_frag_bf16_to_f16(v);
        }
    } else {
        return kvp_ld8_f16<VEC>(wb + (long)(o0 + (lane & 15)) * wp + k0 + 8 * (lane >> 4));
    }
}

/* The contraction steps a wave loads at once, two such chunks in flight (one computed while the
 * next one loads): as many as keep the fragments and accumulators near 176 VGPRs, since the load
 * latency is what a wave with few tiles waits on (a decode launch; expand's long contraction).
 * Changes when a fragment is loaded, not what is summed. */
/* Expand's contraction is split in four (kSplit): wave q of a workgroup sums j in [128 q,
 * 128 q + 128) for the workgroup's one column tile, and the four partial sums are added in wave
 * order, ((p0 + p1) + p2) + p3, before the rounding. Part of the law at every M: a token's bytes
 * still depend on its own row only. Absorb's 192 are one wave's. */
template <bool ABSORB>
constexpr int kvp_split() { return ABSORB ? 1 : 4; }
constexpr int kvp_threads(bool) { return 128; }

template <bool ABSORB, int MB, int NC>
constexpr int kvp_chunk() {
    constexpr int KS = (ABSORB ? kKd : kLatent) / 16 / kvp_split<ABSORB>();
    int best = 1;
    for (int kc = 1; kc <= KS / 2; ++kc)
        if (KS % (2 * kc) == 0 && 8 * kc * (NC + MB) + 8 * NC * MB <= 176) best = kc;
    return best;
}

template <bool ABSORB, int MB, int NC, bool VEC, bool GATE, bool ROT, class CH, int NW = 4>
__device__ __forceinline__ void kvp_body(const uint16_t* __restrict__ x,
                                         const uint16_t* __restrict__ w,
                                         const uint16_t* __restrict__ g, uint16_t* __restrict__ y,
                                         const KvProjectMeta& m) {
    constexpr int S = kvp_split<ABSORB>(), K = (ABSORB ? kKd : kLatent) / S, KS = K / 16,
                  KC = kvp_chunk<ABSORB, MB, NC>(), NCH = KS / KC;
    static_assert(KS % (2 * KC) == 0, "chunks in pairs");
    static_assert(S == 1 || NC == 1, "a split workgroup takes one column tile");
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, head = blockIdx.y;
    /* S 1: the NW waves take NW column tiles (of NC each); S 4: one, a quarter of k each */
    const int o0 = (S == 1 ? blockIdx.x * NW + wave : blockIdx.x) * 16 * NC, t0 = blockIdx.z * 16 * MB;
    const int kq = S == 1 ? 0 : wave * K;
    const uint16_t* const wb = w + ((long)head * kRows + (ABSORB ? 0 : kKd)) * m.wp + (ABSORB ? 0 : kq);
    /* A token past M reads the last row: its column of the tile is never stored, and no other
     * column reads it (a WMMA output is its own row of A times its own column of B). */
    const uint16_t* xp[MB];
#pragma unroll
    for (int r = 0; r < MB; ++r) {
        const int t = min(t0 + 16 * r + (lane & 15), m.rows - 1);
        xp[r] = x + (long)t * m.xr + (long)head * m.xh + kq + 8 * (lane >> 4);
    }
    v8f acc[NC][MB];
#pragma unroll
    for (int n = 0; n < NC; ++n)
#pragma unroll
        for (int r = 0; r < MB; ++r)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[n][r][e] = 0.0f;
    v8s a0[KC][NC], b0[KC][MB], a1[KC][NC], b1[KC][MB];
    auto load = [&](v8s (&a)[KC][NC], v8s (&b)[KC][MB], int c) {
#pragma unroll
        for (int q = 0; q < KC; ++q) {
            const int k0 = 16 * (c * KC + q);
#pragma unroll
            for (int n = 0; n < NC; ++n) a[q][n] = kvp_wfrag<ABSORB, VEC>(wb, m.wp, o0 + 16 * n, k0, lane);
#pragma unroll
            for (int r = 0; r < MB; ++r) b[q][r] = kvp_ld8_f16<VEC>(xp[r] + k0);
        }
    };
    /* The quarter's weight fragments (the `load`'s a half) and token fragments (its b half) on
     * their own, so that a chained launch can ask for the weight before the acquire. */
    auto wload = [&](v8s (&a)[KC][NC], int c) {
#pragma unroll
        for (int q = 0; q < KC; ++q) {
            const int k0 = 16 * (c * KC + q);
#pragma unroll
            for (int n = 0; n < NC; ++n) a[q][n] = kvp_wfrag<ABSORB, VEC>(wb, m.wp, o0 + 16 * n, k0, lane);
        }
    };
    auto xload = [&](v8s (&b)[KC][MB], int c) {
#pragma unroll
        for (int q = 0; q < KC; ++q) {
            const int k0 = 16 * (c * KC + q);
#pragma unroll
            for (int r = 0; r < MB; ++r) b[q][r] = kvp_ld8_f16<VEC>(xp[r] + k0);
        }
    };
    auto step = [&](const v8s (&a)[KC][NC], const v8s (&b)[KC][MB]) {
#pragma unroll
        for (int q = 0; q < KC; ++q)
#pragma unroll
            for (int n = 0; n < NC; ++n)
#pragma unroll
                for (int r = 0; r < MB; ++r) acc[n][r] = kvp_wmma(a[q][n], b[q][r], acc[n][r]);
    };
    /* Chained, the block waits in the poll while its predecessor runs (aql.cpp's chain plan), so
     * the first quarter of kv_b is issued before the acquire: a static weight's bytes are written
     * by no op of a pass (operand role RAD_OPD_WEIGHT, core/runtime/issue.cpp's haz_note orders no
     * read of one), so neither load can see a partial write, and the fragments stay in registers
     * across the acquire. The tokens, the attention output the predecessor wrote, stay behind the
     * wait, exactly where the plain form's single `load` has them -- and they are this block's only
     * read there, a vector load of its two rows, so the wait is the vector-cache one: no scalar
     * load crosses it. */
    if constexpr (CH::on) {
        wload(a0, 0);
        r2d_chain_wait_vec();
        xload(b0, 0);
    } else {
        load(a0, b0, 0);
    }
#pragma unroll 1
    for (int c = 0; c < NCH; c += 2) {
        load(a1, b1, c + 1);
        step(a0, b0);
        if (c + 2 < NCH) load(a0, b0, c + 2);
        step(a1, b1);
    }
    if constexpr (S > 1) {
        /* the partial sums through LDS; wave r % 4 adds and stores token tile r */
        __shared__ float part[S][MB][32][8];
#pragma unroll
        for (int r = 0; r < MB; ++r)
#pragma unroll
            for (int e = 0; e < 8; ++e) part[wave][r][lane][e] = acc[0][r][e];
        __syncthreads();
#pragma unroll
        for (int r = 0; r < MB; ++r) {
            if (r % S != wave) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float v = part[0][r][lane][e];
#pragma unroll
                for (int q = 1; q < S; ++q) v += part[q][r][lane][e];
                acc[0][r][e] = v;
            }
        }
    }
    /* the row's rotation, R = WHT(128) / sqrt(128), over the block the wave holds in acc:
     * a column p of the block is 16 n + 8 (l / 16) + e, so stages 1, 2 and 4 are within the eight
     * registers of a column tile, stage 8 pairs lane l with l ^ 16 (the other half of the block a
     * token has in this wave), and stages 16, 32 and 64 pair the eight column tiles n and n + h.
     * Staged by ascending stride as r2d_fwht_wave is, so the products are that transform's bits
     * (see r2d_fwht_part's note on layouts). Unconditional over the tile: the stage-8 exchange
     * reads its partner lane's register, and a token past M holds the last row's values either
     * way (xp clamps), so the tail of the launch does the work and only the store skips it. */
    if constexpr (ROT) {
        static_assert(ABSORB && S == 1, "the rotation is the absorb's, and it is not split");
        static_assert(NC == 8, "a wave holds the rotation's 128-column block");
#pragma unroll
        for (int r = 0; r < MB; ++r) {
#pragma unroll
            for (int h = 1; h < 8; h <<= 1)
#pragma unroll
                for (int n = 0; n < NC; ++n)
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        if ((e & h) == 0) {
                            const float a = acc[n][r][e], b = acc[n][r][e + h];
                            acc[n][r][e] = a + b;
                            acc[n][r][e + h] = a - b;
                        }
#pragma unroll
            for (int n = 0; n < NC; ++n) {
                /* a vector element has no address: the exchange runs on a copy of the eight */
                float e8[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) e8[e] = acc[n][r][e];
                r2d_fwht_xstage<8, 16>(e8, lane);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[n][r][e] = e8[e];
            }
#pragma unroll
            for (int h = 1; h < NC; h <<= 1)
#pragma unroll
                for (int n = 0; n < NC; ++n)
                    if ((n & h) == 0)
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const float a = acc[n][r][e], b = acc[n + h][r][e];
                            acc[n][r][e] = a + b;
                            acc[n + h][r][e] = a - b;
                        }
            /* the normaliser, the same constant the store folds into a block's scale */
#pragma unroll
            for (int n = 0; n < NC; ++n)
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[n][r][e] *= r2d_row_i8::kRotScale;
        }
    }
    /* lane l holds token t0 + 16 r + l % 16 at the output columns o0 + 16 n + 8 (l / 16) + e */
#pragma unroll
    for (int r = 0; r < MB; ++r) {
        if (S > 1 && r % S != wave) continue;
        const long t = t0 + 16 * r + (lane & 15);
        if (t >= m.rows) continue;
#pragma unroll
        for (int n = 0; n < NC; ++n) {
            const int c = o0 + 16 * n + 8 * (lane >> 4);
            uint16_t* const yp = y + t * m.yr + (long)head * m.yh + c;
            uint16_t o[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) o[e] = f32_to_bf16(acc[n][r][e]);
            if constexpr (GATE) {
                const v8s gv = kvp_ld8<VEC>(g + t * m.gr + (long)head * kVd + c);
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    o[e] = f32_to_bf16(bf16_to_f32(o[e]) * kvp_sigmoid(bf16_to_f32((uint16_t)gv[e])));
            }
            if constexpr (VEC) {
                uint4 v;
                v.x = (uint32_t)o[0] | (uint32_t)o[1] << 16;
                v.y = (uint32_t)o[2] | (uint32_t)o[3] << 16;
                v.z = (uint32_t)o[4] | (uint32_t)o[5] << 16;
                v.w = (uint32_t)o[6] | (uint32_t)o[7] << 16;
                *(uint4*)yp = v;
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) yp[e] = o[e];
            }
        }
    }
}

template <bool ABSORB, int MB, int NC, bool VEC, bool GATE, bool ROT, typename CH, int NW = 4>
__global__ __launch_bounds__(ABSORB ? NW * 32 : kvp_threads(false)) void kv_project_wmma(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ g, uint16_t* __restrict__ y, KvProjectMeta m) {
    kvp_body<ABSORB, MB, NC, VEC, GATE, ROT, CH, NW>(x, w, g, y, m);
    if constexpr (CH::on) r2d_chain_done();
}

// ---------------------------------------------------------------- the staged expansion
// kvp_body's expand re-reads the tokens' latent block: each of a head's 16 column-tile workgroups
// loads the same 64 tokens x 512 (64 KiB) as B fragments from global. This workgroup is sixteen
// waves, four column tiles x the four contraction quarters, and the 64 tokens' 512 values are
// loaded once into LDS (64 KiB, the quarter's 128 values a token side by side), so a head's block is
// read 4 times a call rather than 16. Every wave then runs kvp_body's expand as it is: the same
// weight fragments, the token fragments the same 16 bytes (from LDS, not global), one WMMA chain
// of eight steps ascending a quarter, the quarters added in order ((p0 + p1) + p2) + p3 in f32 and
// one rounding at the store (then the gate's product), so the bytes are kvp_body's at every M.
// Only the aligned, unchained form with four token tiles (the prefill heights): the others stay on
// kvp_body.
// The LDS row of a token is its quarter's sixteen 16-byte pieces, the piece p at position p ^ (token
// % 16): the 16 lanes of a fragment load name 16 tokens, and without the XOR they would all hit the
// one bank group. The partial sums reuse the staging's bytes after a barrier.
constexpr int kXsCT = 4, kXsMB = 4, kXsTok = 16 * kXsMB, kXsThreads = 32 * kXsCT * 4;

template <bool GATE>
__global__ __launch_bounds__(kXsThreads) void kv_expand_staged(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, const uint16_t* __restrict__ g,
    uint16_t* __restrict__ y, KvProjectMeta m) {
    constexpr int S = 4, K = kLatent / S, KS = K / 16, KC = kvp_chunk<false, kXsMB, 1>(), NCH = KS / KC;
    static_assert(KS % (2 * KC) == 0, "chunks in pairs");
    static_assert(kLatent / 8 == 64 && K / 8 == 16, "a token's 64 pieces: 16 a quarter");
    static_assert(sizeof(v8s) == 16, "16-byte pieces");
    __shared__ v8s xs[S][kXsTok][16];   /* 64 KiB; the partial sums overlay it */
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, head = blockIdx.y;
    const int quarter = wave & 3, ct = wave >> 2;
    const int o0 = ((int)blockIdx.x * kXsCT + ct) * 16, t0 = (int)blockIdx.z * kXsTok, kq = quarter * K;
    const uint16_t* const wb = w + ((long)head * kRows + kKd) * m.wp + kq;
    v8f acc[kXsMB];
#pragma unroll
    for (int r = 0; r < kXsMB; ++r)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[r][e] = 0.0f;
    v8s a0[KC], a1[KC], b0[KC][kXsMB], b1[KC][kXsMB];
    auto wload = [&](v8s (&a)[KC], int c) {
#pragma unroll
        for (int q = 0; q < KC; ++q) a[q] = kvp_wfrag<false, true>(wb, m.wp, o0, 16 * (c * KC + q), lane);
    };
    /* the token fragments of step (c * KC + q): piece 2 step + lane / 16 of the token's quarter */
    auto xload = [&](v8s (&b)[KC][kXsMB], int c) {
#pragma unroll
        for (int q = 0; q < KC; ++q)
#pragma unroll
            for (int r = 0; r < kXsMB; ++r)
                b[q][r] = xs[quarter][16 * r + (lane & 15)][(2 * (c * KC + q) + (lane >> 4)) ^ (lane & 15)];
    };
    auto step = [&](const v8s (&a)[KC], const v8s (&b)[KC][kXsMB]) {
#pragma unroll
        for (int q = 0; q < KC; ++q)
#pragma unroll
            for (int r = 0; r < kXsMB; ++r) acc[r] = kvp_wmma(a[q], b[q][r], acc[r]);
    };
    wload(a0, 0);   /* in flight while the block is staged */
    /* 4096 pieces (token t, piece c of its 64), eight a thread, a token's 1 KiB read in a run; a
     * token past M reads the last row, whose column is never stored */
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = (int)threadIdx.x + kXsThreads * i, t = idx >> 6, c = idx & 63;
        const int tg = min(t0 + t, m.rows - 1);
        xs[c >> 4][t][(c & 15) ^ (t & 15)] = _hy4_frag_bf16_to_f16(*(const v8s*)(x + (long)tg * m.xr + (long)head * m.xh + 8 * c));
    }
    __syncthreads();
    xload(b0, 0);
#pragma unroll 1
    for (int c = 0; c < NCH; c += 2) {
        wload(a1, c + 1);
        xload(b1, c + 1);
        step(a0, b0);
        if (c + 2 < NCH) {
            wload(a0, c + 2);
            xload(b0, c + 2);
        }
        step(a1, b1);
    }
    __syncthreads();   /* every wave's last fragment read is behind this: the partial sums reuse xs */
    float(&part)[S][kXsCT][kXsMB][32][8] = *(float(*)[S][kXsCT][kXsMB][32][8])(&xs[0][0][0]);
    static_assert(sizeof(part) <= sizeof(xs), "the partial sums fit the staging");
#pragma unroll
    for (int r = 0; r < kXsMB; ++r)
#pragma unroll
        for (int e = 0; e < 8; ++e) part[quarter][ct][r][lane][e] = acc[r][e];
    __syncthreads();
    /* wave `quarter` adds and stores token tile `quarter` of its column tile, as kvp_body's r % S */
    const int r = quarter;
    const long t = t0 + 16 * r + (lane & 15);
    if (t >= m.rows) return;
    const int c = o0 + 8 * (lane >> 4);
    uint16_t o[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        float v = part[0][ct][r][lane][e];
#pragma unroll
        for (int q = 1; q < S; ++q) v += part[q][ct][r][lane][e];
        o[e] = f32_to_bf16(v);
    }
    if constexpr (GATE) {
        const v8s gv = kvp_ld8<true>(g + t * m.gr + (long)head * kVd + c);
#pragma unroll
        for (int e = 0; e < 8; ++e)
            o[e] = f32_to_bf16(bf16_to_f32(o[e]) * kvp_sigmoid(bf16_to_f32((uint16_t)gv[e])));
    }
    uint4 v;
    v.x = (uint32_t)o[0] | (uint32_t)o[1] << 16;
    v.y = (uint32_t)o[2] | (uint32_t)o[3] << 16;
    v.z = (uint32_t)o[4] | (uint32_t)o[5] << 16;
    v.w = (uint32_t)o[6] | (uint32_t)o[7] << 16;
    *(uint4*)(y + t * m.yr + (long)head * m.yh + c) = v;
}

template <bool GATE>
int kvp_emit_staged(RadStream s, unsigned heads, const uint16_t* x, const uint16_t* w, const uint16_t* g,
                    uint16_t* y, const KvProjectMeta& m) {
    static_assert(kVd % (16 * kXsCT) == 0, "the workgroups' column tiles divide the output");
    const unsigned groups = (unsigned)((m.rows + kXsTok - 1) / kXsTok);
    return R2D_EMIT(s, (kv_expand_staged<GATE>), dim3(kVd / (16 * kXsCT), heads, groups), dim3(kXsThreads), 0, x,
                    w, g, y, m);
}

// ---------------------------------------------------------------- mla_expand_gate_had_quant_i8g
// The expansion with the gate folded in (GATE, above) and, behind it, had_quant_act_i8g over the
// [M, heads * v_dim] gated product: the codes attn_output's rotated int8 GEMM reads, in the launch that
// computes them. The quantiser's group is 128 columns of a head's 256, so a workgroup takes
// both the column tiles of one group, not one: eight column tiles x the four contraction quarters is
// 32 waves (1024 threads), one token tile of 16, one group. Every wave runs expand's body as it is
// (S 4, NC 1, MB 1): the same fragments, the same WMMA chain over its quarter, the quarters added in
// wave order ((p0 + p1) + p2) + p3 in f32, the same rounding to bf16 and the same gate product. Then
// the bf16 product of the group goes through LDS (16 tokens x 128) to one wave a token, which runs
// had_quant_act_i8g's pass on it (quant_act_fp8_body at ROT, I8: r2d_fwht_wave<128> over the four
// values a lane owns, the wave's absmax, scale amax / 127 and the rounded codes), so the codes are the
// chain's bytes and, like the expansion's, a token's depend on its own row only (not on M, on the
// token tile or on the grid). `y`, when given, receives the bf16 product (the plane the chain stores).
struct KvQuantMeta {
    long xr, wp, gr, qr, sr, yr;
    int rows;
    int heads;  // the launched head count may be one past this (r2d_cliff_rows)
};
constexpr int kQG = 128;          // the quantiser's group: the rotation width and the scale's
constexpr int kQTiles = kQG / 16; // column tiles of a group
constexpr int kQThreads = 32 * kQTiles * 4;   // 8 tiles x 4 quarters of the contraction = 1024

template <int MB, class CH, int QG = 128>
__device__ __forceinline__ void kvq_body(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                         const uint16_t* __restrict__ g, signed char* __restrict__ q,
                                         float* __restrict__ sc, uint16_t* __restrict__ y,
                                         const KvQuantMeta& m) {
    constexpr int QT = QG / 16;
    constexpr int S = 32 / QT;
    constexpr int K = kLatent / S, KS = K / 16, KC = kvp_chunk<false, MB, 1>(), NCH = KS / KC;
    static_assert(KS % (2 * KC) == 0, "chunks in pairs");
    if ((int)blockIdx.y >= m.heads) {
        if constexpr (CH::on) r2d_chain_wait_vec();
        return;  // a head the cliff pad launched (r2d_cliff_rows)
    }
    __shared__ float part[S][QT][32][8];
    __shared__ uint16_t ag[16][QG];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, head = blockIdx.y;
    const int ct = wave % QT, quarter = wave / QT;
    const int o0 = (int)blockIdx.x * QG + ct * 16, t0 = (int)blockIdx.z * (16 * MB), kq = quarter * K;
    const uint16_t* const wb = w + ((long)head * kRows + kKd) * m.wp + kq;
    const uint16_t* xp[MB];
#pragma unroll
    for (int r = 0; r < MB; ++r) {
        const int tl = min(t0 + 16 * r + (lane & 15), m.rows - 1);
        xp[r] = x + (long)tl * m.xr + (long)head * kLatent + kq + 8 * (lane >> 4);
    }
    v8f acc[MB];
#pragma unroll
    for (int r = 0; r < MB; ++r)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[r][e] = 0.0f;
    v8s a0[KC], b0[KC][MB], a1[KC], b1[KC][MB];
    auto load = [&](v8s (&a)[KC], v8s (&b)[KC][MB], int c) {
#pragma unroll
        for (int qq = 0; qq < KC; ++qq) {
            const int k0 = 16 * (c * KC + qq);
            a[qq] = kvp_wfrag<false, true>(wb, m.wp, o0, k0, lane);
#pragma unroll
            for (int r = 0; r < MB; ++r) b[qq][r] = kvp_ld8_f16<true>(xp[r] + k0);
        }
    };
    /* kvp_body's wload / xload, over one column tile a wave: the weight's fragments of the first
     * chunk on their own, so a chained launch can ask for them before the acquire. */
    auto wload = [&](v8s (&a)[KC], int c) {
#pragma unroll
        for (int qq = 0; qq < KC; ++qq) {
            const int k0 = 16 * (c * KC + qq);
            a[qq] = kvp_wfrag<false, true>(wb, m.wp, o0, k0, lane);
        }
    };
    auto xload = [&](v8s (&b)[KC][MB], int c) {
#pragma unroll
        for (int qq = 0; qq < KC; ++qq) {
            const int k0 = 16 * (c * KC + qq);
#pragma unroll
            for (int r = 0; r < MB; ++r) b[qq][r] = kvp_ld8_f16<true>(xp[r] + k0);
        }
    };
    auto step = [&](const v8s (&a)[KC], const v8s (&b)[KC][MB]) {
#pragma unroll
        for (int qq = 0; qq < KC; ++qq)
#pragma unroll
            for (int r = 0; r < MB; ++r) acc[r] = kvp_wmma(a[qq], b[qq][r], acc[r]);
    };
    /* Chained, the weight's first chunk goes out before the acquire and the tokens' after it, as
     * kvp_body's do (a static weight's bytes; see the note there), and for the same reason the wait
     * is the vector-cache one. */
    if constexpr (CH::on) {
        wload(a0, 0);
        r2d_chain_wait_vec();
        xload(b0, 0);
    } else {
        load(a0, b0, 0);
    }
#pragma unroll 1
    for (int c = 0; c < NCH; c += 2) {
        load(a1, b1, c + 1);
        step(a0, b0);
        if (c + 2 < NCH) load(a0, b0, c + 2);
        step(a1, b1);
    }
#pragma unroll
    for (int r = 0; r < MB; ++r) {
        if (r > 0) __syncthreads();
        const int tr0 = t0 + 16 * r;
#pragma unroll
        for (int e = 0; e < 8; ++e) part[quarter][ct][lane][e] = acc[r][e];
        __syncthreads();
        if (quarter == 0) {
            // lane l holds token tr0 + l % 16 at the group's columns 16 ct + 8 (l / 16) + e
            const int tt = lane & 15;
            const long t = tr0 + tt;
            const int cg = ct * 16 + 8 * (lane >> 4);
            const v8s gv = kvp_ld8<true>(g + min(t, (long)m.rows - 1) * m.gr + (long)head * kVd +
                                         (long)blockIdx.x * QG + cg);
            uint16_t o[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float v = part[0][ct][lane][e];
#pragma unroll
                for (int qq = 1; qq < S; ++qq) v += part[qq][ct][lane][e];
                o[e] = f32_to_bf16(v);
                o[e] = f32_to_bf16(bf16_to_f32(o[e]) * kvp_sigmoid(bf16_to_f32((uint16_t)gv[e])));
                ag[tt][cg + e] = o[e];
            }
            if (y && t < m.rows) {
                uint4 v;
                v.x = (uint32_t)o[0] | (uint32_t)o[1] << 16;
                v.y = (uint32_t)o[2] | (uint32_t)o[3] << 16;
                v.z = (uint32_t)o[4] | (uint32_t)o[5] << 16;
                v.w = (uint32_t)o[6] | (uint32_t)o[7] << 16;
                *(uint4*)(y + t * m.yr + (long)head * kVd + (long)blockIdx.x * QG + cg) = v;
            }
        }
        __syncthreads();
        if (wave < 16) {
            const long t = tr0 + wave;
            if (t < m.rows) {
                if constexpr (QG == 128) {
                    float v[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) v[j] = bf16_to_f32(ag[wave][lane * 4 + j]);
                    r2d_fwht_wave<128>(v, lane);
                    float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
                    mx = r2d_wave_max(mx);
                    const float s = mx > 0.0f ? mx * (1.0f / q8_top<true>()) : 1.0f;
                    if (lane == 0) sc[t * m.sr + head * 2 + blockIdx.x] = s;
                    *(uint32_t*)(q + t * m.qr + (long)head * kVd + (long)blockIdx.x * 128 + lane * 4) =
                        q8_pack4<true>(v[0], v[1], v[2], v[3], 1.0f / s);
                } else {
                    /* group=256: two 128-wide FWHT blocks sharing one 256-wide absmax scale */
                    float v0[4], v1[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        v0[j] = bf16_to_f32(ag[wave][lane * 4 + j]);
                        v1[j] = bf16_to_f32(ag[wave][128 + lane * 4 + j]);
                    }
                    r2d_fwht_wave<128>(v0, lane);
                    r2d_fwht_wave<128>(v1, lane);
                    float mx0 = fmaxf(fmaxf(fabsf(v0[0]), fabsf(v0[1])), fmaxf(fabsf(v0[2]), fabsf(v0[3])));
                    float mx1 = fmaxf(fmaxf(fabsf(v1[0]), fabsf(v1[1])), fmaxf(fabsf(v1[2]), fabsf(v1[3])));
                    float mx = r2d_wave_max(fmaxf(mx0, mx1));
                    const float s = mx > 0.0f ? mx * (1.0f / q8_top<true>()) : 1.0f;
                    if (lane == 0) sc[t * m.sr + head] = s;
                    const float inv_s = 1.0f / s;
                    signed char* const base = q + t * m.qr + (long)head * kVd;
                    *(uint32_t*)(base + lane * 4) = q8_pack4<true>(v0[0], v0[1], v0[2], v0[3], inv_s);
                    *(uint32_t*)(base + 128 + lane * 4) = q8_pack4<true>(v1[0], v1[1], v1[2], v1[3], inv_s);
                }
            }
        }
    }
}

template <int MB, typename CH, int QG = 128>
__global__ __launch_bounds__(kQThreads) void kv_expand_gate_quant(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, const uint16_t* __restrict__ g,
    signed char* __restrict__ q, float* __restrict__ sc, uint16_t* __restrict__ y, KvQuantMeta m) {
    kvq_body<MB, CH, QG>(x, w, g, q, sc, y, m);
    if constexpr (CH::on) r2d_chain_done();
}

/* Fast low-LDS streaming GEMV for mla_expand_gate_had_quant_i8g (M <= 16, group=128 or 256):
 * 16 waves/block (512 threads = 1 WGP / 2 CUs). Each wave computes QG/16 output columns (8 for
 * QG=128, 16 for QG=256) using the exact BF16->FP32 FMA order of kv_expand_gemv_kernel, holds
 * RT (1..4) rows of K=512 x in registers across all columns, double-buffers kv_b with col 0
 * prefetched before r2d_chain_wait_vec(), stages [RT][QG] gated bf16 in <=2 KiB LDS, then
 * runs in-register r2d_fwht_wave<128> + symmetric i8 quant (one wave per row).
 * Zero ds_bpermute_b32, zero flat_load, PRIV=0, bit-identical to kv_expand_gemv + had_quant_i8g. */
template <int RT, int QG, typename CH, int NW = 16, bool NT = false>
__global__ __launch_bounds__(NW * 32) void kv_expand_gate_quant_gemv_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, const uint16_t* __restrict__ g,
    signed char* __restrict__ q, float* __restrict__ sc, uint16_t* __restrict__ y, KvQuantMeta m) {
    typedef __attribute__((address_space(1))) const r2d_u32x4* g_u4;
    typedef __bf16 kv_bf162 __attribute__((ext_vector_type(2)));
    constexpr int kColsPerWave = QG / NW; /* 8 for (QG=128,NW=16) or (QG=256,NW=32); 16 for (256,16) */

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int head = (int)blockIdx.y;
    const int r0   = (int)blockIdx.z * RT;
    const int col0 = (int)blockIdx.x * QG;
    const int o_base = col0 + wave * kColsPerWave;

    auto ldW = [](const uint16_t* p) -> r2d_u32x4 {
        return NT ? __builtin_nontemporal_load((g_u4)p) : *(g_u4)p;
    };

    const uint16_t* const wh = w + ((long)head * kRows + kKd + o_base) * m.wp;
    /* Prefetch column 0 of static kv_b before r2d_chain_wait_vec(). */
    r2d_u32x4 w0 = ldW(wh + lane * 8);
    r2d_u32x4 w1 = ldW(wh + 256 + lane * 8);

    if constexpr (CH::on) r2d_chain_wait_vec();

    const uint16_t* const xh = x + (long)head * kLatent;
    r2d_u32x4 x0[RT], x1[RT];
#pragma unroll
    for (int i = 0; i < RT; ++i) {
        const int tg = (r0 + i < m.rows) ? (r0 + i) : (m.rows - 1);
        const uint16_t* const xr = xh + (long)tg * m.xr;
        x0[i] = *(g_u4)(xr + lane * 8);
        x1[i] = *(g_u4)(xr + 256 + lane * 8);
    }

    __shared__ uint16_t s_ag[RT][QG];

#pragma unroll 1
    for (int j = 0; j < kColsPerWave; ++j) {
        r2d_u32x4 nw0, nw1;
        if (j + 1 < kColsPerWave) {
            const uint16_t* const wn = wh + (long)(j + 1) * m.wp;
            nw0 = ldW(wn + lane * 8);
            nw1 = ldW(wn + 256 + lane * 8);
        }
        const kv_bf162* const wp0 = (const kv_bf162*)&w0;
        const kv_bf162* const wp1 = (const kv_bf162*)&w1;
        const int col_local = wave * kColsPerWave + j;
        const int o = col0 + col_local;
#pragma unroll
        for (int i = 0; i < RT; ++i) {
            const kv_bf162* const xp0 = (const kv_bf162*)&x0[i];
            const kv_bf162* const xp1 = (const kv_bf162*)&x1[i];
            float a = 0.0f;
#pragma unroll
            for (int p = 0; p < 4; ++p) a = r2d_fdot2_f32_bf16(xp0[p], wp0[p], a);
#pragma unroll
            for (int p = 0; p < 4; ++p) a = r2d_fdot2_f32_bf16(xp1[p], wp1[p], a);
            const float v = r2d_wave_sum(a);
            if (lane == 0 && r0 + i < m.rows) {
                const long t = r0 + i;
                uint16_t ob = f32_to_bf16(v);
                const uint16_t gv = g[t * m.gr + (long)head * kVd + o];
                ob = f32_to_bf16(bf16_to_f32(ob) * kvp_sigmoid(bf16_to_f32(gv)));
                s_ag[i][col_local] = ob;
                if (y) y[t * m.yr + (long)head * kVd + o] = ob;
            }
        }
        if (j + 1 < kColsPerWave) { w0 = nw0; w1 = nw1; }
    }
    __syncthreads();

    if (wave < RT) {
        const long t = r0 + wave;
        if (t < m.rows) {
            if constexpr (QG == 128) {
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = bf16_to_f32(s_ag[wave][lane * 4 + j]);
                r2d_fwht_wave<128>(v, lane);
                float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
                mx = r2d_wave_max(mx);
                const float s = mx > 0.0f ? mx * (1.0f / q8_top<true>()) : 1.0f;
                if (lane == 0) sc[t * m.sr + head * 2 + blockIdx.x] = s;
                *(uint32_t*)(q + t * m.qr + (long)head * kVd + (long)blockIdx.x * 128 + lane * 4) =
                    q8_pack4<true>(v[0], v[1], v[2], v[3], 1.0f / s);
            } else {
                float v0[4], v1[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v0[j] = bf16_to_f32(s_ag[wave][lane * 4 + j]);
                    v1[j] = bf16_to_f32(s_ag[wave][128 + lane * 4 + j]);
                }
                r2d_fwht_wave<128>(v0, lane);
                r2d_fwht_wave<128>(v1, lane);
                float mx0 = fmaxf(fmaxf(fabsf(v0[0]), fabsf(v0[1])), fmaxf(fabsf(v0[2]), fabsf(v0[3])));
                float mx1 = fmaxf(fmaxf(fabsf(v1[0]), fabsf(v1[1])), fmaxf(fabsf(v1[2]), fabsf(v1[3])));
                float mx = r2d_wave_max(fmaxf(mx0, mx1));
                const float s = mx > 0.0f ? mx * (1.0f / q8_top<true>()) : 1.0f;
                if (lane == 0) sc[t * m.sr + head] = s;
                const float inv_s = 1.0f / s;
                signed char* const base = q + t * m.qr + (long)head * kVd;
                *(uint32_t*)(base + lane * 4) = q8_pack4<true>(v0[0], v0[1], v0[2], v0[3], inv_s);
                *(uint32_t*)(base + 128 + lane * 4) = q8_pack4<true>(v1[0], v1[1], v1[2], v1[3], inv_s);
            }
        }
    }
    if constexpr (CH::on) r2d_chain_done();
}

/* The launch: grid (column blocks, heads, token groups of 16 MB). */
template <bool ABSORB, int MB, int NC, bool VEC, bool GATE, bool ROT, typename CH, int NW = 4>
int kvp_emit(RadStream s, unsigned heads, const uint16_t* x, const uint16_t* w, const uint16_t* g,
             uint16_t* y, const KvProjectMeta& m) {
    constexpr int OUT = ABSORB ? kLatent : kVd, PER = 16 * NC * (kvp_split<ABSORB>() == 1 ? NW : 1);
    static_assert(OUT % PER == 0, "the workgroups' column tiles divide the output");
    const unsigned groups = (unsigned)((m.rows + 16 * MB - 1) / (16 * MB));
    const unsigned thr = (unsigned)(ABSORB ? NW * 32 : kvp_threads(false));
    /* The heads axis is deliberately not stepped past the full-card cliff here:
     * measured 128-thread grids at 32 heads and a
     * full-card wave count at 0.998-1.001x the padded launch (seven interleaved kbench sessions
     * per arm, 24 shapes): a step here buys nothing measured. The window's exposure is the
     * kernel's, not the wave count's alone -- the 1024-thread quantiser launch below pays it. */
    return R2D_EMIT(s, (kv_project_wmma<ABSORB, MB, NC, VEC, GATE, ROT, CH, NW>),
                    dim3(OUT / PER, heads, groups), dim3(thr), 0, x, w, g, y, m);
}


typedef _Float16 kv_f16x2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float kv_fdot2(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(kv_f16x2, a),
                                  __builtin_bit_cast(kv_f16x2, b), c, false);
}

/* Fast native RDNA2 GEMV for decode (mode=absorb, M <= 8, aligned):
 * NW in {8, 16} waves split K=192 into NW chunks (24 or 12 K-rows/wave); each lane owns 4
 * contiguous output columns via address_space(1) global 64-bit loads. All PF = min(kChunk, 12)
 * rows of static kv_b are prefetched into VGPRs BEFORE r2d_chain_wait_vec() (100% of kv_b at
 * NW=16!). grid.z splits M=5..8 into 2x MR=4 slices to avoid 8-row VGPR/LDS bloat and double
 * active WGs. Parallel RB-row rolling epilogue keeps LDS <= 16 KiB with in-register WHT128. */
template <bool ROT, int MR_MAX, int NW, typename CH>
__global__ __launch_bounds__(NW * 32) void kv_absorb_gemv_vec_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ y, KvProjectMeta m) {
    typedef uint32_t kv_u32x2 __attribute__((ext_vector_type(2)));
    typedef __attribute__((address_space(1))) const kv_u32x2* kv_gu2;
    typedef __attribute__((address_space(1))) kv_u32x2* kv_gu2w;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int head = (int)blockIdx.y;
    const int r0 = (int)blockIdx.z * MR_MAX;
    const int n_r = min(MR_MAX, m.rows - r0);
    const int col0 = (int)blockIdx.x * 128;

    constexpr int kChunk = kKd / NW; /* 24 (NW=8) or 12 (NW=16) */
    constexpr int kPf = (kChunk <= 12) ? kChunk : 8;
    const int k_beg = wave * kChunk;
    const uint16_t* const wb = w + (long)head * kRows * m.wp + col0 + lane * 4;

    /* Prefetch static kv_b rows into VGPRs BEFORE r2d_chain_wait_vec() (100% at NW=16). */
    kv_u32x2 wpf[kPf];
#pragma unroll
    for (int p = 0; p < kPf; ++p)
        wpf[p] = *(kv_gu2)(wb + (long)(k_beg + p) * m.wp);
    if constexpr (CH::on) r2d_chain_wait_vec();
    if (n_r <= 0) {
        if constexpr (CH::on) r2d_chain_done();
        return;
    }

    __shared__ float sx[MR_MAX][kKd];
    for (int idx = tid; idx < n_r * kKd; idx += NW * 32) {
        const int r = idx / kKd, k = idx % kKd;
        sx[r][k] = bf16_to_f32(x[(long)(r0 + r) * m.xr + (long)head * m.xh + k]);
    }
    __syncthreads();

    float acc[MR_MAX][4];
#pragma unroll
    for (int r = 0; r < MR_MAX; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;

    auto mac_row = [&](int k, kv_u32x2 w4) {
        const float wf0 = bf16w_lo(w4[0]), wf1 = bf16w_hi(w4[0]);
        const float wf2 = bf16w_lo(w4[1]), wf3 = bf16w_hi(w4[1]);
#pragma unroll
        for (int r = 0; r < MR_MAX; ++r) {
            if (r < n_r) {
                const float xv = sx[r][k];
                acc[r][0] = fmaf(xv, wf0, acc[r][0]);
                acc[r][1] = fmaf(xv, wf1, acc[r][1]);
                acc[r][2] = fmaf(xv, wf2, acc[r][2]);
                acc[r][3] = fmaf(xv, wf3, acc[r][3]);
            }
        }
    };

#pragma unroll
    for (int p = 0; p < kPf; ++p) mac_row(k_beg + p, wpf[p]);
#pragma unroll 4
    for (int k = k_beg + kPf; k < k_beg + kChunk; ++k)
        mac_row(k, *(kv_gu2)(wb + (long)k * m.wp));

    constexpr int RB = (NW <= 8) ? (MR_MAX < 4 ? MR_MAX : 4) : (MR_MAX < 2 ? MR_MAX : 2);
    __shared__ float part[NW][RB][128];
    for (int rb = 0; rb < n_r; rb += RB) {
#pragma unroll
        for (int j = 0; j < RB; ++j) {
            if (rb + j < n_r) {
                float* const p = &part[wave][j][lane * 4];
                p[0] = acc[rb + j][0]; p[1] = acc[rb + j][1];
                p[2] = acc[rb + j][2]; p[3] = acc[rb + j][3];
            }
        }
        __syncthreads();
        if (wave < RB && rb + wave < n_r) {
            float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
            for (int wv = 0; wv < NW; ++wv) {
                v[0] += part[wv][wave][lane * 4 + 0];
                v[1] += part[wv][wave][lane * 4 + 1];
                v[2] += part[wv][wave][lane * 4 + 2];
                v[3] += part[wv][wave][lane * 4 + 3];
            }
            if constexpr (ROT) {
                r2d_fwht_wave<128>(v, lane);
#pragma unroll
                for (int c = 0; c < 4; ++c) v[c] *= 0.08838834764831845f;
            }
            const kv_u32x2 out4 = { bf16x2_rne(v[0], v[1]), bf16x2_rne(v[2], v[3]) };
            *(kv_gu2w)(y + (long)(r0 + rb + wave) * m.yr + (long)head * m.yh + col0 + lane * 4) = out4;
        }
        if (rb + RB < n_r) __syncthreads();
    }
    if constexpr (CH::on) r2d_chain_done();
}

/* Direct non-DPP v_dot2_f32_f16 tiled GEMM for mode=absorb (M > 8, aligned):
 * Replaces emulated DPP8 WMMA + load_tr_b128 (V=256, 236B spill, 768 ds_bpermute) with native
 * v_dot2_f32_f16, bank-free LDS staging (12.5 KiB), V <= 96, PRIV=0, and in-register WHT128. */
template <bool ROT, int BM, typename CH>
__global__ __launch_bounds__(BM * 4) void kv_absorb_tiled_fdot2_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ y, KvProjectMeta m) {
    static_assert(BM == 32 || BM == 64, "BM 32 (4 waves) or 64 (8 waves)");
    constexpr int NT = BM * 4;
    constexpr int NW = BM / 8;
    if constexpr (CH::on) r2d_chain_wait();

    __shared__ uint32_t sX[BM][18];
    __shared__ uint32_t sW[4][16][32];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int col0 = (int)blockIdx.x * 128;
    const int head = (int)blockIdx.y;
    const int t0 = (int)blockIdx.z * BM;
    const uint16_t* const wb = w + (long)head * kRows * m.wp + col0;

    float acc[8][4];
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;

    const int xr_row = tid >> 2;
    const int xr_c8 = (tid & 3) * 8;
    const int tg_load = min(t0 + xr_row, m.rows - 1);
    const uint16_t* const xp_load = x + (long)tg_load * m.xr + (long)head * m.xh + xr_c8;

    for (int kb = 0; kb < kKd; kb += 32) {
        /* 1. Stage X[BM][32] -> sX[BM][16 f16x2] */
        const uint4 xf = _hy4_bf16x8_to_f16x8(*(const uint4*)(xp_load + kb));
        uint32_t* const sxp = &sX[xr_row][(tid & 3) * 4];
        sxp[0] = xf.x; sxp[1] = xf.y; sxp[2] = xf.z; sxp[3] = xf.w;

        /* 2. Stage W[32][128] -> sW[4][16][32] (bank-free paired f16x2 along K) */
#pragma unroll
        for (int idx = tid; idx < 256; idx += NT) {
            const int k2 = idx >> 4;
            const int cg = (idx & 15) * 8;
            const int l0 = (idx & 15) * 2;
            const uint4 fl = _hy4_bf16x8_to_f16x8(*(const uint4*)(wb + (long)(kb + 2 * k2) * m.wp + cg));
            const uint4 fh = _hy4_bf16x8_to_f16x8(*(const uint4*)(wb + (long)(kb + 2 * k2 + 1) * m.wp + cg));
            sW[0][k2][l0]     = __builtin_amdgcn_perm(fh.x, fl.x, 0x05040100u);
            sW[1][k2][l0]     = __builtin_amdgcn_perm(fh.x, fl.x, 0x07060302u);
            sW[2][k2][l0]     = __builtin_amdgcn_perm(fh.y, fl.y, 0x05040100u);
            sW[3][k2][l0]     = __builtin_amdgcn_perm(fh.y, fl.y, 0x07060302u);
            sW[0][k2][l0 + 1] = __builtin_amdgcn_perm(fh.z, fl.z, 0x05040100u);
            sW[1][k2][l0 + 1] = __builtin_amdgcn_perm(fh.z, fl.z, 0x07060302u);
            sW[2][k2][l0 + 1] = __builtin_amdgcn_perm(fh.w, fl.w, 0x05040100u);
            sW[3][k2][l0 + 1] = __builtin_amdgcn_perm(fh.w, fl.w, 0x07060302u);
        }
        __syncthreads();

        /* 3. Compute 8x4 output tile via native v_dot2_f32_f16 */
        const int rw0 = wave * 8;
#pragma unroll
        for (int k2 = 0; k2 < 16; ++k2) {
            const uint32_t w0 = sW[0][k2][lane];
            const uint32_t w1 = sW[1][k2][lane];
            const uint32_t w2 = sW[2][k2][lane];
            const uint32_t w3 = sW[3][k2][lane];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const uint32_t xv = sX[rw0 + r][k2];
                acc[r][0] = kv_fdot2(xv, w0, acc[r][0]);
                acc[r][1] = kv_fdot2(xv, w1, acc[r][1]);
                acc[r][2] = kv_fdot2(xv, w2, acc[r][2]);
                acc[r][3] = kv_fdot2(xv, w3, acc[r][3]);
            }
        }
        __syncthreads();
    }

    const int rw0 = t0 + wave * 8;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int tg = rw0 + r;
        if (tg >= m.rows) break;
        if constexpr (ROT) {
            r2d_fwht_wave<128>(acc[r], lane);
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[r][c] *= 0.08838834764831845f;
        }
        const uint2 out4 = make_uint2(bf16x2_rne(acc[r][0], acc[r][1]),
                                      bf16x2_rne(acc[r][2], acc[r][3]));
        *(uint2*)(y + (long)tg * m.yr + (long)head * m.yh + col0 + lane * 4) = out4;
    }
    (void)NW;
    if constexpr (CH::on) r2d_chain_done();
}

/* Zero-LDS streaming GEMV for mode=expand / mla_expand_gate (M <= 16, aligned):
 * 8 waves/block (256 threads), 1 output column per wave (o = blockIdx.x * 8 + wave).
 * Each column of kv_b is K = 512 contiguous bf16 = just TWO 16-byte uint4 loads per lane!
 * When chained (CH::on), 100% of kv_b (w0, w1) is prefetched into VGPRs BEFORE r2d_chain_wait_vec(),
 * overlapping the entire 4 MiB weight read with the preceding attention kernel's tail. */
template <int MT, bool GATE, typename CH>
__global__ __launch_bounds__(256) void kv_expand_gemv_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ g, uint16_t* __restrict__ y, KvProjectMeta m) {
    typedef __attribute__((address_space(1))) const r2d_u32x4* g_u4;
    typedef __bf16 kv_bf162 __attribute__((ext_vector_type(2)));

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int o    = (int)blockIdx.x * 8 + wave;
    const int head = (int)blockIdx.y;

    /* 100% of the 512-wide weight row fits in two 16-byte vector registers per lane! */
    const uint16_t* const wo = w + ((long)head * kRows + kKd + o) * m.wp;
    const r2d_u32x4 w0 = *(g_u4)(wo + lane * 8);
    const r2d_u32x4 w1 = *(g_u4)(wo + 256 + lane * 8);

    if constexpr (CH::on) r2d_chain_wait_vec();

    const kv_bf162* const wp0 = (const kv_bf162*)&w0;
    const kv_bf162* const wp1 = (const kv_bf162*)&w1;
    const uint16_t* const xh  = x + (long)head * m.xh;

    /* Chunk rows in groups of at most 8 so MT=16 stays <= 96 VGPRs (8w/SIMD instead of 153 VGPRs
     * / 6w/SIMD) while keeping 100% of kv_b (w0, w1) resident in registers across both passes. */
    constexpr int CHUNK = (MT <= 8) ? MT : 8;
    constexpr int NPASS = (MT + CHUNK - 1) / CHUNK;
#pragma unroll 1
    for (int pass = 0; pass < NPASS; ++pass) {
        const int rbase = pass * CHUNK;
        float acc[CHUNK];
#pragma unroll
        for (int i = 0; i < CHUNK; ++i) {
            const int r = rbase + i;
            const int tg = r < m.rows ? r : m.rows - 1;
            const uint16_t* const xr = xh + (long)tg * m.xr;
            const r2d_u32x4 x0 = *(g_u4)(xr + lane * 8);
            const r2d_u32x4 x1 = *(g_u4)(xr + 256 + lane * 8);
            const kv_bf162* const xp0 = (const kv_bf162*)&x0;
            const kv_bf162* const xp1 = (const kv_bf162*)&x1;
            float a = 0.0f;
#pragma unroll
            for (int p = 0; p < 4; ++p) a = r2d_fdot2_f32_bf16(xp0[p], wp0[p], a);
#pragma unroll
            for (int p = 0; p < 4; ++p) a = r2d_fdot2_f32_bf16(xp1[p], wp1[p], a);
            acc[i] = a;
        }
#pragma unroll
        for (int i = 0; i < CHUNK; ++i) {
            const int r = rbase + i;
            if (r < m.rows) {
                const float v = r2d_wave_sum(acc[i]);
                if (lane == 0) {
                    uint16_t ob = f32_to_bf16(v);
                    if constexpr (GATE) {
                        const uint16_t gv = g[(long)r * m.gr + (long)head * kVd + o];
                        ob = f32_to_bf16(bf16_to_f32(ob) * kvp_sigmoid(bf16_to_f32(gv)));
                    }
                    y[(long)r * m.yr + (long)head * m.yh + o] = ob;
                }
            }
        }
    }
    if constexpr (CH::on) r2d_chain_done();
}

/* Fallback unaligned GEMV for decode (mode=absorb, M <= 8, !vec): zero ds_bpermute_b32. */
template <bool ROT, typename CH>
__global__ __launch_bounds__(128) void kv_absorb_gemv_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ y, KvProjectMeta m) {
    if constexpr (CH::on) r2d_chain_wait();
    const int tid = (int)threadIdx.x;
    const int head = (int)blockIdx.y;
    const int r0 = (int)blockIdx.z * 4;
    const int n_r = m.rows - r0 < 4 ? m.rows - r0 : 4;
    const int col0 = (int)blockIdx.x * 128;
    const int col = col0 + tid;

    __shared__ float sx[4][kKd];
    for (int r = 0; r < n_r; ++r) {
        const uint16_t* const xr = x + (long)(r0 + r) * m.xr + (long)head * m.xh;
        sx[r][tid] = bf16_to_f32(xr[tid]);
        if (tid < kKd - 128) sx[r][tid + 128] = bf16_to_f32(xr[tid + 128]);
    }
    __syncthreads();

    const uint16_t* const wb = w + (long)head * kRows * m.wp + col;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll 4
    for (int k = 0; k < kKd; ++k) {
        const float wv = bf16_to_f32(wb[(long)k * m.wp]);
#pragma unroll
        for (int r = 0; r < 4; ++r)
            if (r < n_r) acc[r] = fmaf(sx[r][k], wv, acc[r]);
    }

    if constexpr (ROT) {
        __shared__ float rw[128];
        const int lane = tid & 31;
        for (int r = 0; r < n_r; ++r) {
            float v = acc[r];
            { const float o = r2d_xor_lane<1>(v);  v = (lane & 1)  ? (o - v) : (v + o); }
            { const float o = r2d_xor_lane<2>(v);  v = (lane & 2)  ? (o - v) : (v + o); }
            { const float o = r2d_xor_lane<4>(v);  v = (lane & 4)  ? (o - v) : (v + o); }
            { const float o = r2d_xor_lane<8>(v);  v = (lane & 8)  ? (o - v) : (v + o); }
            { const float o = r2d_xor_lane<16>(v); v = (lane & 16) ? (o - v) : (v + o); }
            rw[tid] = v;
            __syncthreads();
            {
                const float o = rw[tid ^ 32];
                v = (tid & 32) ? (o - v) : (v + o);
            }
            __syncthreads();
            rw[tid] = v;
            __syncthreads();
            {
                const float o = rw[tid ^ 64];
                v = (tid & 64) ? (o - v) : (v + o);
            }
            __syncthreads();
            acc[r] = v * 0.08838834764831845f;
        }
    }

    for (int r = 0; r < n_r; ++r)
        y[(long)(r0 + r) * m.yr + (long)head * m.yh + col] = f32_to_bf16(acc[r]);
    if constexpr (CH::on) r2d_chain_done();
}

template <bool ABSORB, bool GATE>
int kvp_pick(RadStream s, unsigned heads, int mb, bool vec, bool chain, bool stage, bool rot,
             const uint16_t* x, const uint16_t* w, const uint16_t* g, uint16_t* y,
             const KvProjectMeta& m) {
    if constexpr (ABSORB && !GATE) {
        if (m.rows <= 8) {
            if (vec) {
#define R2D_KVA_EMIT(RT, MR, NW_, GZ)                                                              \
    return chain                                                                                   \
        ? R2D_EMIT(s, (kv_absorb_gemv_vec_kernel<RT, MR, NW_, r4dchain>),                          \
                   dim3(kLatent / 128, heads, (unsigned)(GZ)), dim3((NW_) * 32), 0, x, w, y, m)    \
        : R2D_EMIT(s, (kv_absorb_gemv_vec_kernel<RT, MR, NW_, R2dUnchained>),                      \
                   dim3(kLatent / 128, heads, (unsigned)(GZ)), dim3((NW_) * 32), 0, x, w, y, m)
                if (m.rows == 1) {
                    if (rot) R2D_KVA_EMIT(true,  1, 8, 1);
                    else     R2D_KVA_EMIT(false, 1, 8, 1);
                } else {
                    const unsigned gz = (m.rows <= 4) ? 1u : 2u;
                    if (heads <= 8) {
                        if (rot) R2D_KVA_EMIT(true,  4, 16, gz);
                        else     R2D_KVA_EMIT(false, 4, 16, gz);
                    } else {
                        if (rot) R2D_KVA_EMIT(true,  4, 8, gz);
                        else     R2D_KVA_EMIT(false, 4, 8, gz);
                    }
                }
#undef R2D_KVA_EMIT
            }
            const dim3 grid(kLatent / 128, heads, (unsigned)((m.rows + 3) / 4));
            if (rot) {
                return chain ? R2D_EMIT(s, (kv_absorb_gemv_kernel<true, r4dchain>), grid, dim3(128), 0, x, w, y, m)
                             : R2D_EMIT(s, (kv_absorb_gemv_kernel<true, R2dUnchained>), grid, dim3(128), 0, x, w, y, m);
            } else {
                return chain ? R2D_EMIT(s, (kv_absorb_gemv_kernel<false, r4dchain>), grid, dim3(128), 0, x, w, y, m)
                             : R2D_EMIT(s, (kv_absorb_gemv_kernel<false, R2dUnchained>), grid, dim3(128), 0, x, w, y, m);
            }
        }
        if (vec) {
            if (m.rows <= 64) {
                const dim3 grid(kLatent / 128, heads, (unsigned)((m.rows + 31) / 32));
                if (rot) {
                    return chain ? R2D_EMIT(s, (kv_absorb_tiled_fdot2_kernel<true, 32, r4dchain>), grid, dim3(128), 0, x, w, y, m)
                                 : R2D_EMIT(s, (kv_absorb_tiled_fdot2_kernel<true, 32, R2dUnchained>), grid, dim3(128), 0, x, w, y, m);
                } else {
                    return chain ? R2D_EMIT(s, (kv_absorb_tiled_fdot2_kernel<false, 32, r4dchain>), grid, dim3(128), 0, x, w, y, m)
                                 : R2D_EMIT(s, (kv_absorb_tiled_fdot2_kernel<false, 32, R2dUnchained>), grid, dim3(128), 0, x, w, y, m);
                }
            } else {
                const dim3 grid(kLatent / 128, heads, (unsigned)((m.rows + 63) / 64));
                if (rot) {
                    return R2D_EMIT(s, (kv_absorb_tiled_fdot2_kernel<true, 64, R2dUnchained>), grid, dim3(256), 0, x, w, y, m);
                } else {
                    return R2D_EMIT(s, (kv_absorb_tiled_fdot2_kernel<false, 64, R2dUnchained>), grid, dim3(256), 0, x, w, y, m);
                }
            }
        }
    }
    /* rotated frame: the absorb's epilogue rotates a 128-column block, which a wave holds
     * at eight column tiles (NC 8). At decode (M <= 16), NW=1 wave/WG spreads the 4 blocks across
     * 4*heads WGs (64/128 WGs instead of 16/32) and chains via r4dchain; at prefill (M > 16),
     * MB=2 halves kv_b HBM traffic without VGPR spills (208 VGPRs, KC=1). 100% byte-identical. */
    if constexpr (ABSORB) {
        if (rot) {
            if (!vec) return kvp_emit<true, 1, 8, false, GATE, true, R2dUnchained>(s, heads, x, w, g, y, m);
            if (m.rows <= 16) {
                return chain ? kvp_emit<true, 1, 8, true, GATE, true, r4dchain, 1>(s, heads, x, w, g, y, m)
                             : kvp_emit<true, 1, 8, true, GATE, true, R2dUnchained, 1>(s, heads, x, w, g, y, m);
            }
            return chain ? kvp_emit<true, 2, 8, true, GATE, true, r4dchain, 4>(s, heads, x, w, g, y, m)
                         : kvp_emit<true, 2, 8, true, GATE, true, R2dUnchained, 4>(s, heads, x, w, g, y, m);
        }
    }
    if constexpr (!ABSORB) {
        if (vec && m.rows <= 16) {
            const dim3 grid(kVd / 8, heads, 1);
#define R2D_KVE_GEMV(MTV)                                                                         \
            return chain                                                                          \
                ? R2D_EMIT(s, (kv_expand_gemv_kernel<MTV, GATE, r4dchain>), grid, dim3(256), 0,  \
                           x, w, g, y, m)                                                         \
                : R2D_EMIT(s, (kv_expand_gemv_kernel<MTV, GATE, R2dUnchained>), grid, dim3(256), \
                           0, x, w, g, y, m)
            if (m.rows == 1)      R2D_KVE_GEMV(1);
            else if (m.rows == 2) R2D_KVE_GEMV(2);
            else if (m.rows <= 4) R2D_KVE_GEMV(4);
            else if (m.rows <= 8) R2D_KVE_GEMV(8);
            else                  R2D_KVE_GEMV(16);
#undef R2D_KVE_GEMV
        }
    }
    if (!vec) return kvp_emit<ABSORB, 1, 1, false, GATE, false, R2dUnchained>(s, heads, x, w, g, y, m);
    if (chain) {
        switch (mb) {
            case 1: return kvp_emit<ABSORB, 1, 1, true, GATE, false, r4dchain>(s, heads, x, w, g, y, m);
            case 2: return kvp_emit<ABSORB, 2, 1, true, GATE, false, r4dchain>(s, heads, x, w, g, y, m);
            case 4: return kvp_emit<ABSORB, 4, 1, true, GATE, false, r4dchain>(s, heads, x, w, g, y, m);
            default: return kvp_emit<ABSORB, 8, 1, true, GATE, false, r4dchain>(s, heads, x, w, g, y, m);
        }
    }
    /* expand at four token tiles: the workgroup stages the tokens' block once for four column tiles */
    if constexpr (!ABSORB) {
        if (stage && mb == 4) return kvp_emit_staged<GATE>(s, heads, x, w, g, y, m);
    }
    /* absorb: two column tiles a wave past decode heights, half the token fragments' traffic;
     * expand's split workgroup takes one */
    if (!ABSORB || m.rows <= 16) {
        switch (mb) {
            case 1: return kvp_emit<ABSORB, 1, 1, true, GATE, false, R2dUnchained>(s, heads, x, w, g, y, m);
            case 2: return kvp_emit<ABSORB, 2, 1, true, GATE, false, R2dUnchained>(s, heads, x, w, g, y, m);
            case 4: return kvp_emit<ABSORB, 4, 1, true, GATE, false, R2dUnchained>(s, heads, x, w, g, y, m);
            default: return kvp_emit<ABSORB, 8, 1, true, GATE, false, R2dUnchained>(s, heads, x, w, g, y, m);
        }
    }
    if constexpr (ABSORB) {
        switch (mb) {
            case 1: return kvp_emit<true, 1, 2, true, GATE, false, R2dUnchained>(s, heads, x, w, g, y, m);
            case 2: return kvp_emit<true, 2, 2, true, GATE, false, R2dUnchained>(s, heads, x, w, g, y, m);
            case 4: return kvp_emit<true, 4, 2, true, GATE, false, R2dUnchained>(s, heads, x, w, g, y, m);
            /* eight token tiles take one column tile: two would need 256 VGPRs and spill */
            default: return kvp_emit<true, 8, 1, true, GATE, false, R2dUnchained>(s, heads, x, w, g, y, m);
        }
    }
    return R2D_NO(RAD_E_INVAL);
}

// One thread a chunk of C elements (8 for 16-byte accesses, 1 otherwise) of one (row, head): the
// k row's chunks, kvb's then k_rope's, then the v row's.
template <int C>
__global__ __launch_bounds__(256) void kv_split_kernel(
    const uint16_t* __restrict__ kvb, const uint16_t* __restrict__ kr, uint16_t* __restrict__ k,
    uint16_t* __restrict__ v, uint32_t N, uint32_t heads, uint32_t kd, uint32_t vd, uint32_t rd,
    uint64_t bp, uint64_t rp, uint64_t kp, uint64_t vp) {
    const uint32_t kc = (kd + rd) / C, vc = vd / C, per = kc + vc;
    const uint64_t g = (uint64_t)blockIdx.x * 256u + threadIdx.x;
    if (g >= (uint64_t)N * heads * per) return;
    const uint64_t rh = g / per;
    const uint32_t c = (uint32_t)(g % per), h = (uint32_t)(rh % heads);
    const uint64_t i = rh / heads;
    const uint16_t* src = kvb + i * bp + (uint64_t)h * (kd + vd);
    uint16_t* dst;
    const uint16_t* from;
    if (c < kc) {
        const uint32_t e = c * C;
        dst = k + i * kp + (uint64_t)h * (kd + rd) + e;
        from = e < kd ? src + e : kr + i * rp + (e - kd);
    } else {
        const uint32_t e = (c - kc) * C;
        dst = v + i * vp + (uint64_t)h * vd + e;
        from = src + kd + e;
    }
    if (C == 8) *(uint4*)dst = *(const uint4*)from;
    else        *dst = *from;
}

}  // namespace

/* The `mb` law (the row's tunable, 0 = this): one token tile a wave up to 16 rows, four past them,
 * so a prefill launch reads kv_b's block once for every 64 tokens (measured on the R9700 over 1, 2,
 * 4 and 8 at 8 to 64 heads and M 1 to 1024: four is the fastest or within a few percent of it
 * from 32 rows on, in both modes). Bit-neutral. */
static int kvp_mb(long long M, long long tuned) {
    if (tuned == 1 || tuned == 2 || tuned == 4 || tuned == 8) return (int)tuned;
    return M <= 16 ? 1 : 4;
}

/* mla_project_kv (gate null) and mla_expand_gate (gate the [M, heads * v_dim] logits). */
static int kvp_launch(const RadArgs* a, RadStream s, const RadTensor* x, const RadTensor* w,
                      const RadTensor* gt, const RadTensor* y, bool absorb) {
    if (x->dtype != RAD_BF16 || w->dtype != RAD_BF16 || y->dtype != RAD_BF16 ||
        (gt && gt->dtype != RAD_BF16))
        return R2D_NO(RAD_E_DTYPE);
    const long h = r2d_geti_or(a, "heads", 0);
    if (h < 1 || h > 64 || r2d_geti_or(a, "k_dim", 0) != kKd || r2d_geti_or(a, "v_dim", 0) != kVd ||
        r2d_geti_or(a, "latent_dim", 0) != kLatent)
        return R2D_NO(RAD_E_SHAPE);
    const long xw = absorb ? kKd : kLatent, yw = absorb ? kLatent : kVd;
    /* [M, heads * width] or [M, heads, width]: a token's heads are one row, a head a slice. */
    long long M = 0, My = 0, Mg = 0;
    const long long xr = r2d_rows_pitch(x, h * xw, &M), yr = r2d_rows_pitch(y, h * yw, &My);
    const long long gr = gt ? r2d_rows_pitch(gt, h * kVd, &Mg) : 0;
    if (xr < 0 || yr < 0 || gr < 0) return R2D_NO(RAD_E_STRIDE);
    if (M < 1 || M > 65535 || My != M || (gt && Mg != M)) return R2D_NO(RAD_E_SHAPE);
    if (w->rank != 2 || w->shape[0] != h * kRows || w->shape[1] != kLatent || w->stride[1] != 1 ||
        w->stride[0] < kLatent)
        return R2D_NO(RAD_E_SHAPE);
    const KvProjectMeta m{ (long)xr, xw, (long)w->stride[0], (long)yr, yw, (long)gr, (int)M };
    const auto* xp = (const uint16_t*)x->data;
    const auto* wp = (const uint16_t*)w->data;
    const auto* gp = gt ? (const uint16_t*)gt->data : nullptr;
    auto* yp = (uint16_t*)y->data;
    /* 16-byte fragments, load_tr's row pieces and 16-byte stores need every row on the grid */
    const bool vec = xr % 8 == 0 && yr % 8 == 0 && gr % 8 == 0 && m.wp % 8 == 0 &&
                     r2d_aligned(xp, 16) && r2d_aligned(wp, 16) && r2d_aligned(yp, 16) &&
                     (!gp || r2d_aligned(gp, 16));
    const int mb = kvp_mb(M, r2d_geti_or(a, "mb", 0));
    const bool chain = r2d_geti_or(a, "chain", 0) != 0 && M <= 64;
    /* `stage` 1 keeps kvp_body's expand (the A/B arm); 0 stages wherever the form allows */
    const bool stage = r2d_geti_or(a, "stage", 0) != 1;
    /* frame: `wht128` (the rotated latent cache) or `none` (the default). The expansion
     * takes it and cannot act on it: the sink un-rotated the latent before it wrote it. */
    const char* kvr = r2d_gets(a, "kv_rot");
    bool rot = false;
    if (kvr && *kvr && std::strcmp(kvr, "none")) {
        if (std::strcmp(kvr, "wht128")) return R2D_NO(RAD_E_SHAPE);
        rot = true;
    }
    const unsigned H = (unsigned)h;
    if (absorb) return kvp_pick<true, false>(s, H, mb, vec, chain, stage, rot, xp, wp, nullptr, yp, m);
    if (gp) return kvp_pick<false, true>(s, H, mb, vec, chain, stage, false, xp, wp, gp, yp, m);
    return kvp_pick<false, false>(s, H, mb, vec, chain, stage, false, xp, wp, nullptr, yp, m);
}

extern "C" int r2d_rad_mla_project_kv(const RadArgs* a, RadStream s) {
    const RadTensor* x = r2d_opt(a, 0);
    const RadTensor* w = r2d_opt(a, 1);
    const RadTensor* y = r2d_opt(a, 2);
    if (!x || !w || !y) return R2D_NO(RAD_E_INVAL);
    const char* mode = r2d_gets(a, "mode");
    const bool absorb = mode && !std::strcmp(mode, "absorb"),
               expand = mode && !std::strcmp(mode, "expand");
    if (!absorb && !expand) return R2D_NO(RAD_E_SHAPE);
    return kvp_launch(a, s, x, w, nullptr, y, absorb);
}

/* Operands: [0] x (the latent attention's output) [1] w (kv_b) [2] g (the gate's logits) [3] y */
extern "C" int r2d_rad_mla_expand_gate(const RadArgs* a, RadStream s) {
    const RadTensor *x = r2d_opt(a, 0), *w = r2d_opt(a, 1), *g = r2d_opt(a, 2), *y = r2d_opt(a, 3);
    if (!x || !w || !g || !y) return R2D_NO(RAD_E_INVAL);
    return kvp_launch(a, s, x, w, g, y, false);
}

/* Operands: [0] x (the latent attention's output) [1] w (kv_b) [2] g (the gate's logits) [3] q
 * (int8 [M, heads * v_dim]) [4] scale (f32 [M, heads * v_dim / 128]) [5] out_bf16? (the gated product,
 * [M, heads, v_dim] or [M, heads * v_dim]). */
extern "C" int r2d_rad_mla_expand_gate_had_quant_i8g(const RadArgs* a, RadStream s) {
    const RadTensor *x = r2d_opt(a, 0), *w = r2d_opt(a, 1), *g = r2d_opt(a, 2), *q = r2d_opt(a, 3),
                    *sc = r2d_opt(a, 4), *y = r2d_opt(a, 5);
    if (!x || !w || !g || !q || !sc) return R2D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || w->dtype != RAD_BF16 || g->dtype != RAD_BF16 || q->dtype != RAD_I8 ||
        sc->dtype != RAD_F32 || (y && y->dtype != RAD_BF16))
        return R2D_NO(RAD_E_DTYPE);
    const long h = r2d_geti_or(a, "heads", 0);
    const long grp = r2d_geti_or(a, "group", kQG);
    if (h < 1 || h > 64 || r2d_geti_or(a, "k_dim", 0) != kKd || r2d_geti_or(a, "v_dim", 0) != kVd ||
        r2d_geti_or(a, "latent_dim", 0) != kLatent || (grp != 128 && grp != 256))
        return R2D_NO(RAD_E_SHAPE);
    long long M = 0, Mg = 0, Mq = 0, Ms = 0, My = 0;
    const long long xr = r2d_rows_pitch(x, h * kLatent, &M), gr = r2d_rows_pitch(g, h * kVd, &Mg),
                    qr = r2d_rows_pitch(q, h * kVd, &Mq), sr = r2d_rows_pitch(sc, h * kVd / grp, &Ms),
                    yr = y ? r2d_rows_pitch(y, h * kVd, &My) : 0;
    if (xr < 0 || gr < 0 || qr < 0 || sr < 0 || yr < 0) return R2D_NO(RAD_E_STRIDE);
    if (M < 1 || M > 65535 || Mg != M || Mq != M || Ms != M || (y && My != M)) return R2D_NO(RAD_E_SHAPE);
    if (w->rank != 2 || w->shape[0] != h * kRows || w->shape[1] != kLatent || w->stride[1] != 1 ||
        w->stride[0] < kLatent)
        return R2D_NO(RAD_E_SHAPE);
    const auto* xp = (const uint16_t*)x->data;
    const auto* wp = (const uint16_t*)w->data;
    const auto* gp = (const uint16_t*)g->data;
    auto* yp = y ? (uint16_t*)y->data : nullptr;
    /* 16-byte fragments, load_tr's row pieces, 16-byte stores and the 4-byte code stores */
    if (xr % 8 || gr % 8 || yr % 8 || w->stride[0] % 8 || qr % 4 || !r2d_aligned(xp, 16) ||
        !r2d_aligned(wp, 16) || !r2d_aligned(gp, 16) || (yp && !r2d_aligned(yp, 16)) ||
        !r2d_aligned(q->data, 4))
        return R2D_NO(RAD_E_ALIGN);
    const KvQuantMeta m{ (long)xr, (long)w->stride[0], (long)gr, (long)qr, (long)sr, (long)yr, (int)M,
                         (int)h };
    /* At prefill heights (M > 64), MB=4 shares kv_b across 64 tokens per block (4x less
     * weight HBM traffic) while reusing the same 36 KiB LDS across token tiles. */
    const unsigned gx = (unsigned)(kVd / grp);
    const bool ch = r2d_geti_or(a, "chain", 0) != 0 && M <= 64;
    if (M <= 16) {
        /* RT=1 through M<=8 keeps kv_b (2-4 MiB) hot in L2/MALL across zt=M blocks while
         * halving VGPRs and saturating all 72 CUs (H=16 M=8: 43.8 -> 20.9 us, 2.09x!).
         * At M==1, NT streaming W loads preserve L2/MALL; for H<=8 group=256, 32w/blk (1024t)
         * doubles active CUs (10.4 -> 7.7 us). */
        const int rt = M <= 8 ? 1 : 2;
        const unsigned zt_g = (unsigned)((M + rt - 1) / rt);
        const dim3 grid_g(gx, (unsigned)h, zt_g);
#define KVQG_EMIT(RT_, QG_, NW_, NT_)                                                              \
    (ch ? R2D_EMIT(s, (kv_expand_gate_quant_gemv_kernel<RT_, QG_, r4dchain, NW_, NT_>), grid_g,    \
                   dim3((NW_) * 32), 0, xp, wp, gp, (signed char*)q->data, (float*)sc->data, yp, m)\
        : R2D_EMIT(s, (kv_expand_gate_quant_gemv_kernel<RT_, QG_, R2dUnchained, NW_, NT_>), grid_g,\
                   dim3((NW_) * 32), 0, xp, wp, gp, (signed char*)q->data, (float*)sc->data, yp, m))
        if (grp == 256) {
            if (M == 1) {
                if (h <= 8) return KVQG_EMIT(1, 256, 32, true);
                return KVQG_EMIT(1, 256, 16, true);
            }
            if (rt == 1) return KVQG_EMIT(1, 256, 16, false);
            return KVQG_EMIT(2, 256, 16, false);
        }
        if (M == 1) return KVQG_EMIT(1, 128, 16, true);
        if (rt == 1) return KVQG_EMIT(1, 128, 16, false);
        return KVQG_EMIT(2, 128, 16, false);
#undef KVQG_EMIT
    }
    if (M > 64) {
        const unsigned zt4 = (unsigned)((M + 63) / 64);
        const dim3 grid4(gx, r2d_cliff_rows((unsigned)h, gx * zt4, (unsigned)(kQThreads / 32)), zt4);
        if (grp == 256)
            return R2D_EMIT(s, (kv_expand_gate_quant<4, R2dUnchained, 256>), grid4, dim3(kQThreads), 0,
                            xp, wp, gp, (signed char*)q->data, (float*)sc->data, yp, m);
        return R2D_EMIT(s, (kv_expand_gate_quant<4, R2dUnchained, 128>), grid4, dim3(kQThreads), 0,
                        xp, wp, gp, (signed char*)q->data, (float*)sc->data, yp, m);
    }
    const unsigned zt = (unsigned)((M + 15) / 16);
    const dim3 grid(gx, r2d_cliff_rows((unsigned)h, gx * zt, (unsigned)(kQThreads / 32)), zt);
    if (grp == 256) {
        return ch ? R2D_EMIT(s, (kv_expand_gate_quant<1, r4dchain, 256>), grid, dim3(kQThreads), 0,
                             xp, wp, gp, (signed char*)q->data, (float*)sc->data, yp, m)
                  : R2D_EMIT(s, (kv_expand_gate_quant<1, R2dUnchained, 256>), grid, dim3(kQThreads), 0,
                             xp, wp, gp, (signed char*)q->data, (float*)sc->data, yp, m);
    }
    return ch ? R2D_EMIT(s, (kv_expand_gate_quant<1, r4dchain, 128>), grid, dim3(kQThreads), 0,
                         xp, wp, gp, (signed char*)q->data, (float*)sc->data, yp, m)
              : R2D_EMIT(s, (kv_expand_gate_quant<1, R2dUnchained, 128>), grid, dim3(kQThreads), 0,
                         xp, wp, gp, (signed char*)q->data, (float*)sc->data, yp, m);
}

extern "C" int r2d_rad_mla_kv_split(const RadArgs* a, RadStream s) {
    const RadTensor *kvb = r2d_opt(a, 0), *kr = r2d_opt(a, 1), *k = r2d_opt(a, 2),
                    *v = r2d_opt(a, 3);
    if (!kvb || !kr || !k || !v) return R2D_NO(RAD_E_INVAL);
    if (kvb->dtype != RAD_BF16 || kr->dtype != RAD_BF16 || k->dtype != RAD_BF16 ||
        v->dtype != RAD_BF16)
        return R2D_NO(RAD_E_DTYPE);
    const long long H = r2d_geti_or(a, "heads", 0), kd = r2d_geti_or(a, "k_dim", 0),
                    vd = r2d_geti_or(a, "v_dim", 0), rd = r2d_geti_or(a, "rope_dim", 0);
    long long kd_vd = 0, kd_rd = 0, h_kdvd = 0, h_kdrd = 0, h_vd = 0, kdrdvd = 0;
    if (H < 1 || kd < 1 || vd < 1 || rd < 1 ||
        !r2d_add_ok(kd, vd, &kd_vd) || !r2d_add_ok(kd, rd, &kd_rd) ||
        !r2d_add_ok(kd_vd, rd, &kdrdvd) ||
        !r2d_mul_ok(H, kd_vd, &h_kdvd) || !r2d_mul_ok(H, kd_rd, &h_kdrd) ||
        !r2d_mul_ok(H, vd, &h_vd))
        return R2D_NO(RAD_E_SHAPE);
    long long N = 0, Nr = 0, Nk = 0, Nv = 0;
    const long long bp = r2d_rows_pitch(kvb, h_kdvd, &N), rp = r2d_rows_pitch(kr, rd, &Nr),
                    kp = r2d_rows_pitch(k, h_kdrd, &Nk),
                    vp = r2d_rows_pitch(v, h_vd, &Nv);
    if (bp < 0 || rp < 0 || kp < 0 || vp < 0) return R2D_NO(RAD_E_STRIDE);
    if (N < 1 || Nr != N || Nk != N || Nv != N ||
        !r2d_u32_ok(N) || !r2d_u32_ok(H) || !r2d_u32_ok(kd) || !r2d_u32_ok(vd) || !r2d_u32_ok(rd))
        return R2D_NO(RAD_E_SHAPE);
    const bool vec = kd % 8 == 0 && vd % 8 == 0 && rd % 8 == 0 && bp % 8 == 0 && rp % 8 == 0 &&
                     kp % 8 == 0 && vp % 8 == 0 && r2d_aligned(kvb->data, 16) &&
                     r2d_aligned(kr->data, 16) && r2d_aligned(k->data, 16) &&
                     r2d_aligned(v->data, 16);
    const long long per = kdrdvd / (vec ? 8 : 1);
    long long total_ll = 0;
    if (!r2d_mul3_ok(N, H, per, &total_ll)) return R2D_NO(RAD_E_SHAPE);
    const unsigned long long blocks = (unsigned long long)(1 + (total_ll - 1) / 256);
    if (blocks > 0x7fffffffull) return R2D_NO(RAD_E_SHAPE);
#define R2D_KVS(C)                                                                               \
    R2D_EMIT(s, (kv_split_kernel<C>), dim3((uint32_t)blocks), dim3(256), 0,                      \
             (const uint16_t*)kvb->data, (const uint16_t*)kr->data, (uint16_t*)k->data,         \
             (uint16_t*)v->data, (uint32_t)N, (uint32_t)H, (uint32_t)kd, (uint32_t)vd,           \
             (uint32_t)rd, (uint64_t)bp, (uint64_t)rp, (uint64_t)kp, (uint64_t)vp)
    return vec ? R2D_KVS(8) : R2D_KVS(1);
#undef R2D_KVS
}
