// src/ds4/ds4_side.cu - DS4_ROUTE_SIDE=1: an expert half layer's routing and its shared expert side by side (ds4_side.cuh).
// The three steps of the routing (the router's dots; the picks; the missed experts' fetch) and the three of the shared
// expert (gate and up; the swiglu; the down) wait for the step before them, never for each other: three launches, each
// one step of both.  The bodies below are ds4_kernels.cu's and ds4_gguf.cu's kernels on an explicit block index (bk),
// the same operations in the same order: the same bits.
#include "ds4_side.cuh"

#include <cfloat>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <type_traits>

namespace strata::ds4 {
namespace {
constexpr int kWarps = 8, kThreads = 256;
__device__ __forceinline__ float bf16f(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }


__device__ __forceinline__ float warp_sum(float v) {
#if defined(STRATA_USE_HIP) && defined(__gfx906__)
    v += ds4_lane_swizzle<0x401f>(v);
    v += ds4_lane_swizzle<0x201f>(v);
    v += ds4_lane_swizzle<0x101f>(v);
    v += ds4_lane_dpp<0x4e>(v);
    v += ds4_lane_dpp<0xb1>(v);
    return v;
#else
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
#endif
}

__device__ __forceinline__ float4 gate_ld(const float* __restrict__ w, int c) { return ((const float4*) w)[c]; }
__device__ __forceinline__ float4 gate_ld(const uint16_t* __restrict__ w, int c) {
    const uint2 a = ((const uint2*) w)[c];
    return make_float4(bf16f((uint16_t) a.x), bf16f((uint16_t) (a.x >> 16)), bf16f((uint16_t) a.y),
                       bf16f((uint16_t) (a.y >> 16)));
}
// a decoded token's router row is 5120 values a warp: kGateLd of a lane's float4s are loaded before any is summed
// (the loads in flight, not one at a time), then summed in the order c = lane + 32 j as before - the same bits.  On
// AMD 4 (gfx1151: the router 52 -> 21 us with BF16 weights); NVIDIA keeps one at a time, the loop as it was
#if defined(STRATA_USE_HIP)
constexpr int kGateLd = 4;
#else
constexpr int kGateLd = 1;
#endif
template <typename TW>
__device__ __forceinline__ float gate_row(const TW* __restrict__ w, const float4* __restrict__ xv, int k4, int lane) {
    float acc = 0.0f;
    int c = lane;
    for (; c + 32 * (kGateLd - 1) < k4; c += 32 * kGateLd) {
        float4 a[kGateLd];
#pragma unroll
        for (int u = 0; u < kGateLd; ++u) a[u] = gate_ld(w, c + 32 * u);
#pragma unroll
        for (int u = 0; u < kGateLd; ++u) {
            const float4 b = xv[c + 32 * u];
            acc = fmaf(a[u].x, b.x, acc);
            acc = fmaf(a[u].y, b.y, acc);
            acc = fmaf(a[u].z, b.z, acc);
            acc = fmaf(a[u].w, b.w, acc);
        }
    }
    for (; c < k4; c += 32) {
        const float4 a = gate_ld(w, c), b = xv[c];
        acc = fmaf(a.x, b.x, acc);
        acc = fmaf(a.y, b.y, acc);
        acc = fmaf(a.z, b.z, acc);
        acc = fmaf(a.w, b.w, acc);
    }
    return warp_sum(acc);
}

struct BfJob {
    const void* w;
    size_t ld;          // values a row (BF16), bytes a row (MXFP4)
    const float* x;
    size_t xcs;
    float* y;
    size_t ycs;
    const float* bias;
    float alpha;
    int k, n, ncol;
    const int8_t* xq;   // (Q8_0: the activations rounded to int8, q8_quant's)
    const float* xd;
};
struct BfJobs {
    BfJob j[2];
};


constexpr size_t kQ8Bytes = 34;
template <int BB>
struct Fetch {
    static constexpr int W = (32 * BB / 4 + 31) / 32;   // words a lane
    uint32_t r[W];
    int n = 0;
    __device__ __forceinline__ void load(const uint8_t* row, int b0, int nbk) {
        const uint32_t* src = (const uint32_t*) (row + (size_t) b0 * BB);
        n = nbk * BB / 4;
#pragma unroll
        for (int j = 0; j < W; ++j) {
            const int i = (int) (threadIdx.x & 31) + 32 * j;
            r[j] = i < n ? src[i] : 0u;
        }
    }
    __device__ __forceinline__ void store(uint32_t* st) const {
        __syncwarp();   // (the lanes are done with the chunk before)
#pragma unroll
        for (int j = 0; j < W; ++j) {
            const int i = (int) (threadIdx.x & 31) + 32 * j;
            if (i < n) st[i] = r[j];
        }
        __syncwarp();
    }
};


// Q8_0 block i of a stage (34-byte blocks): its scale, its 32 int8 as 8 words
__device__ __forceinline__ float q8_words_s(const uint32_t* st, int i, int* v) {
    const int o = 34 * i, w = o >> 2, sh = (o & 3) * 8;
    uint32_t a[9];
#pragma unroll
    for (int j = 0; j < 9; ++j) a[j] = st[w + j];
    uint32_t sw[9];
#pragma unroll
    for (int j = 0; j < 8; ++j) sw[j] = __funnelshift_r(a[j], a[j + 1], sh);
    sw[8] = a[8] >> sh;
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = (int) __funnelshift_r(sw[j], sw[j + 1], 16);
    return __half2float(__ushort_as_half((uint16_t) (sw[0] & 0xffffu)));
}
__device__ __forceinline__ float q8_words_g(const uint8_t* __restrict__ p, int* v) {
#pragma unroll
    for (int j = 0; j < 8; ++j)
        v[j] = (int) ((uint32_t) p[2 + 4 * j] | (uint32_t) p[3 + 4 * j] << 8 | (uint32_t) p[4 + 4 * j] << 16 |
                      (uint32_t) p[5 + 4 * j] << 24);
    return __half2float(__ushort_as_half((uint16_t) (p[0] | p[1] << 8)));
}

// A full 32-block Q8_0 chunk occupies 68 uint4s. The 1280-wide tail has eight
// blocks (17 uint4s). q8_uniform checks the base, stride and shape of every job.
struct Q8Fetch16 {
    uint4 data[3];
    int n;
    __device__ __forceinline__ void load(const uint8_t* row, int b0, int nbk) {
        const auto* src = (const uint4*) (row + (size_t) b0 * kQ8Bytes);
        n = nbk * kQ8Bytes / 16;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int i = (threadIdx.x & 31) + 32 * j;
            if (i < n) data[j] = src[i];
        }
    }
    __device__ __forceinline__ void store(uint32_t* st) const {
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int i = (threadIdx.x & 31) + 32 * j;
            if (i < n) ((uint4*) st)[i] = data[j];
        }
        __syncwarp();
    }
};


template <int NC, bool ST, bool Full = false, bool Vector = false, int K = 0, int U = 1>
__device__ __forceinline__ void q8_mv_dev(const int3 bk, const int3 gd, const BfJobs& J, uint32_t (*stage)[32 * kQ8Bytes / 4]) {
    const BfJob& b = J.j[bk.y];
    const int row = bk.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= b.n) return;
    const uint8_t* w = (const uint8_t*) b.w + (size_t) row * b.ld;
    const int k = K ? K : b.k, nb = k / 32;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    std::conditional_t<Vector, Q8Fetch16, Fetch<kQ8Bytes>> F;
    if (ST) F.load(w, 0, min(32, nb));
#pragma unroll U
    for (int b0 = 0; b0 < nb; b0 += 32) {
        const int nbk = min(32, nb - b0), kb = b0 + lane;
        if (ST) {
            F.store(stage[threadIdx.x >> 5]);
            if (b0 + 32 < nb) F.load(w, b0 + 32, min(32, nb - b0 - 32));
        }
        if (lane >= nbk) continue;
        int v[8];
        const float dw = ST ? q8_words_s(stage[threadIdx.x >> 5], lane, v) : q8_words_g(w + (size_t) kb * kQ8Bytes, v);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (Full || c < b.ncol) {
                const int4* xp = (const int4*) (b.xq + (size_t) c * k + (size_t) kb * 32);
                const int4 xa = xp[0], xb = xp[1];
                int sum = __dp4a(v[0], xa.x, 0);
                sum = __dp4a(v[1], xa.y, sum);
                sum = __dp4a(v[2], xa.z, sum);
                sum = __dp4a(v[3], xa.w, sum);
                sum = __dp4a(v[4], xb.x, sum);
                sum = __dp4a(v[5], xb.y, sum);
                sum = __dp4a(v[6], xb.z, sum);
                sum = __dp4a(v[7], xb.w, sum);
                acc[c] = fmaf(dw * b.xd[(size_t) c * nb + kb], (float) sum, acc[c]);
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (Full || c < b.ncol) {
            const float v = warp_sum(acc[c]);
            if (lane == 0) b.y[c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
}
constexpr int kSubWarps = 4;
// q8_words_s in one funnel shift a word (__funnelshift_rc: the shift may be 32)
__device__ __forceinline__ float q8_words_1(const uint32_t* st, int i, int* v) {
    const int o = 34 * i, w = o >> 2, sh = (o & 3) * 8;   // (sh: 0 or 16)
    uint32_t a[9];
#pragma unroll
    for (int j = 0; j < 9; ++j) a[j] = st[w + j];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = (int) __funnelshift_rc(a[j], a[j + 1], sh + 16);
    return __half2float(__ushort_as_half((uint16_t) (a[0] >> sh)));
}
template <int NC, int K>
__device__ __forceinline__ void q8_sub_block(const BfJob& b, const uint32_t* st, int kb, float* acc) {
    int v[8];
    const float dw = q8_words_1(st, kb, v);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int4* xp = (const int4*) (b.xq + c * K + kb * 32);
        const int4 xa = xp[0], xb = xp[1];
        int sum = __dp4a(v[0], xa.x, 0);
        sum = __dp4a(v[1], xa.y, sum);
        sum = __dp4a(v[2], xa.z, sum);
        sum = __dp4a(v[3], xa.w, sum);
        sum = __dp4a(v[4], xb.x, sum);
        sum = __dp4a(v[5], xb.y, sum);
        sum = __dp4a(v[6], xb.z, sum);
        sum = __dp4a(v[7], xb.w, sum);
        acc[c] = fmaf(dw * b.xd[c * (K / 32) + kb], (float) sum, acc[c]);
    }
}

template <int NC, int K>
__device__ __forceinline__ void q8_sub_dev(const int3 bk, const int3 gd, const BfJobs& J, uint4* smem) {
    constexpr int NB = K / 32, U = NB * kQ8Bytes / 16;   // (blocks a row, its uint4s)
    static_assert(NB >= 8 && NB <= 48 && NB % 8 == 0, "two rows a warp: 8 to 48 blocks, whole uint4s");
    uint4 (*stage)[2 * U] = (uint4 (*)[2 * U]) smem;
    const BfJob& b = J.j[bk.y];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, sub = lane & 15, half = lane >> 4;
    const int row0 = (bk.x * kSubWarps + warp) * 2, row = row0 + half;
    if (row0 >= b.n) return;   // (the whole warp; an odd last row: its other half sums that row again, not written)
    const uint4* src = (const uint4*) ((const uint8_t*) b.w + (size_t) (row < b.n ? row : row0) * b.ld);
    uint4* own = stage[warp] + half * U;
#pragma unroll
    for (int i = 0; i < (U + 15) / 16; ++i) {
        const int j = i * 16 + sub;
        if (j < U) own[j] = src[j];
    }
    __syncwarp();
    float lo[NC], hi[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) lo[c] = hi[c] = 0.0f;
    const uint32_t* st = (const uint32_t*) own;
    if (sub < NB) q8_sub_block<NC, K>(b, st, sub, lo);
    if (sub + 16 < NB) q8_sub_block<NC, K>(b, st, sub + 16, hi);
    if (sub + 32 < NB) q8_sub_block<NC, K>(b, st, sub + 32, lo);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float v = lo[c] + hi[c];
#pragma unroll
        for (int d = 8; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
        if (sub == 0 && row < b.n) b.y[c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
    }
}
__device__ __forceinline__ int q8k_nearest(float fval) {   // ggml's nearest_int
    const float val = __fadd_rn(fval, 12582912.0f);
    int i;
    memcpy(&i, &val, 4);
    return (i & 0x007fffff) - 0x00400000;
}

template <bool kUnb>
__device__ __forceinline__ void q8k_quant_dev(const int3 bk, const float* __restrict__ x, size_t ldx, int k, int8_t* __restrict__ q,
                                               float* __restrict__ d, const float* __restrict__ dr) {
    __shared__ float s_am[8];
    __shared__ int s_at[8];
    const int r = bk.y, j = (int) threadIdx.x, lane = j & 31, w = j >> 5;
    const size_t at = (size_t) bk.x * 256 + (size_t) j;
    float v = x[(size_t) r * ldx + at];
    if (kUnb && dr != nullptr) v *= dr[at];
    float am = fabsf(v);
    int ix = j;   // (the first index of the largest magnitude: ties keep the lower one)
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float oa = __shfl_xor_sync(0xffffffffu, am, o);
        const int oi = __shfl_xor_sync(0xffffffffu, ix, o);
        if (oa > am || (oa == am && oi < ix)) am = oa, ix = oi;
    }
    if (lane == 0) s_am[w] = am, s_at[w] = ix;
    __syncthreads();
    if (j == 0) {
        for (int i = 1; i < 8; ++i)
            if (s_am[i] > s_am[0] || (s_am[i] == s_am[0] && s_at[i] < s_at[0])) s_am[0] = s_am[i], s_at[0] = s_at[i];
    }
    __syncthreads();
    const float amax = s_am[0];
    int8_t qv = 0;
    float dv = 0.0f;
    if (amax > 0.0f) {
        float mx = x[(size_t) r * ldx + (size_t) bk.x * 256 + (size_t) s_at[0]];
        if (kUnb && dr != nullptr) mx *= dr[(size_t) bk.x * 256 + (size_t) s_at[0]];
        const float iscale = __fdiv_rn(-127.0f, mx);
        qv = (int8_t) min(127, q8k_nearest(__fmul_rn(iscale, v)));
        dv = __fdiv_rn(1.0f, iscale);
    }
    q[(size_t) r * k + at] = qv;
    if (lane == 0) d[(size_t) r * (k / 32) + at / 32] = dv;
}
__device__ __forceinline__ void swiglu_q8_dev(const int3 bk, const int3 gd, const float* __restrict__ g, const float* __restrict__ u, int n, float lim,
                                 float* __restrict__ h, int8_t* __restrict__ q, float* __restrict__ qd) {
    const int i = bk.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = g[i], uv = u[i];
    if (lim > 0.0f) {
        gv = fminf(gv, lim);
        uv = fminf(fmaxf(uv, -lim), lim);
    }
    const float v = gv / (1.0f + expf(-gv)) * uv;
    h[i] = v;
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float sc = am / 127.0f;
    q[i] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
    if ((threadIdx.x & 31) == 0) qd[i / 32] = sc;
}
__device__ __forceinline__ unsigned route_keep(const float* sc, const int* pick, int k, float s, float rs_w, int rs_k,
                                               float& s_keep) {
    unsigned m = (k >= 32) ? 0xffffffffu : ((1u << k) - 1u);
    s_keep = s;
    if ((rs_w <= 0.0f && rs_k <= 0) || k < 2) return m;
    m = 0u;
    float sk = 0.0f;
    for (int r = 0; r < k; ++r) {
        const float v = sc[pick[r]];
        int rank = 0;
        for (int q = 0; q < k; ++q) {
            const float u = sc[pick[q]];
            rank += (q != r) && (u > v || (u == v && q < r));
        }
        const bool keep = rank == 0 || ((rs_k <= 0 || rank < rs_k) && !(rs_w > 0.0f && v < rs_w * s));
        if (keep) m |= 1u << r, sk += v;
    }
    s_keep = sk;
    return m;
}


__device__ void route_rank_384(const float* sel, int E, int k, int* out) {
    const int e = threadIdx.x, wb = e & ~31;
    if (e < k) out[e] = -1;
    __syncthreads();
    if (e < E) {
        const float v = sel[e];
        int r0 = 0, r1 = 0, r2 = 0, r3 = 0;
        const float4* s4 = (const float4*) sel;
#pragma unroll 4
        for (int q = 0; q < wb / 4; ++q) {
            const float4 o = s4[q];
            r0 += o.x >= v;
            r1 += o.y >= v;
            r2 += o.z >= v;
            r3 += o.w >= v;
        }
#pragma unroll
        for (int j = wb; j < wb + 32; ++j) {
            const float o = sel[j];
            r0 += (o > v) | ((o == v) & (j < e));
        }
#pragma unroll 4
        for (int q = (wb + 32) / 4; q < E / 4; ++q) {
            const float4 o = s4[q];
            r0 += o.x > v;
            r1 += o.y > v;
            r2 += o.z > v;
            r3 += o.w > v;
        }
        const int r = r0 + r1 + r2 + r3;
        if (r < k) out[r] = e;
    }
    __syncthreads();
}


template <bool Rank>
__device__ __forceinline__ void route_dev(const int3 bk, const int3 gd, const float* __restrict__ logits,
                                                            const float* __restrict__ bias, int n, int k,
                                                            float route_scale, const unsigned long long* __restrict__ vram,
                                                            const float* __restrict__ x, int dim, int* idx, float* w,
                                                            unsigned long long* plan_ptr, Req* req,
                                                            const float* __restrict__ bias_vl, unsigned vl,
                                                            int* cpu_any, float rs_w, int rs_k, float rs_b, float rs_btop) {
    __shared__ float sc[1024], bs[1024];
    __shared__ __align__(16) float scores[Rank ? 384 : 1];
    int valid = 1;
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ int pick[16];
    __shared__ int on_cpu;
    const int t = bk.x;
    logits += (size_t) t * 1024;
    if (bias_vl != nullptr && ((vl >> t) & 1u)) bias = bias_vl;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float l = logits[i];
        const float sp = l > 20.0f ? l : log1pf(expf(l));
        sc[i] = sqrtf(sp);
        // (Phase 8T) the resident bias, and (8AB) a separate penalty for the first pick: applied a selection round at
        // a time below, so the router's own top expert can be kept while the lower slots are held to VRAM.
        bs[i] = sc[i] + bias[i];
        if constexpr (Rank) {
            const float adjusted = bs[i] - ((rs_b > 0.0f && vram[i] == 0ull) ? rs_b : 0.0f);
            scores[i] = adjusted;
            valid &= isfinite(adjusted) && adjusted > -FLT_MAX;
        }
    }
    bool ready = false;
    if constexpr (Rank) ready = __syncthreads_and(valid);
    else __syncthreads();
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    unsigned nf = 0u;   // (thread 0's: the picks that found no finite score)
    if (ready) {
        route_rank_384(scores, n, k, pick);
    } else {
        for (int r = 0; r < k; ++r) {
            const float fr = (r == 0) ? rs_btop : rs_b;
            float best = -FLT_MAX;
            int bix = 0x7fffffff;
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                const float v = bs[i] - ((fr > 0.0f && vram != nullptr && vram[i] == 0ull) ? fr : 0.0f);
                if (v > best || (v == best && i < bix)) best = v, bix = i;
            }
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bix, o);
                if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
            }
            if (lane == 0) bv[wp] = best, bi[wp] = bix;
            __syncthreads();
            if (threadIdx.x == 0) {
                float b = -FLT_MAX;
                int ix = 0x7fffffff;
                for (int q = 0; q < (int) (blockDim.x >> 5); ++q)
                    if (bv[q] > b || (bv[q] == b && bi[q] < ix)) b = bv[q], ix = bi[q];
                if (ix >= n) ix = 0, nf |= 1u << r;   // (no finite score left in the row: a pick in bounds, no weight)
                pick[r] = ix;
                bs[ix] = -FLT_MAX;
            }
            __syncthreads();
        }
    }
    if (ready) {
        const int r = threadIdx.x;
        if (r < 32) {
            float s = 0.0f;
            for (int q = 0; q < k; ++q) s += sc[pick[q]];
            const int id = r < k ? pick[r] : 0;
            const unsigned long long ptr = r < k ? vram[id] : 0ull;
            const bool cpu = __any_sync(0xffffffffu, r < k && ptr == 0ull);
            if (r < k) {
                const float wv = sc[id] / (s + 1e-20f) * route_scale;
                idx[(size_t) t * kPicks + r] = id;
                w[(size_t) t * kPicks + r] = wv;
                plan_ptr[(size_t) t * kPicks + r] = ptr;
                if (req != nullptr) {
                    req->ids[t][r] = id;
                    req->w[t][r] = wv;
                }
            }
            if (r == 0) {
                on_cpu = cpu; if (req != nullptr) req->ahead[t][0] = cpu;
                if (cpu && cpu_any != nullptr) atomicOr(cpu_any, 1);
            }
        }
    } else if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int r = 0; r < k; ++r) s += ((nf >> r) & 1u) ? 0.0f : sc[pick[r]];
        int cpu = 0;
        float sk;
        const unsigned keep = route_keep(sc, pick, k, s, rs_w, rs_k, sk) & ~nf;   // (a pick with no score: dropped)
        for (int r = 0; r < k; ++r) {
            const bool kept = (keep >> r) & 1u;   // (a dropped pick: no weight, off the device, not on the CPU lane)
            const float wv = kept ? sc[pick[r]] / (sk + 1e-20f) * route_scale : 0.0f;
            idx[(size_t) t * kPicks + r] = pick[r];
            w[(size_t) t * kPicks + r] = wv;
            plan_ptr[(size_t) t * kPicks + r] = kept ? vram[pick[r]] : 0ull;
            cpu |= kept && vram[pick[r]] == 0ull;
            if (req != nullptr) {
                req->ids[t][r] = kept ? pick[r] : -1;
                req->w[t][r] = wv;
            }
        }
        on_cpu = cpu; if (req != nullptr) req->ahead[t][0] = cpu;
        if (cpu && cpu_any != nullptr) atomicOr(cpu_any, 1);
    }
    // the token's FFN input to the host only where the CPU lane reads it (a pick of its on the CPU lane): each row
    // 20 KB over PCIe, where most windows have none
    __syncthreads();
    if (req != nullptr && on_cpu)
        for (int i = threadIdx.x; i < dim; i += blockDim.x) req->x[t][i] = x[(size_t) t * dim + i];
}
constexpr int kMissWarps = 4, kMissPiece = 2048;
__device__ __forceinline__ void miss_copy(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int width,
                                          uint8_t* buf, int lane) {
    const uintptr_t s = (uintptr_t) src, a = s & ~(uintptr_t) 15;
    const int off = (int) (s - a);
    const uint4* g = reinterpret_cast<const uint4*>(a);
    if (off == 0 && ((uintptr_t) dst & 15) == 0 && (width & 15) == 0) {
        for (int i = lane; i < width / 16; i += 32) reinterpret_cast<uint4*>(dst)[i] = g[i];
        return;
    }
    const int nv = (off + width + 15) / 16;
    uint4* b = reinterpret_cast<uint4*>(buf);
    for (int i = lane; i < nv; i += 32) b[i] = g[i];
    __syncwarp();
    if (((off | width) & 1) == 0 && ((uintptr_t) dst & 1) == 0) {
        for (int i = lane; i < width / 2; i += 32)
            reinterpret_cast<uint16_t*>(dst)[i] = *reinterpret_cast<const uint16_t*>(buf + off + 2 * i);
    } else {
        for (int i = lane; i < width; i += 32) dst[i] = buf[off + i];
    }
    __syncwarp();
}

__device__ __forceinline__ void miss_dev(const int3 bk, const int3 gd, const MissFetch& a, uint4* smem) {
    uint8_t (*buf)[kMissPiece + 32] = (uint8_t (*)[kMissPiece + 32]) smem;
    __shared__ unsigned long long src[kWin * kPicks];
    __shared__ int n;
    if (threadIdx.x == 0) {
        int ids[kWin * kPicks], m = 0;
        for (int t = 0; t < a.T; ++t)
            for (int i = 0; i < a.k; ++i) {
                const int q = t * kPicks + i, e = a.idx[q];
                const unsigned long long h = a.htab[e];
                if (h == 0ull || a.w[q] == 0.0f) continue;
                int j = 0;
                while (j < m && ids[j] != e) ++j;
                if (j == m) {
                    if (m >= a.cap) continue;
                    ids[m] = e;
                    src[m++] = h;
                }
                if (bk.x == 0) a.plan_ptr[q] = (unsigned long long) (a.scratch + (size_t) j * a.stride);
            }
        n = m;
    }
    __syncthreads();
    if (n == 0) return;
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int np = (int) ((a.gu_bytes + kMissPiece - 1) / kMissPiece), per = 2 * np + a.rows;
    for (int q = bk.x * kMissWarps + w; q < n * per; q += gd.x * kMissWarps) {
        const int j = q / per, r = q % per;
        const uint8_t* h = reinterpret_cast<const uint8_t*>(src[j]);
        uint8_t* d = a.scratch + (size_t) j * a.stride;
        if (r < 2 * np) {
            const int m = r / np;
            const size_t o = (size_t) (r % np) * kMissPiece;
            miss_copy(h + a.src[m] + o, d + a.dst[m] + o, (int) (a.gu_bytes - o < kMissPiece ? a.gu_bytes - o : kMissPiece),
                      buf[w], lane);
        } else {
            const size_t row = (size_t) (r - 2 * np);
            miss_copy(h + a.src[2] + row * a.down_pitch, d + a.dst[2] + row * a.down_width, (int) a.down_width, buf[w], lane);
        }
    }
}

// 256 threads a block: the shared gate and up (jb blocks a job; 0: not here), the router's rows (rb a token), x's Q8_K
// rounding for the routed experts (kb a token; 0: not here)
struct SideA {
    BfJobs J;
    const uint16_t* W;
    const float* x;
    float* logits;
    int8_t* q8k;
    float* q8kd;
    int n, dim, T, jb, rb, kb;
};
template <int NC, int U>
__global__ void __launch_bounds__(kThreads) side_a_kernel(const SideA a) {
    __shared__ __align__(16) uint32_t stage[kWarps][32 * kQ8Bytes / 4];
    int b = blockIdx.x;
    if (b < 2 * a.jb) {
        q8_mv_dev<NC, true, true, true, 5120, U>(make_int3(b % a.jb, b / a.jb, 0), make_int3(a.jb, 2, 1), a.J, stage);
        return;
    }
    b -= 2 * a.jb;
    if (b < a.rb * a.T) {
        const int t = b / a.rb, row = (b % a.rb) * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
        if (row >= a.n) return;
        const float v = gate_row(a.W + (size_t) row * a.dim, (const float4*) (a.x + (size_t) t * a.dim), a.dim / 4, lane);
        if (lane == 0) a.logits[(size_t) t * 1024 + row] = v;
        return;
    }
    b -= a.rb * a.T;
    q8k_quant_dev<false>(make_int3(b % a.kb, b / a.kb, 0), a.x, (size_t) a.dim, a.dim, a.q8k, a.q8kd, nullptr);
}
// 512 threads: the picks, a block a token (the request, if any, into its copy on the device), and the swiglu's blocks
struct SideB {
    const float *logits, *bias;
    const unsigned long long* vram;
    const float* x;
    int* idx;
    float* w;
    unsigned long long* plan;
    Req* dreq;
    int* cpu_any;
    const float *g, *u;
    float* h;
    int8_t* q;
    float* qd;
    float route_scale, rs_b, lim;
    int n, k, T, dim, ns;
};
__global__ void __launch_bounds__(512) side_b_kernel(const SideB a) {
    if ((int) blockIdx.x >= a.T) {
        swiglu_q8_dev(make_int3(blockIdx.x - a.T, 0, 0), make_int3(0, 0, 0), a.g, a.u, a.ns, a.lim, a.h, a.q, a.qd);
        return;
    }
    route_dev<true>(make_int3(blockIdx.x, 0, 0), make_int3(a.T, 1, 1), a.logits, a.bias, a.n, a.k, a.route_scale, a.vram,
                    a.x, a.dim, a.idx, a.w, a.plan, a.dreq, nullptr, 0u, a.cpu_any, 0.0f, 0, a.rs_b, a.rs_b);
}
// the lead's request from its copy on the device into the mailbox, and publish_kernel's answer for a window with no pick
// on the CPU lane: every field first, one system-wide fence, then the sequences
struct SidePub {
    const Req* src;
    Req* req;
    Resp* resp;
    int* cpu_any;
    const unsigned* host_done;
    unsigned seq;
    int T, k, dim;
};
__device__ void side_publish(const SidePub& p) {
    const int j = threadIdx.x, n = blockDim.x;
    const bool ask = j == 0 && p.resp != nullptr;
    const unsigned done = ask ? *(volatile const unsigned*) p.host_done : 0u;
    const int any = ask ? *p.cpu_any : 0;
    for (int q = j; q < p.T * kPicks; q += n) {
        const int t = q / kPicks, i = q % kPicks;
        if (i < p.k) p.req->ids[t][i] = p.src->ids[t][i], p.req->w[t][i] = p.src->w[t][i];
    }
    for (int t = 0; t < p.T; ++t)   // (route_dev left in ahead[t][0] whether token t has a pick outside VRAM)
        if (p.src->ahead[t][0])
            for (int i = j; i < p.dim; i += n) p.req->x[t][i] = p.src->x[t][i];
    if (j == 0) p.req->na[0] = 0, p.req->na[1] = 0, p.req->T = p.T;
    const bool answer = ask && !any && (int) (p.seq - done) < kRing / 2;
    if (answer)
        for (int t = 0; t < p.T; ++t) p.resp->cpu[t] = 0, p.resp->pmask[t] = 0;
    if (ask) *p.cpu_any = 0;
    __threadfence_system();
    __syncthreads();
    if (j != 0) return;
    *(volatile unsigned*) &p.req->seq = p.seq;
    if (answer) *(volatile unsigned*) &p.resp->seq = p.seq;
}
// 128 threads: the missed experts' fetch (mb blocks), the shared down (db), the lead's request (the last block)
struct SideC {
    BfJobs J;
    MissFetch f;
    SidePub p;
    int mb, db;
};
template <int NC, int K>
__global__ void __launch_bounds__(kMissWarps * 32) side_c_kernel(const SideC a) {
    static_assert(kMissWarps == kSubWarps, "one block size");
    __shared__ __align__(16) uint4 smem[kMissWarps * (kMissPiece + 32) / 16];
    static_assert(sizeof(uint4) * kSubWarps * 2 * (K / 32 * 34 / 16) <= sizeof(smem), "the down's rows fit the fetch's buffer");
    const int b = blockIdx.x;
    if (b < a.mb) miss_dev(make_int3(b, 0, 0), make_int3(a.mb, 1, 1), a.f, smem);
    else if (b < a.mb + a.db) q8_sub_dev<NC, K>(make_int3(b - a.mb, 0, 0), make_int3(a.db, 1, 1), a.J, smem);
    else side_publish(a.p);
}

template <int NC>
bool side_launch(const SideArgs& a, cudaStream_t s) {
    const int F = a.ff, jb = F > 0 ? (F + kWarps - 1) / kWarps : 0;
    SideA A{};
    A.W = a.gate, A.x = a.x, A.logits = a.logits, A.q8k = a.q8k, A.q8kd = a.q8kd;
    A.n = a.n, A.dim = a.dim, A.T = a.T, A.jb = jb, A.rb = (a.n + kWarps - 1) / kWarps;
    A.kb = a.q8k != nullptr ? a.dim / 256 : 0;
    for (int i = 0; i < 2; ++i) {
        BfJob& j = A.J.j[i];
        j.w = i ? a.w_up : a.w_gate, j.ld = (size_t) a.dim / 32 * kQ8Bytes, j.x = a.x, j.xcs = (size_t) a.dim;
        j.y = i ? a.su : a.sg, j.ycs = (size_t) F, j.alpha = 1.0f;
        j.k = a.dim, j.n = F, j.ncol = a.T, j.xq = a.xq, j.xd = a.xd;
    }
    side_a_kernel<NC, (NC <= 4 ? 2 : 5)><<<2 * A.jb + a.T * (A.rb + A.kb), kThreads, 0, s>>>(A);
    if (cudaGetLastError() != cudaSuccess) return false;   // (nothing published: no request to answer)
    SideB B{};
    B.logits = a.logits, B.bias = a.bias, B.vram = a.vram, B.x = a.x, B.idx = a.idx, B.w = a.w, B.plan = a.plan;
    B.dreq = a.req != nullptr ? a.dreq : nullptr, B.cpu_any = a.req != nullptr && a.resp != nullptr ? a.cpu_any : nullptr;
    B.g = a.sg, B.u = a.su, B.h = a.sh, B.q = a.shq, B.qd = a.shd, B.route_scale = a.route_scale, B.rs_b = a.rs_b;
    B.lim = a.lim, B.n = a.n, B.k = a.k, B.T = a.T, B.dim = a.dim, B.ns = a.T * F;
    side_b_kernel<<<a.T + (B.ns + 511) / 512, 512, 0, s>>>(B);
    if (cudaGetLastError() != cudaSuccess) return false;
    SideC C{};
    C.mb = a.miss_blocks, C.f = a.miss, C.db = F > 0 ? (a.dim + 2 * kSubWarps - 1) / (2 * kSubWarps) : 0;
    BfJob& j = C.J.j[0];
    j.w = a.w_down, j.ld = (size_t) F / 32 * kQ8Bytes, j.x = a.sh, j.xcs = (size_t) F, j.y = a.out, j.ycs = (size_t) a.dim;
    j.alpha = 1.0f, j.k = F, j.n = a.dim, j.ncol = a.T, j.xq = a.shq, j.xd = a.shd;
    C.p.src = a.dreq, C.p.req = a.req, C.p.resp = B.cpu_any != nullptr ? a.resp : nullptr, C.p.cpu_any = a.cpu_any;
    C.p.host_done = a.host_done, C.p.seq = a.seq, C.p.T = a.T, C.p.k = a.k, C.p.dim = a.dim;
    const int blocks = C.mb + C.db + (a.req != nullptr ? 1 : 0);
    if (blocks == 0) return true;
    if (F == 256) side_c_kernel<NC, 256><<<blocks, kMissWarps * 32, 0, s>>>(C);
    else if (F == 768) side_c_kernel<NC, 768><<<blocks, kMissWarps * 32, 0, s>>>(C);
    else side_c_kernel<NC, 512><<<blocks, kMissWarps * 32, 0, s>>>(C);
    return cudaGetLastError() == cudaSuccess;
}
}  // namespace

bool side_covers(const SideArgs& a) {
    const auto al = [](const void* p) { return p != nullptr && ((uintptr_t) p & 15u) == 0; };
    if (a.T < 1 || a.T > kSideRows || a.dim != 5120 || a.n != 384 || a.k != 6 || a.gate == nullptr || a.vram == nullptr ||
        ((uintptr_t) a.x & 15u) != 0 || (a.req != nullptr && a.dreq == nullptr))
        return false;
    if (a.miss_blocks > 0 && (a.miss.T != a.T || a.miss.k != a.k || a.miss.down_width == 0 ||
                              a.miss.down_width > (size_t) kMissPiece))
        return false;
    return a.ff == 0 || ((a.ff == 256 || a.ff == 512 || a.ff == 768) && al(a.w_gate) && al(a.w_up) && al(a.w_down) &&
                         a.xq != nullptr && a.shq != nullptr);
}
bool side_run(const SideArgs& a, cudaStream_t s) {
    switch (a.T) {
        case 1: return side_launch<1>(a, s);
        case 2: return side_launch<2>(a, s);
        case 3: return side_launch<3>(a, s);
        case 4: return side_launch<4>(a, s);
        case 5: return side_launch<5>(a, s);
        case 6: return side_launch<6>(a, s);
    }
    return false;
}
}  // namespace strata::ds4
