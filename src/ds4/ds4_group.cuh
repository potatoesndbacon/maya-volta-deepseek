// TP4, short decode windows. Included only from ds4_model.cu.
#pragma once
#include "strata/kernels/glm_fast.hpp"
#include <cuda_runtime.h>

#if !defined(STRATA_USE_HIP)
namespace strata::ds4 {
namespace {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
#define DS4_GROUP_CONSTANT __grid_constant__
#else
#define DS4_GROUP_CONSTANT
#endif
// For T <= 6. Each warp compares a plan entry to the entire window, then ranks
// its group and its position within that group. Zero pointers stay off the GPU.
template<int Warps>
__global__ void __launch_bounds__(32 * Warps) group_ballot_kernel(const DS4_GROUP_CONSTANT strata::kernels::glmf::MoeWin w) {
    constexpr unsigned full = 0xffffffffu;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, ne = w.T * 8;
    __shared__ int first[64];
    const auto get = [&](int i) { return i < ne && (i & 7) < w.k ? w.plan_ptr[i] : 0ull; };
    const unsigned long long lo = get(lane), hi = get(32 + lane);
    for (int e = wp; e < 64; e += Warps) {
        const unsigned long long p = __shfl_sync(full, e < 32 ? lo : hi, e & 31);
        const unsigned a = __ballot_sync(full, lo == p);
        const unsigned b = __ballot_sync(full, hi == p);
        if (lane == 0) first[e] = p == 0 ? -1 : (a ? __ffs(a) - 1 : 31 + __ffs(b));
    }
    __syncthreads();
    const int l = first[lane], h = first[32 + lane];
    const unsigned gl = __ballot_sync(full, l == lane), gh = __ballot_sync(full, h == lane + 32);
    if (wp == 0) {
        const int ng = __popc(gl) + __popc(gh);
        const int tot = __popc(__ballot_sync(full, l >= 0)) + __popc(__ballot_sync(full, h >= 0));
        if (lane == 0) {
            *w.n_groups = ng;
            w.grp_start[ng] = tot;
        }
    }
    for (int e = wp; e < ne; e += Warps) {
        const int f = first[e];
        if (f < 0) continue;
        const int start = __popc(__ballot_sync(full, l >= 0 && l < f))
                        + __popc(__ballot_sync(full, h >= 0 && h < f));
        const int pos = __popc(__ballot_sync(full, lane < e && l == f))
                      + __popc(__ballot_sync(full, lane + 32 < e && h == f));
        if (lane == (e & 31)) {
            w.grp_ent[start + pos] = e;
            if (f == e) {
                const int g = __popc((e < 32 ? gl : gh) & ((1u << lane) - 1)) + (e < 32 ? 0 : __popc(gl));
                w.grp_ptr[g] = e < 32 ? lo : hi;
                w.grp_start[g] = start;
            }
        }
    }
}

// The same for T <= 16: 128 entries, four words of lanes.
__global__ void __launch_bounds__(1024) group_ballot_wide_kernel(const DS4_GROUP_CONSTANT strata::kernels::glmf::MoeWin w) {
    constexpr unsigned full = 0xffffffffu;
    constexpr int W = 4;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, ne = w.T * 8;
    __shared__ int first[W * 32];
    unsigned long long v[W];
#pragma unroll
    for (int q = 0; q < W; ++q) {
        const int i = q * 32 + lane;
        v[q] = i < ne && (i & 7) < w.k ? w.plan_ptr[i] : 0ull;
    }
    for (int e = wp; e < W * 32; e += 32) {
        unsigned long long p = 0;
#pragma unroll
        for (int q = 0; q < W; ++q)
            if (q == e >> 5) p = __shfl_sync(full, v[q], e & 31);
        int f = -1;
#pragma unroll
        for (int q = W - 1; q >= 0; --q) {
            const unsigned b = __ballot_sync(full, v[q] == p);
            if (b) f = q * 32 + __ffs(b) - 1;
        }
        if (lane == 0) first[e] = p == 0 ? -1 : f;
    }
    __syncthreads();
    int l[W];
    unsigned g[W];   // (the entries that are their group's first)
    int before[W + 1];
    before[0] = 0;
#pragma unroll
    for (int q = 0; q < W; ++q) {
        l[q] = first[q * 32 + lane];
        g[q] = __ballot_sync(full, l[q] == q * 32 + lane);
        before[q + 1] = before[q] + __popc(g[q]);
    }
    if (wp == 0) {
        int tot = 0;
#pragma unroll
        for (int q = 0; q < W; ++q) tot += __popc(__ballot_sync(full, l[q] >= 0));
        if (lane == 0) {
            *w.n_groups = before[W];
            w.grp_start[before[W]] = tot;
        }
    }
    for (int e = wp; e < ne; e += 32) {
        const int f = first[e];
        if (f < 0) continue;
        int start = 0, pos = 0;
#pragma unroll
        for (int q = 0; q < W; ++q) {
            start += __popc(__ballot_sync(full, l[q] >= 0 && l[q] < f));
            pos += __popc(__ballot_sync(full, q * 32 + lane < e && l[q] == f));
        }
        if (lane == 0) w.grp_ent[start + pos] = e;
        if (f == e && lane == 0) {
            const int q = e >> 5, n = before[q] + __popc(g[q] & ((1u << (e & 31)) - 1u));
            w.grp_ptr[n] = w.plan_ptr[e];
            w.grp_start[n] = start;
        }
    }
}

#undef DS4_GROUP_CONSTANT
}  // namespace
}  // namespace strata::ds4
#endif
