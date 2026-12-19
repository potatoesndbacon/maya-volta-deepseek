// Included inside ds4_kernels.cu next to sparse_attn_kernel.
// DS4 SM70 few-query path for a full window. Keep tile order, lane order,
// warp reductions and the exact BF16-to-FP32 conversions of sparse_attn_kernel.
template <int Pre, bool Full>
__device__ __forceinline__ void linear_dot(const uint16_t* __restrict__ kv, int nt, const float* qt,
                                            float scale, float* sc) {
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += Pre) {
        uint4 ra[Pre], rb[Pre];
#pragma unroll
        for (int k = 0; k < Pre; ++k) {
            const int j = wp + 8 * (k0 + k);
            if (Full || j < nt) {
                const auto rr = kv + j * 512 + lane * 16;
                ra[k] = *(const uint4*)rr;
                rb[k] = *(const uint4*)(rr + 8);
            }
        }
#pragma unroll
        for (int k = 0; k < Pre; ++k) {
            const int j = wp + 8 * (k0 + k);
            if (Full || j < nt) {
                const uint16_t *pa = (const uint16_t*)&ra[k], *pb = (const uint16_t*)&rb[k];
                float sum = 0.0f;
#pragma unroll
                for (int x = 0; x < 8; ++x) sum += qt[x] * bf16f(pa[x]);
#pragma unroll
                for (int x = 0; x < 8; ++x) sum += qt[8 + x] * bf16f(pb[x]);
                sum = warp_sum(sum);
                if (lane == 0) sc[j] = sum * scale;
            }
        }
    }
}
template <bool Full>
__device__ __forceinline__ void linear_norm(int nt, float* sc, float& mx, float& den, float& cs) {
    const int lane = threadIdx.x & 31;
    if (threadIdx.x < 32) {
        float m = -INFINITY;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int j = lane + i * 32;
            if (Full || j < nt) m = fmaxf(m,sc[j]);
        }
        m = warp_max(m);
        float prior = mx, next = fmaxf(prior,m), s = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int j = lane + i * 32;
            if (Full || j < nt) {
                float p = expf(sc[j]-next);
                sc[j] = p;
                s += p;
            }
        }
        s = warp_sum(s);
        __syncwarp();
        if (lane == 0) {
            cs = expf(prior - next);
            den = __fmaf_rn(den, cs, s);
            mx = next;
        }
    }
}

template <bool Full>
__device__ __forceinline__ void linear_tile(const uint16_t* __restrict__ kv, int nt, const float* qt, float scale,
                                             float* sc, float& mx, float& den, float& cs, float& o0, float& o1) {
    const uint32_t* v = (const uint32_t*) kv + threadIdx.x;
    linear_dot<Full ? 2 : 4, Full>(kv, nt, qt, scale, sc);
    __syncthreads();
    linear_norm<Full>(nt, sc, mx, den, cs);
    __syncthreads();
    // Match the original rounding after the rescale, then one FMA per row.
    o0 = __fmul_rn(o0, cs);
    o1 = __fmul_rn(o1, cs);
#pragma unroll 8
    for (int j = 0; j < (Full ? 64 : nt); ++j) {
        const uint32_t pr = v[j * 256];
        o0 = __fmaf_rn(sc[j], bf16f((uint16_t) pr), o0);
        o1 = __fmaf_rn(sc[j], bf16f((uint16_t) (pr >> 16)), o1);
    }
    __syncthreads();
}

// The first two tiles are complete. Only the selected rows can have a short tail.
__device__ __forceinline__ void linear_attn_vec(const float* __restrict__ q, const uint16_t* __restrict__ win,
    const uint16_t* __restrict__ ckv, int cap, AttnRows ar, const float* __restrict__ sink, int heads,
    float scale, float* __restrict__ out, int h, int t) {
    const int off = (t * heads + h) * 512;
    const uint16_t* window = win + (size_t) ar.win0[t] * 512;
    const uint16_t* sel = ckv + (size_t) t * cap * 512;
    __shared__ float sc[64], mx, den, cs;
    float qt[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) qt[i] = q[off + (threadIdx.x & 31) * 16 + i];
    if (threadIdx.x == 0) {
        mx = -1e30f;
        den = 0.0f;
    }
    float o0 = 0.0f, o1 = 0.0f;
    const int full = (128 + ar.nsel[t]) & ~63;
#pragma unroll 1
    for (int j = 0; j < full; j += 64) {
        const uint16_t* tile = j < 128 ? window + j * 512 : sel + (j - 128) * 512;
        linear_tile<true>(tile, 64, qt, scale, sc, mx, den, cs, o0, o1);
    }
    const int tail = 128 + ar.nsel[t] - full;
    if (tail) linear_tile<false>(sel + (full - 128) * 512, tail, qt, scale, sc, mx, den, cs, o0, o1);
    const float d = den + expf(sink[h] - mx);
    out[off + 2 * threadIdx.x] = o0 / d;
    out[off + 2 * threadIdx.x + 1] = o1 / d;
}
__global__ void __launch_bounds__(256) linear_attn(const float* __restrict__ q, const uint16_t* __restrict__ win,
    const uint16_t* __restrict__ ckv, int cap, AttnRows ar, const float* __restrict__ sink, int heads,
    float scale, float* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
    linear_attn_vec(q, win, ckv, cap, ar, sink, heads, scale, out, blockIdx.x, blockIdx.y);
}
// (DS4_FIN_FOLD=2) ... and the output vector's finish (finish_kernel<false>'s, row t at position fr.pos[t]) in the block
__global__ void __launch_bounds__(256) linear_attn_fin(const float* __restrict__ q, const uint16_t* __restrict__ win,
    const uint16_t* __restrict__ ckv, int cap, AttnRows ar, const float* __restrict__ sink, int heads,
    float scale, float* out, Finish fin, FinishRows fr) {
    pdl_wait();
    pdl_trigger();
    const int h = blockIdx.x, t = blockIdx.y;
    linear_attn_vec(q, win, ckv, cap, ar, sink, heads, scale, out, h, t);
    __syncthreads();
    const long long v = (long long) t * heads + h;
    finish_vec<false>(out + v * 512, 512, fin, fr.pos[t], nullptr, v);
}
