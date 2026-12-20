// src/ds4/ds4_side.cuh - DS4_ROUTE_SIDE=1: an expert half layer's routing and its shared expert side by side
#pragma once
#include "ds4_kernels.cuh"

namespace strata::ds4 {
constexpr int kSideRows = 6;   // tokens a window takes at most here
/// One member's part of an expert half layer up to the routed experts: gemv_f32 (a BF16 router), route_publish,
/// miss_fetch, and the shared expert's two GEMVs, swiglu_q8 and down GEMV (Q8_0, 16-byte aligned rows).
struct SideArgs {
    int T = 0, dim = 0, n = 0, k = 0;
    const float* x = nullptr;   // [T][dim]
    // the routing, as route_publish takes it (rs_b: route_rank_bias's)
    const uint16_t* gate = nullptr;
    float* logits = nullptr;   // [T][1024]
    const float* bias = nullptr;
    float route_scale = 1.0f, rs_b = 0.0f;
    const unsigned long long* vram = nullptr;
    int* idx = nullptr;
    float* w = nullptr;
    unsigned long long* plan = nullptr;
    Req* req = nullptr;    // the lead's mailbox slot, else null
    Req* dreq = nullptr;   // (with req) a Req on the device: the picks go there first
    Resp* resp = nullptr;
    int* cpu_any = nullptr;
    const unsigned* host_done = nullptr;
    unsigned seq = 0;
    MissFetch miss{};
    int miss_blocks = 0;   // 0: no fetch
    // the shared expert: ff its width here (256, 512 or 768; 0: left to the caller); x rounded to int8 (PreQ8's)
    int ff = 0;
    const void *w_gate = nullptr, *w_up = nullptr, *w_down = nullptr;
    const int8_t* xq = nullptr;
    const float* xd = nullptr;
    float *sg = nullptr, *su = nullptr, *sh = nullptr, *shd = nullptr, *out = nullptr;
    int8_t* shq = nullptr;
    float lim = 0.0f;
    // (q8k given) x as the routed low-bit experts take it, Q8_K's rounding (MoeArgs / WinArgs x_ready)
    int8_t* q8k = nullptr;
    float* q8kd = nullptr;
};
bool side_covers(const SideArgs& a);
/// false: a launch did not go in (its window failed; a request whose routing did not run is never published)
bool side_run(const SideArgs& a, cudaStream_t s);
}  // namespace strata::ds4
