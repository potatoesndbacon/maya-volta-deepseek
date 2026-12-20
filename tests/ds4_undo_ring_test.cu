// the real ext_to_ring / ring_undo_batch: a run of T rows written over a ring with the undo log on, then a rewind to every
// kind of limit; the ring must equal the one written up to the limit only
#include "ds4/ds4_kernels.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace strata::ds4;
static uint16_t bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t) (u >> 16); }
int main() {
    const int n = 128, d = 512, H = 8192, Tmax = 2048; const size_t rb = kv_row_bytes(kKvFp8, d);
    uint16_t *ext; uint8_t *ring, *ref, *log; cudaStream_t s; cudaStreamCreate(&s);
    cudaMalloc(&ext, (size_t) (n + Tmax) * d * 2); cudaMalloc(&ring, n * rb); cudaMalloc(&ref, n * rb);
    cudaHostAlloc((void**) &log, H * rb, cudaHostAllocMapped); std::memset(log, 0xee, H * rb); cudaMemset(ring, 0, n * rb);
    // e4m3-exact values: the codes' grid (8 mantissa steps), a scale a group of 32
    auto rows = [&](int64_t p0, int T, int salt) {
        std::vector<uint16_t> h((size_t) T * d);
        for (int t = 0; t < T; ++t) for (int e = 0; e < d; ++e) {
            uint32_t r = (uint32_t) ((p0 + t) * 7919 + e * 31 + salt) * 2654435761u; r ^= r >> 15; r *= 2246822519u; r ^= r >> 13;
            h[(size_t) t * d + e] = bf((float) (8 + (r & 7)) * ((r & 8) ? -1.f : 1.f) * (1.0f / (1 << ((r >> 4) % 5))) * (float) (1 << ((e / 32 + t) % 4)) * 0.0625f); }
        cudaMemcpy(ext + (size_t) n * d, h.data(), h.size() * 2, cudaMemcpyHostToDevice); };
    auto put = [&](uint8_t* r, int64_t p0, int T, int salt, bool lg) { cudaStreamSynchronize(s); rows(p0, T, salt); ring_to_ext(r, ext, p0, n, d, s);
        ext_to_ring(ext, r, p0, n, T, d, s, nullptr, lg ? log : nullptr, lg ? H : 0); cudaStreamSynchronize(s); };
    int bad = 0, cases = 0; std::vector<uint8_t> a(n * rb), b(n * rb);
    const int Ts[] = {1, 12, 96, 127, 128, 129, 200, 256, 257, 513, 2048}, p0s[] = {0, 5, 130, 1000, 8190, 25943};
    for (int p0 : p0s) for (int T : Ts) for (int back : {1, 2, 100, 128, 129, 150, 300, 2048}) {
        if (back > T) continue;
        std::memset(log, 0xee, H * rb); cudaMemset(ring, 0, n * rb);
        for (int q = std::max(0, p0 - 200); q < p0; q += 50) put(ring, q, std::min(50, p0 - q), 1, false);
        cudaMemcpy(ref, ring, n * rb, cudaMemcpyDeviceToDevice); put(ring, p0, T, 2, true);
        const int64_t limit = p0 + T - back;
        // the reference: the same rows, one at a time up to the limit
        for (int q = p0; q < limit; q += 100) { const int m = (int) std::min<int64_t>(100, limit - q); rows(q, m, 2); ring_to_ext(ref, ext, q, n, d, s); ext_to_ring(ext, ref, q, n, m, d, s, nullptr); cudaStreamSynchronize(s); }
        UndoBatch u{}; u.n = 1; u.ring[0] = ring; u.log[0] = log; ring_undo_batch(u, limit, p0 + T, n, H, d, s); cudaStreamSynchronize(s);
        cudaMemcpy(a.data(), ring, n * rb, cudaMemcpyDeviceToHost); cudaMemcpy(b.data(), ref, n * rb, cudaMemcpyDeviceToHost);
        int w = 0; for (int r = 0; r < n; ++r) w += std::memcmp(&a[r * rb], &b[r * rb], d + d / 32) != 0;
        ++cases; if (w) { if (bad++ < 12) std::printf("  wrong: p0 %d, run %d, back %d: %d of %d rows\n", p0, T, back, w, n); } }
    std::printf("%d cases, %d wrong, last error %s\n", cases, bad, cudaGetErrorString(cudaGetLastError())); return bad != 0;
}
