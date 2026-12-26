/* cuda_common.h - helpers used by all CUDA programs. */
#ifndef CUDA_COMMON_H
#define CUDA_COMMON_H
#include <cuda_runtime.h>
#include "common.h"

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

static size_t gpu_bytes = 0;                          /* total device memory we allocate */

/* device array filled with zeros */
template <typename V> V *gpu_zeros(size_t n) {
    V *p;
    CHECK(cudaMalloc(&p, n * sizeof(V)));
    CHECK(cudaMemset(p, 0, n * sizeof(V)));
    gpu_bytes += n * sizeof(V);
    return p;
}

/* Each GPU thread generates one character: s[k] = seq_char(sid, k), k = 1..n */
__global__ void seq_kernel(char *s, uint32_t sid, int n) {
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (k <= n) s[k] = seq_char(sid, (uint32_t)k);
}
static char *gpu_seq(uint32_t sid, int n) {
    char *s = gpu_zeros<char>((size_t)n + 1);
    seq_kernel<<<(n - 1) / 256 + 1, 256>>>(s, sid, n);
    return s;
}

/* Partial results. Every kernel keeps an array of Result in which each entry is updated by
 * only ONE thread per launch, so no atomics are needed and the tie-break stays exact. */
__global__ void init_kernel(Result *r, int n) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n) r[k] = empty_result();
}
static Result *gpu_results(int n) {
    Result *r = gpu_zeros<Result>(n);
    init_kernel<<<(n - 1) / 256 + 1, 256>>>(r, n);
    return r;
}
/* One step of a tree reduction: r[0] += r[s], r[2s] += r[3s], ... */
__global__ void reduce_kernel(Result *r, int n, int s) {
    long long k = 2LL * s * (blockIdx.x * blockDim.x + threadIdx.x);
    if (k + s < n) r[k] = merge(r[k], r[k + s]);
}
/* log2(n) launches; afterwards r[0] holds the result of the whole table */
static void gpu_reduce(Result *r, int n) {
    for (int s = 1; s < n; s = s > n / 2 ? n : 2 * s) {
        int threads = n / (2 * s) + 1;
        reduce_kernel<<<(threads - 1) / 256 + 1, 256>>>(r, n, s);
    }
}

/* Reduction inside one block: n shared values -> r[0]. n must be a power of two. */
__device__ static inline void block_reduce(Result *r, int n) {
    int t = threadIdx.x;
    __syncthreads();
    for (int s = 1; s < n; s *= 2) {
        if (t % (2 * s) == 0) r[t] = merge(r[t], r[t + s]);
        __syncthreads();
    }
}

/* Time between two CUDA events, then print the single output line. */
struct Timer {
    cudaEvent_t a, b;
    Timer() {
        CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
        CHECK(cudaDeviceSynchronize());               /* set-up work must be finished */
        CHECK(cudaEventRecord(a));
    }
    double stop() {
        float ms;
        CHECK(cudaEventRecord(b)); CHECK(cudaEventSynchronize(b));
        CHECK(cudaEventElapsedTime(&ms, a, b));
        return ms / 1000.0;
    }
};
static void finish(Timer &timer, Result *results, int n) {
    gpu_reduce(results, n);
    double seconds = timer.stop();
    Result res;
    CHECK(cudaMemcpy(&res, results, sizeof(Result), cudaMemcpyDeviceToHost));  /* 16 bytes */
    CHECK(cudaGetLastError());
    print_result(res, seconds);
    fprintf(stderr, "gpu_memory_bytes=%zu\n", gpu_bytes);
}
#endif
