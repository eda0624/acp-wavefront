/* cuda_naive.cu - Part C.1: one launch per anti-diagonal, one thread per cell,
 * three diagonals in global memory. Usage: cuda_naive N M ID */
#include "cuda_common.h"

/* Thread k computes row i = lo + k of diagonal d. d1, d2: diagonals d-1 and d-2. */
__global__ void diag_kernel(int d, int lo, int hi, const char *A, const char *B,
                            int *cur, const int *d1, const int *d2, Result *row, Params p) {
    int i = lo + blockIdx.x * blockDim.x + threadIdx.x;
    if (i > hi) return;
    int j = d - i;
    int h = cell(d2[i - 1], d1[i - 1], d1[i], A[i] == B[j], p);
    cur[i] = h;
    /* row[i] collects the result of row i. Columns arrive in increasing order: '>' is enough. */
    row[i].sum += (uint32_t)h;
    if (h > row[i].best) { row[i].best = h; row[i].i = i; row[i].j = j; }
}

int main(int argc, char **argv) {
    int N, M, id;
    read_args(argc, argv, &N, &M, &id, 1);
    Params p = params_for_id(id);
    char *A = gpu_seq(2 * p.seed, N), *B = gpu_seq(2 * p.seed + 1, M);
    int *buf[3];
    for (int b = 0; b < 3; b++) buf[b] = gpu_zeros<int>((size_t)N + 2);
    Result *row = gpu_results(N + 1);

    Timer timer;
    for (int d = 2; d <= N + M; d++) {                /* N + M - 1 launches */
        int lo = imax(1, d - M), hi = imin(N, d - 1);
        diag_kernel<<<(hi - lo) / 256 + 1, 256>>>(d, lo, hi, A, B, buf[d % 3],
                                                 buf[(d + 2) % 3], buf[(d + 1) % 3], row, p);
    }
    finish(timer, row, N + 1);
    return 0;
}
