/* cuda_opt.cu - Part C.3: optimized tiled kernel. Usage: cuda_opt N M ID [T]
 * with T = 128, 256, 512, 1024. Always 64 threads per block. Changes against cuda_tiled:
 *   1. several cells per thread: a thread owns R = T/64 rows and does R cells per step,
 *      so there are far fewer __syncthreads() per cell and per tile;
 *   2. registers instead of shared memory: left and diagonal values stay in the thread,
 *      only the bottom row of each strip is passed on through shared memory;
 *   3. the tile's piece of B is copied to shared memory once. */
#include "cuda_common.h"
#define THREADS 64

template <int T>
__global__ void opt_kernel(int d, int lo, int N, int M, const char *A, const char *B,
                           int *top, int *left, Result *column, Params p) {
    const int R = T / THREADS;                        /* rows per thread */
    __shared__ int bottom[2][THREADS];                /* strip bottoms: this and last step */
    __shared__ char b[T];
    __shared__ Result part[THREADS];
    int I = lo + blockIdx.x, J = d - I, t = threadIdx.x;
    int i0 = I * T, j0 = J * T;
    int h = imin(T, N - i0), w = imin(T, M - j0);
    int active = (h - 1) / R + 1;                     /* threads that own at least one row */
    int r0 = t * R;                                   /* my rows: r0 .. r0+R-1 */
    int *lf = left + (size_t)I * (T + 1);

    int l[R];                                         /* registers: H of my rows, last column */
    char a[R];
    #pragma unroll
    for (int r = 0; r < R; r++) {
        l[r] = lf[r0 + r + 1];
        a[r] = r0 + r < h ? A[i0 + r0 + r + 1] : 0;
    }
    int above = lf[r0];                               /* value above my strip, last column */
    for (int c = t; c < w; c += THREADS) b[c] = B[j0 + c + 1];
    Result mine = empty_result();
    __syncthreads();

    for (int s = 0; s < active + w - 1; s++) {
        int c = s - t;
        if (t < active && c >= 0 && c < w) {
            int up = t == 0 ? top[j0 + c + 1] : bottom[(s + 1) & 1][t - 1];
            int diag = above;
            above = up;                               /* becomes the diagonal of column c+1 */
            #pragma unroll
            for (int r = 0; r < R; r++) {
                if (r0 + r < h) {
                    int v = cell(diag, up, l[r], a[r] == b[c], p);
                    diag = l[r];
                    l[r] = up = v;
                    mine.sum += (uint32_t)v;
                    /* We walk column by column, so an equal score in a smaller row wins. */
                    if (v > mine.best || (v == mine.best && i0 + r0 + r + 1 < mine.i)) {
                        mine.best = v; mine.i = i0 + r0 + r + 1; mine.j = j0 + c + 1;
                    }
                }
            }
            bottom[s & 1][t] = up;
            if (t == active - 1) top[j0 + c + 1] = up;
        }
        __syncthreads();                              /* one per step, for R cells per thread */
    }
    #pragma unroll
    for (int r = 0; r < R; r++) if (r0 + r < h) lf[r0 + r + 1] = l[r];
    if (t == 0) lf[0] = above;                        /* old top[] of the last column = corner */

    part[t] = mine;
    block_reduce(part, THREADS);
    if (t == 0) column[J] = merge(column[J], part[0]);
}

template <int T> void run(int N, int M, int id) {
    Params p = params_for_id(id);
    char *A = gpu_seq(2 * p.seed, N), *B = gpu_seq(2 * p.seed + 1, M);
    int rows = (N - 1) / T + 1, cols = (M - 1) / T + 1;
    int *top  = gpu_zeros<int>((size_t)M + 1);
    int *left = gpu_zeros<int>((size_t)rows * (T + 1));
    Result *column = gpu_results(cols);

    Timer timer;
    for (int d = 0; d <= rows + cols - 2; d++) {
        int lo = imax(0, d - cols + 1), hi = imin(rows - 1, d);
        opt_kernel<T><<<hi - lo + 1, THREADS>>>(d, lo, N, M, A, B, top, left, column, p);
    }
    finish(timer, column, cols);
}

int main(int argc, char **argv) {
    int N, M, id;
    int T = read_args(argc, argv, &N, &M, &id, 512);
    switch (T) {
        case 128:  run<128>(N, M, id);  break;
        case 256:  run<256>(N, M, id);  break;
        case 512:  run<512>(N, M, id);  break;
        case 1024: run<1024>(N, M, id); break;
        default: fprintf(stderr, "T must be 128, 256, 512 or 1024\n"); return 1;
    }
    return 0;
}
