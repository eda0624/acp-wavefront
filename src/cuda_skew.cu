/* cuda_skew.cu - Extension D3 on the GPU (see omp_skew.c for the schedule).
 * Usage: cuda_skew N M ID [T]   T = 1: one launch per wavefront d = 2i + j
 *                               T = 128, 256, 512: tiled in (i, c) with c = i + j */
#include "cuda_common.h"
#define THREADS 64

/* ---- naive version: d1, d2, d3 = wavefronts d-1, d-2, d-3, indexed by row ---- */
__global__ void wave_kernel(int d, int lo, int hi, int M, const char *A, const char *B, int *cur,
                            const int *d1, const int *d2, const int *d3, Result *row, Params p) {
    int i = lo + blockIdx.x * blockDim.x + threadIdx.x;
    if (i > hi) return;
    int j = d - 2 * i;
    int h = cell(d3[i - 1], d2[i - 1], d1[i], A[i] == B[j], p);
    if (j < M) h = imax(h, d1[i - 1] + p.gap);
    cur[i] = h;
    row[i].sum += (uint32_t)h;
    if (h > row[i].best) { row[i].best = h; row[i].i = i; row[i].j = j; }
}
static void run_naive(int N, int M, int id) {
    Params p = params_for_id(id);
    char *A = gpu_seq(2 * p.seed, N), *B = gpu_seq(2 * p.seed + 1, M);
    int *buf[4];
    for (int b = 0; b < 4; b++) buf[b] = gpu_zeros<int>((size_t)N + 2);
    Result *row = gpu_results(N + 1);
    Timer timer;
    for (int d = 3; d <= 2 * N + M; d++) {            /* 2N + M - 2 launches */
        int lo = d - M > 2 ? (d - M + 1) / 2 : 1, hi = imin(N, (d - 1) / 2);
        if (lo > hi) continue;                        /* only possible when M = 1 */
        wave_kernel<<<(hi - lo) / 256 + 1, 256>>>(d, lo, hi, M, A, B, buf[d % 4],
                          buf[(d + 3) % 4], buf[(d + 2) % 4], buf[(d + 1) % 4], row, p);
    }
    finish(timer, row, N + 1);
}

/* ---- tiled version: like cuda_opt.cu, but in the skewed column c = i + j ----
 * In (i,c) the neighbours are (i-1,c) (i,c-1) (i-1,c-1) (i-1,c-2): two old columns are kept.
 * Cells with j < 1 or j > M are outside the table; they get the value 0 and are not counted. */
template <int T>
__global__ void skew_kernel(int d, int lo, int N, int M, const char *A, const char *B,
                            int *top, int *left1, int *left2, Result *column, Params p) {
    const int R = T / THREADS;
    __shared__ int bottom[2][THREADS];
    __shared__ char b[2 * T];                         /* B for all columns the tile touches */
    __shared__ Result part[THREADS];
    int I = lo + blockIdx.x, J = d - I, t = threadIdx.x;
    int i0 = I * T + 1, c0 = J * T + 2;               /* first row and first skewed column */
    int h = imin(T, N - i0 + 1);
    int active = (h - 1) / R + 1, r0 = t * R;
    int jmin = c0 - (i0 + T - 1);                     /* smallest j, may be negative */
    int *lf1 = left1 + (size_t)I * (T + 1), *lf2 = left2 + (size_t)I * (T + 1);

    int l1[R], l2[R];                                 /* my rows in columns c-1 and c-2 */
    char a[R];
    #pragma unroll
    for (int r = 0; r < R; r++) {
        l1[r] = lf1[r0 + r + 1];
        l2[r] = lf2[r0 + r + 1];
        a[r] = r0 + r < h ? A[i0 + r0 + r] : 0;
    }
    int above1 = lf1[r0], above2 = lf2[r0];           /* row above my strip: c-1 and c-2 */
    for (int k = t; k < 2 * T; k += THREADS) {
        int j = jmin + k;
        b[k] = j >= 1 && j <= M ? B[j] : 0;
    }
    Result mine = empty_result();
    __syncthreads();

    for (int s = 0; s < active + T - 1; s++) {
        int c = s - t;
        if (t < active && c >= 0 && c < T) {
            int above = t == 0 ? top[c0 + c] : bottom[(s + 1) & 1][t - 1];
            int right = above, up = above1, diag = above2;  /* (i-1,j+1) (i-1,j) (i-1,j-1) */
            above2 = above1; above1 = above;
            #pragma unroll
            for (int r = 0; r < R; r++) {
                if (r0 + r < h) {
                    int i = i0 + r0 + r, j = c0 + c - i, v = 0;
                    if (j >= 1 && j <= M) {
                        v = cell(diag, up, l1[r], a[r] == b[j - jmin], p);
                        v = imax(v, right + p.gap);   /* right = 0 when j = M: never wins */
                        mine.sum += (uint32_t)v;
                        if (v > mine.best || (v == mine.best && i < mine.i)) {
                            mine.best = v; mine.i = i; mine.j = j;
                        }
                    }
                    right = v; up = l1[r]; diag = l2[r];    /* neighbours of the next row */
                    l2[r] = l1[r]; l1[r] = v;
                }
            }
            bottom[s & 1][t] = right;
            if (t == active - 1) top[c0 + c] = right;
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < R; r++)
        if (r0 + r < h) { lf1[r0 + r + 1] = l1[r]; lf2[r0 + r + 1] = l2[r]; }
    if (t == 0) { lf1[0] = above1; lf2[0] = above2; }

    part[t] = mine;
    block_reduce(part, THREADS);
    if (t == 0) column[J] = merge(column[J], part[0]);
}
template <int T> void run_tiled(int N, int M, int id) {
    Params p = params_for_id(id);
    char *A = gpu_seq(2 * p.seed, N), *B = gpu_seq(2 * p.seed + 1, M);
    int rows = (N - 1) / T + 1, cols = (N + M - 2) / T + 1;     /* c = 2 .. N + M */
    int *top   = gpu_zeros<int>((size_t)cols * T + 2);
    int *left1 = gpu_zeros<int>((size_t)rows * (T + 1));
    int *left2 = gpu_zeros<int>((size_t)rows * (T + 1));
    Result *column = gpu_results(cols);
    Timer timer;
    for (int d = 0; d <= rows + cols - 2; d++) {
        int lo = imax(0, d - cols + 1), hi = imin(rows - 1, d);
        /* Skip tiles that lie completely outside the table (j > M or j < 1). On the left side
         * the row ABOVE the tile counts too: its cell j = 1 is a border of the next tile. */
        while (lo <= hi && (d - lo) * T + 2 > imin(N, (lo + 1) * T) + M) lo++;
        while (lo <= hi && (d - hi) * T + T + 1 < hi * T + 1) hi--;
        if (lo > hi) continue;
        skew_kernel<T><<<hi - lo + 1, THREADS>>>(d, lo, N, M, A, B, top, left1, left2, column, p);
    }
    finish(timer, column, cols);
}

int main(int argc, char **argv) {
    int N, M, id;
    int T = read_args(argc, argv, &N, &M, &id, 512);
    switch (T) {
        case 1:   run_naive(N, M, id);      break;
        case 128: run_tiled<128>(N, M, id); break;
        case 256: run_tiled<256>(N, M, id); break;
        case 512: run_tiled<512>(N, M, id); break;
        default: fprintf(stderr, "T must be 1, 128, 256 or 512\n"); return 1;
    }
    return 0;
}
