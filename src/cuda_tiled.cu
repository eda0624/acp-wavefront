/* cuda_tiled.cu - Part C.2: one block per tile, one launch per tile-diagonal.
 * Inside a tile thread t computes row t; cell anti-diagonals live in shared memory.
 * Usage: cuda_tiled N M ID [T]   with T = 32, 64, 128, 256, 512 */
#include "cuda_common.h"

/* top[j] and left[...] have the same meaning as in tile.h (left[0] = corner). */
template <int T>
__global__ void tile_kernel(int d, int lo, int N, int M, const char *A, const char *B,
                            int *top, int *left, Result *column, Params p) {
    __shared__ int D[3][T];                           /* last three diagonals of the tile */
    __shared__ int up_border[T + 1];                  /* row above the tile, [0] = corner */
    __shared__ Result part[T];
    int I = lo + blockIdx.x, J = d - I, t = threadIdx.x;
    int i0 = I * T, j0 = J * T;                       /* rows i0+1.., columns j0+1.. */
    int h = imin(T, N - i0), w = imin(T, M - j0);     /* the last tiles may be smaller */
    int *lf = left + (size_t)I * (T + 1);

    int left0 = lf[t + 1], corner0 = lf[t];           /* H[row t][-1], H[row t-1][-1] */
    if (t == 0) up_border[0] = lf[0];
    if (t < w) up_border[t + 1] = top[j0 + t + 1];
    char a = t < h ? A[i0 + t + 1] : 0;
    Result mine = empty_result();
    __syncthreads();                                  /* all borders are read before any write */

    for (int s = 0; s < h + w - 1; s++) {             /* anti-diagonal s of the tile */
        int c = s - t;                                /* my column on this diagonal */
        if (t < h && c >= 0 && c < w) {
            const int *d1 = D[(s + 2) % 3], *d2 = D[(s + 1) % 3];
            int up   = t == 0 ? up_border[c + 1] : d1[t - 1];
            int l    = c == 0 ? left0 : d1[t];
            int diag = c == 0 ? corner0 : (t == 0 ? up_border[c] : d2[t - 1]);
            int v = cell(diag, up, l, a == B[j0 + c + 1], p);
            D[s % 3][t] = v;
            mine.sum += (uint32_t)v;
            if (v > mine.best) { mine.best = v; mine.i = i0 + t + 1; mine.j = j0 + c + 1; }
            if (t == h - 1) top[j0 + c + 1] = v;      /* bottom border for the tile below */
            if (c == w - 1) lf[t + 1] = v;            /* right border for the next tile */
        }
        __syncthreads();
    }
    if (t == 0) lf[0] = up_border[w];                 /* corner for the next tile */

    part[t] = mine;
    block_reduce(part, T);
    if (t == 0) column[J] = merge(column[J], part[0]);  /* one tile per column and launch */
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
        tile_kernel<T><<<hi - lo + 1, T>>>(d, lo, N, M, A, B, top, left, column, p);
    }
    finish(timer, column, cols);
}

int main(int argc, char **argv) {
    int N, M, id;
    int T = read_args(argc, argv, &N, &M, &id, 128);
    switch (T) {                                      /* T must be known at compile time */
        case 32:  run<32>(N, M, id);  break;
        case 64:  run<64>(N, M, id);  break;
        case 128: run<128>(N, M, id); break;
        case 256: run<256>(N, M, id); break;
        case 512: run<512>(N, M, id); break;
        default: fprintf(stderr, "T must be 32, 64, 128, 256 or 512\n"); return 1;
    }
    return 0;
}
