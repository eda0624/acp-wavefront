/* omp_skew.c - Extension D3 with OpenMP. Usage: omp_skew N M ID [T]
 *   T = 1 : one parallel loop per wavefront d = 2i + j
 *   T > 1 : tiled version (default 512)
 *
 * New schedule: (i-1,j+1) lies on the SAME anti-diagonal i+j as (i,j), so the old
 * anti-diagonals are not independent any more. With d = 2i + j the neighbours are on
 *   (i,j-1): d-1    (i-1,j+1): d-1    (i-1,j): d-2    (i-1,j-1): d-3
 *
 * Tiles: rename the column to c = i + j. In (i,c) all neighbours point up or left:
 *   (i-1,c)  (i,c-1)  (i-1,c-1)  (i-1,c-2)
 * so ordinary square tiles in (i,c) work again; in (i,j) they are parallelograms. */
#include <omp.h>
#include "common.h"

static Result wavefronts(int N, int M, const char *A, const char *B, Params p) {
    int *buf[4];                                      /* wavefronts d, d-1, d-2, d-3 by row i */
    for (int b = 0; b < 4; b++) buf[b] = (int *)xcalloc((size_t)N + 2, sizeof(int));
    Result res = empty_result();
    #pragma omp parallel
    {
        Result mine = empty_result();
        for (long long d = 3; d <= 2LL * N + M; d++) {
            int *cur = buf[d % 4];
            const int *d1 = buf[(d + 3) % 4], *d2 = buf[(d + 2) % 4], *d3 = buf[(d + 1) % 4];
            int lo = d - M > 2 ? (int)((d - M + 1) / 2) : 1;     /* j = d - 2i <= M */
            int hi = (int)((d - 1) / 2 < N ? (d - 1) / 2 : N);   /* j = d - 2i >= 1 */
            #pragma omp for schedule(static)
            for (int i = lo; i <= hi; i++) {
                int j = (int)(d - 2LL * i);
                int h = cell(d3[i - 1], d2[i - 1], d1[i], A[i] == B[j], p);
                if (j < M) h = imax(h, d1[i - 1] + p.gap);
                cur[i] = h;
                mine.sum += (uint32_t)h;
                if (h >= mine.best) {
                    Result c = { h, i, j, 0 };
                    if (better(c, mine)) { mine.best = h; mine.i = i; mine.j = j; }
                }
            }
        }
        #pragma omp critical
        res = merge(res, mine);
    }
    for (int b = 0; b < 4; b++) free(buf[b]);
    return res;
}

/* Rows i0..i1, skewed columns c0..c0+T-1.
 * row[j] = newest computed value in column j; saved[i] = H[i-1][last column of the left tile]. */
static Result skew_tile(int i0, int i1, long long c0, int T, int M, const char *A,
                        const char *B, int *row, int *saved, Params p) {
    Result res = empty_result();
    for (int i = i0; i <= i1; i++) {
        long long a = c0 - i, b = a + T - 1;
        int lo = a < 1 ? 1 : (a > M ? M + 1 : (int)a);
        int hi = b > M ? M : (b < 1 ? 0 : (int)b);
        if (lo > hi) continue;                        /* this row does not touch the tile */
        int left = lo == 1 ? 0 : row[lo - 1];         /* H[i][lo-1]   */
        int diag = lo == 1 ? 0 : saved[i];            /* H[i-1][lo-1] */
        saved[i] = row[hi];                           /* H[i-1][hi], for the tile to the right */
        for (int j = lo; j <= hi; j++) {
            int up = row[j];
            int h = cell(diag, up, left, A[i] == B[j], p);
            h = imax(h, row[j + 1] + p.gap);          /* row[M+1] = 0 never wins */
            res.sum += (uint32_t)h;
            if (h > res.best) { res.best = h; res.i = i; res.j = j; }
            row[j] = left = h;
            diag = up;
        }
    }
    return res;
}

static Result tiled(int N, int M, int T, const char *A, const char *B, Params p) {
    int *row   = (int *)xcalloc((size_t)M + 2, sizeof(int));
    int *saved = (int *)xcalloc((size_t)N + 1, sizeof(int));
    int rows = (N - 1) / T + 1;
    int cols = (int)(((long long)N + M - 2) / T + 1);     /* c = i + j runs from 2 to N + M */
    Result res = empty_result();
    #pragma omp parallel
    {
        Result mine = empty_result();
        for (int d = 0; d <= rows + cols - 2; d++) {
            int lo = imax(0, d - cols + 1), hi = imin(rows - 1, d);
            #pragma omp for schedule(dynamic, 1)
            for (int I = lo; I <= hi; I++) {
                int i0 = I * T + 1, i1 = imin(N, i0 + T - 1);
                long long c0 = (long long)(d - I) * T + 2;
                mine = merge(mine, skew_tile(i0, i1, c0, T, M, A, B, row, saved, p));
            }
        }
        #pragma omp critical
        res = merge(res, mine);
    }
    free(row); free(saved);
    return res;
}

int main(int argc, char **argv) {
    int N, M, id;
    int T = read_args(argc, argv, &N, &M, &id, 512);
    Params p = params_for_id(id);
    char *A = make_seq(2 * p.seed, 1, N), *B = make_seq(2 * p.seed + 1, 1, M);
    T = imin(T, imax(N, M));
    int plain = argc > 4 && atoi(argv[4]) == 1;
    double t0 = omp_get_wtime();
    Result res = plain ? wavefronts(N, M, A, B, p) : tiled(N, M, T, A, B, p);
    print_result(res, omp_get_wtime() - t0);
    return 0;
}
