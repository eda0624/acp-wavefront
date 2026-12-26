/* omp_tiled.c - Part A.3: T x T tiles, wavefront over tile-diagonals.
 * Usage: omp_tiled N M ID [T] */
#include <omp.h>
#include "tile.h"

int main(int argc, char **argv) {
    int N, M, id;
    int T = read_args(argc, argv, &N, &M, &id, 512);
    T = imin(T, imax(N, M));
    Params p = params_for_id(id);
    char *A = make_seq(2 * p.seed, 1, N), *B = make_seq(2 * p.seed + 1, 1, M);
    int rows = (N - 1) / T + 1, cols = (M - 1) / T + 1;       /* number of tiles, rounded up */
    int *top  = (int *)xcalloc((size_t)M + 1, sizeof(int));                 /* O(M) */
    int *left = (int *)xcalloc((size_t)rows * ((size_t)T + 1), sizeof(int)); /* O(N) */
    Result res = empty_result();

    double t0 = omp_get_wtime();
    #pragma omp parallel
    {
        Result mine = empty_result();
        for (int d = 0; d <= rows + cols - 2; d++) {          /* tile-diagonal I + J = d */
            int lo = imax(0, d - cols + 1), hi = imin(rows - 1, d);
            #pragma omp for schedule(dynamic, 1)
            for (int I = lo; I <= hi; I++) {
                int J = d - I;
                int i0 = I * T + 1, i1 = imin(N, i0 + T - 1); /* last tile may be smaller */
                int j0 = J * T + 1, j1 = imin(M, j0 + T - 1);
                mine = merge(mine, compute_tile(i0, i1, j0, j1, A, B, top,
                                                left + (size_t)I * (T + 1), p));
            }                                                 /* implicit barrier */
        }
        #pragma omp critical
        res = merge(res, mine);
    }
    print_result(res, omp_get_wtime() - t0);
    return 0;
}
