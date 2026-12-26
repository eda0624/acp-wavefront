/* omp_diag.c - Part A.2: one parallel loop per anti-diagonal, three diagonals in memory.
 * Cells with i + j = d depend only on diagonals d-1 and d-2, so they are independent. */
#include <omp.h>
#include "common.h"

int main(int argc, char **argv) {
    int N, M, id;
    read_args(argc, argv, &N, &M, &id, 1);
    Params p = params_for_id(id);
    char *A = make_seq(2 * p.seed, 1, N), *B = make_seq(2 * p.seed + 1, 1, M);
    /* Each buffer is indexed by the row i. The borders are zero without extra work:
     * index 0 (H[0][j]) is never written, and index d of buffer d%3 (H[d][0]) is first
     * written on diagonal d+3, after it was last needed on diagonal d+2. */
    int *buf[3];
    for (int b = 0; b < 3; b++) buf[b] = (int *)xcalloc((size_t)N + 2, sizeof(int));
    Result res = empty_result();

    double t0 = omp_get_wtime();
    #pragma omp parallel
    {
        Result mine = empty_result();                 /* private: no sharing between threads */
        for (int d = 2; d <= N + M; d++) {
            int *cur = buf[d % 3];                    /* diagonal d   */
            const int *d1 = buf[(d + 2) % 3];         /* diagonal d-1 */
            const int *d2 = buf[(d + 1) % 3];         /* diagonal d-2 */
            int lo = imax(1, d - M), hi = imin(N, d - 1);

            #pragma omp for schedule(static)          /* implicit barrier at the end */
            for (int i = lo; i <= hi; i++) {
                int j = d - i;
                int h = cell(d2[i - 1], d1[i - 1], d1[i], A[i] == B[j], p);
                cur[i] = h;
                mine.sum += (uint32_t)h;
                if (h >= mine.best) {                 /* '>=': a tie must be compared by (i,j) */
                    Result c = { h, i, j, 0 };
                    if (better(c, mine)) { mine.best = h; mine.i = i; mine.j = j; }
                }
            }
        }
        #pragma omp critical
        res = merge(res, mine);
    }
    print_result(res, omp_get_wtime() - t0);
    return 0;
}
