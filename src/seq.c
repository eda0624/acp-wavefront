/* seq.c - Part A.1: sequential baseline, row by row, two row buffers, O(M) memory. */
#include <omp.h>
#include "common.h"

int main(int argc, char **argv) {
    int N, M, id;
    read_args(argc, argv, &N, &M, &id, 1);
    Params p = params_for_id(id);
    char *A = make_seq(2 * p.seed, 1, N), *B = make_seq(2 * p.seed + 1, 1, M);
    int *prev = (int *)xcalloc((size_t)M + 1, sizeof(int));   /* row i-1 */
    int *curr = (int *)xcalloc((size_t)M + 1, sizeof(int));   /* row i, curr[0] = 0 */
    Result res = empty_result();

    double t0 = omp_get_wtime();
    for (int i = 1; i <= N; i++) {
        int left = 0;                                          /* H[i][0] */
        for (int j = 1; j <= M; j++) {
            int h = cell(prev[j - 1], prev[j], left, A[i] == B[j], p);
            res.sum += (uint32_t)h;
            if (h > res.best) { res.best = h; res.i = i; res.j = j; }
            curr[j] = left = h;
        }
        int *t = prev; prev = curr; curr = t;                  /* swap the two rows */
    }
    print_result(res, omp_get_wtime() - t0);
    free(A); free(B); free(prev); free(curr);
    return 0;
}
