/* seq_skew.c - Extension D3 baseline: each cell also looks at H[i-1][j+1] + gap (j < M). */
#include <omp.h>
#include "common.h"

int main(int argc, char **argv) {
    int N, M, id;
    read_args(argc, argv, &N, &M, &id, 1);
    Params p = params_for_id(id);
    char *A = make_seq(2 * p.seed, 1, N), *B = make_seq(2 * p.seed + 1, 1, M);
    /* Column M+1 always holds 0. 0 + gap < 0 never wins, so "only when j < M" is automatic. */
    int *prev = (int *)xcalloc((size_t)M + 2, sizeof(int));
    int *curr = (int *)xcalloc((size_t)M + 2, sizeof(int));
    Result res = empty_result();

    double t0 = omp_get_wtime();
    for (int i = 1; i <= N; i++) {
        int left = 0;
        for (int j = 1; j <= M; j++) {
            int h = cell(prev[j - 1], prev[j], left, A[i] == B[j], p);
            h = imax(h, prev[j + 1] + p.gap);
            res.sum += (uint32_t)h;
            if (h > res.best) { res.best = h; res.i = i; res.j = j; }
            curr[j] = left = h;
        }
        int *t = prev; prev = curr; curr = t;
    }
    print_result(res, omp_get_wtime() - t0);
    return 0;
}
