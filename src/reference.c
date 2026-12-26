/* reference.c - stores the FULL table. Only for small tests (needs 4*N*M bytes).
 * Usage: reference N M ID [skew]   with skew = 1: plain recurrence, 2: extension D3 */
#include <omp.h>
#include "common.h"

int main(int argc, char **argv) {
    int N, M, id;
    int skew = read_args(argc, argv, &N, &M, &id, 1) == 2;
    Params p = params_for_id(id);
    char *A = make_seq(2 * p.seed, 1, N), *B = make_seq(2 * p.seed + 1, 1, M);
    size_t w = (size_t)M + 1;
    int *H = (int *)xcalloc(((size_t)N + 1) * w, sizeof(int));
    Result res = empty_result();
    double t0 = omp_get_wtime();
    for (int i = 1; i <= N; i++)
        for (int j = 1; j <= M; j++) {
            int h = 0;
            h = imax(h, H[(i-1)*w + j-1] + (A[i] == B[j] ? p.match : p.mismatch));
            h = imax(h, H[(i-1)*w + j] + p.gap);
            h = imax(h, H[i*w + j-1] + p.gap);
            if (skew && j < M) h = imax(h, H[(i-1)*w + j+1] + p.gap);
            H[i*w + j] = h;
            res.sum += (uint32_t)h;
            if (h > res.best) { res.best = h; res.i = i; res.j = j; }
        }
    print_result(res, omp_get_wtime() - t0);
    return 0;
}
