/* mpi_pipeline.c - Part B.2/B.3: columns split over ranks, block rows run as a pipeline.
 * Usage: mpirun -np P mpi_pipeline N M ID [Bh] */
#include <mpi.h>
#include <stddef.h>
#include "tile.h"

/* Reduction operator with the tie-break of Section 2.3. MPI_MAXLOC only knows
 * (value, one index) and only sees one candidate per rank, so we compare (best, i, j). */
static void better_op(void *in, void *inout, int *len, MPI_Datatype *type) {
    (void)type;
    Result *a = (Result *)in, *b = (Result *)inout;
    for (int k = 0; k < *len; k++) if (better(a[k], b[k])) b[k] = a[k];
}

int main(int argc, char **argv) {
    int rank, P, N, M, id;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    int Bh = read_args(argc, argv, &N, &M, &id, 128);
    Bh = imin(Bh, N);
    Params p = params_for_id(id);

    /* Rank r owns columns first..last; the sizes differ by at most one column. */
    int first = (int)((long long)M * rank / P) + 1;
    int last  = (int)((long long)M * (rank + 1) / P);
    int m = last - first + 1;                               /* may be 0 if P > M */
    char *A = make_seq(2 * p.seed, 1, N);
    char *B = make_seq(2 * p.seed + 1, first, last);        /* only our part, local index 1..m */
    int *top  = (int *)xcalloc((size_t)m + 1, sizeof(int)); /* H[previous block's last row][.] */
    int *left = (int *)xcalloc((size_t)Bh + 1, sizeof(int));
    Result mine = empty_result();

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int i0 = 1; i0 <= N; i0 += Bh) {
        int i1 = imin(N, i0 + Bh - 1), h = i1 - i0 + 1;
        if (rank > 0)                                       /* corner + h values */
            MPI_Recv(left, h + 1, MPI_INT, rank - 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        else
            for (int r = 0; r <= h; r++) left[r] = 0;       /* H[i][0] = 0 */
        mine = merge(mine, compute_tile(i0, i1, 1, m, A, B, top, left, p));
        if (rank < P - 1)
            MPI_Send(left, h + 1, MPI_INT, rank + 1, 0, MPI_COMM_WORLD);
        if (i1 == N) break;                                 /* avoids int overflow of i0 */
    }
    if (mine.best >= 0) mine.j += first - 1;                /* local -> global column */
    else mine.i = mine.j = N;                               /* empty rank: never wins */

    /* Global result: checksum with MPI_SUM, best position with our own operator. */
    Result res = mine;
    uint32_t sum = 0;
    MPI_Datatype triple;
    MPI_Type_contiguous(sizeof(Result), MPI_BYTE, &triple);
    MPI_Type_commit(&triple);
    MPI_Op op;
    MPI_Op_create(better_op, 1 /* commutative */, &op);
    MPI_Reduce(&mine.sum, &sum, 1, MPI_UINT32_T, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&mine, &res, 1, triple, op, 0, MPI_COMM_WORLD);
    double local = MPI_Wtime() - t0, seconds = 0;
    MPI_Reduce(&local, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) { res.sum = sum; print_result(res, seconds); }
    MPI_Op_free(&op); MPI_Type_free(&triple);
    free(A); free(B); free(top); free(left);
    MPI_Finalize();
    return 0;
}
