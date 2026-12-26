/* pingpong.c - Part B.1: time to send n bytes between two ranks, n = 1 B .. 16 MB.
 * Prints one line per size: n and T(n) = half of the round-trip time. */
#include <mpi.h>
#include "common.h"

int main(int argc, char **argv) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 2) { if (!rank) fprintf(stderr, "run with exactly 2 ranks\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
    int max = 16 * 1024 * 1024;
    char *buf = (char *)xcalloc((size_t)max, 1);

    for (int n = 1; n <= max; n *= 2) {
        int reps = n <= 4096 ? 2000 : n <= 262144 ? 200 : 20;
        double t0 = 0;
        for (int k = -reps / 10; k < reps; k++) {        /* negative k: warm-up, not timed */
            if (k == 0) { MPI_Barrier(MPI_COMM_WORLD); t0 = MPI_Wtime(); }
            if (rank == 0) {
                MPI_Send(buf, n, MPI_CHAR, 1, 0, MPI_COMM_WORLD);
                MPI_Recv(buf, n, MPI_CHAR, 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            } else {
                MPI_Recv(buf, n, MPI_CHAR, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                MPI_Send(buf, n, MPI_CHAR, 0, 0, MPI_COMM_WORLD);
            }
        }
        if (rank == 0) printf("bytes=%d seconds=%.9f\n", n, (MPI_Wtime() - t0) / reps / 2);
    }
    free(buf);
    MPI_Finalize();
    return 0;
}
