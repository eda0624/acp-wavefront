/* tile.h - compute one rectangular tile. Used by omp_tiled.c and mpi_pipeline.c.
 *
 * Tile = rows i0..i1, columns j0..j1. Only its borders are stored:
 *
 *   top[j]   before: H[i0-1][j]  (bottom row of the tile above)
 *            after:  H[i1][j]    (our bottom row, for the tile below)
 *   left[r]  before: H[i0-1+r][j0-1], r = 0..height  (last column of the left tile)
 *            after:  H[i0-1+r][j1]                   (our last column, for the right tile)
 *
 * left[0] is the corner H[i0-1][j0-1]. It must travel with the column, because
 * top[j0-1] was already overwritten when the left tile finished.
 */
#ifndef TILE_H
#define TILE_H
#include "common.h"

static Result compute_tile(int i0, int i1, int j0, int j1, const char *A, const char *B,
                           int *top, int *left, Params p) {
    Result res = empty_result();
    if (i1 < i0 || j1 < j0) return res;     /* empty tile: borders stay as they are */

    int next_corner = top[j1];              /* H[i0-1][j1], saved before it is overwritten */
    int first_diag = left[0];
    for (int i = i0; i <= i1; i++) {
        int r = i - i0 + 1;
        int diag = first_diag;              /* H[i-1][j-1] */
        int l = left[r];                    /* H[i][j-1]   */
        first_diag = l;                     /* corner for the next row */
        for (int j = j0; j <= j1; j++) {
            int up = top[j];                /* still H[i-1][j] */
            int h = cell(diag, up, l, A[i] == B[j], p);
            res.sum += (uint32_t)h;
            if (h > res.best) { res.best = h; res.i = i; res.j = j; }  /* '>' keeps the first */
            top[j] = h;
            diag = up;
            l = h;
        }
        left[r] = l;
    }
    left[0] = next_corner;
    return res;
}
#endif
