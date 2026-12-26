/* common.h - everything the sequential, OpenMP, MPI and CUDA versions share. */
#ifndef COMMON_H
#define COMMON_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef __CUDACC__
#define HD __host__ __device__      /* compile the function for CPU and GPU */
#else
#define HD
#endif

/* ---------- Section 2.1: sequence generator, copied from the handout ---------- */
HD static inline uint32_t fmix32(uint32_t x) { /* MurmurHash3 finalizer */
    x ^= x >> 16; x *= 0x85EBCA6Bu;
    x ^= x >> 13; x *= 0xC2B2AE35u;
    x ^= x >> 16; return x;
}
/* k-th character (k = 1, 2, ...) of the sequence with stream id sid */
HD static inline char seq_char(uint32_t sid, uint32_t k) {
    return "ACGT"[fmix32(sid ^ (k * 0x9E3779B9u)) >> 30];
}

/* ---------- Section 3: personal parameters ---------- */
typedef struct { int match, mismatch, gap; uint32_t seed; } Params;

static inline Params params_for_id(int k) {
    static const int match[8]    = { 2,  3,  2,  3,  2,  3,  2,  3};
    static const int mismatch[8] = {-3, -3, -2, -4, -4, -3, -3, -4};
    static const int gap[8]      = {-4, -5, -4, -5, -3, -6, -5, -6};
    Params p = { match[k % 8], mismatch[k % 8], gap[k % 8], 1000u * (uint32_t)k + 17u };
    return p;
}

/* ---------- Section 2.3: result, tie-break and output ---------- */
typedef struct { int best, i, j; uint32_t sum; } Result;

/* best = -1 is smaller than every cell, so the first cell always replaces it. */
HD static inline Result empty_result(void) { Result r = {-1, 0, 0, 0}; return r; }

/* 1 if (best,i,j) of a wins over b: higher score, then smaller i, then smaller j. */
HD static inline int better(Result a, Result b) {
    if (a.best != b.best) return a.best > b.best;
    if (a.i != b.i) return a.i < b.i;
    return a.j < b.j;
}
/* Combine the results of two disjoint sets of cells. The order does not matter. */
HD static inline Result merge(Result a, Result b) {
    Result r = better(b, a) ? b : a;
    r.sum = a.sum + b.sum;          /* uint32_t: wraps modulo 2^32 as required */
    return r;
}
static inline void print_result(Result r, double seconds) {
    printf("best=%d i=%d j=%d checksum=%u time=%.6f\n", r.best, r.i, r.j, r.sum, seconds);
}

/* ---------- small helpers ---------- */
HD static inline int imax(int a, int b) { return a > b ? a : b; }
HD static inline int imin(int a, int b) { return a < b ? a : b; }

/* H[i][j] from its three neighbours */
HD static inline int cell(int diag, int up, int left, int same, Params p) {
    int h = diag + (same ? p.match : p.mismatch);
    h = imax(h, up + p.gap);
    h = imax(h, left + p.gap);
    return imax(h, 0);
}

static inline void *xcalloc(size_t n, size_t size) {
    void *p = calloc(n ? n : 1, size);
    if (!p) { fprintf(stderr, "out of memory\n"); exit(1); }
    return p;
}
/* characters first..last of stream sid, stored so that s[k - first + 1] is character k */
static inline char *make_seq(uint32_t sid, int first, int last) {
    char *s = (char *)xcalloc((size_t)(last - first + 2), 1);
    for (int k = first; k <= last; k++) s[k - first + 1] = seq_char(sid, (uint32_t)k);
    return s;
}
/* read "N M ID [extra]" from the command line; returns extra or its default */
static inline int read_args(int argc, char **argv, int *N, int *M, int *id, int def) {
    if (argc < 4 || (*N = atoi(argv[1])) < 1 || (*M = atoi(argv[2])) < 1 ||
        (*id = atoi(argv[3])) < 0) {
        fprintf(stderr, "usage: %s N M ID [tile/block size]   (N, M >= 1)\n", argv[0]);
        exit(1);
    }
    int x = argc > 4 ? atoi(argv[4]) : def;
    return x >= 1 ? x : def;
}
#endif
