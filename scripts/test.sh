#!/bin/bash
# Checks every program that has been built. Compares best, i, j and checksum with
#  (1) the public test cases of the handout (ID 0) and
#  (2) reference.c, which stores the full table, on awkward sizes for the personal ID.
cd "$(dirname "$0")/.."
ID=${ID:-9}
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
total=0; bad=0
check() {   # check "expected" command...
    local want="$1"; shift
    [ -x "bin/$PROG" ] || return
    local got; got=$("$@" 2>/dev/null </dev/null | sed 's/ time=.*//')
    total=$((total + 1))
    if [ "$got" != "$want" ]; then bad=$((bad + 1)); echo "WRONG: $*"; echo "  got  $got"; echo "  want $want"; fi
}
all_versions() {   # all_versions N M ID "expected plain" "expected skewed"
    local s="$1 $2 $3" T P
    PROG=seq;       check "$4" bin/seq $s
    PROG=seq_skew;  check "$5" bin/seq_skew $s
    for t in 1 3; do
        export OMP_NUM_THREADS=$t
        PROG=omp_diag;  check "$4" bin/omp_diag $s
        PROG=omp_tiled; for T in 7 64 512; do check "$4" bin/omp_tiled $s $T; done
        PROG=omp_skew;  for T in 1 7 512; do check "$5" bin/omp_skew $s $T; done
    done
    PROG=mpi_pipeline
    for P in 1 2 3; do for T in 13 128; do
        check "$4" mpirun --oversubscribe -np $P bin/mpi_pipeline $s $T; done; done
    PROG=cuda_naive; check "$4" bin/cuda_naive $s
    PROG=cuda_tiled; for T in 32 64 128 256 512; do check "$4" bin/cuda_tiled $s $T; done
    PROG=cuda_opt;   for T in 128 256 512 1024;  do check "$4" bin/cuda_opt $s $T; done
    PROG=cuda_skew;  for T in 1 128 256 512;     do check "$5" bin/cuda_skew $s $T; done
}
echo "== public test cases (ID 0)"
all_versions 10 10 0       "best=4 i=3 j=5 checksum=53"                "best=4 i=3 j=5 checksum=53"
all_versions 1000 1000 0   "best=22 i=356 j=813 checksum=1026557"      "best=22 i=356 j=812 checksum=1228663"
all_versions 2000 3000 0   "best=24 i=1994 j=2135 checksum=6187447"    "best=28 i=104 j=2413 checksum=7390761"
all_versions 20000 20000 0 "best=32 i=4969 j=18131 checksum=411094352" "best=34 i=10207 j=3470 checksum=489273430"
echo "== awkward sizes against the full table (ID $ID)"
for size in "1 1" "1 700" "700 1" "33 64" "513 512" "1025 300" "300 1500"; do
    plain=$(bin/reference $size $ID 1 | sed 's/ time=.*//')
    skew=$(bin/reference $size $ID 2 | sed 's/ time=.*//')
    all_versions $size $ID "$plain" "$skew"
done
echo "checks: $total   wrong: $bad"
[ $bad -eq 0 ]
