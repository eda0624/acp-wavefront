#!/bin/bash
# Runs every measurement of the report and writes the raw output to logs/.
#   ./run_all.sh cpu     sequential, OpenMP, MPI     (about 15-25 minutes)
#   ./run_all.sh gpu     CUDA                        (about 5-10 minutes)
#   ./run_all.sh all     both
# Settings: ID=9  RUNS=5  NS=40000 (sweeps)  NL=100000 (graded size)
cd "$(dirname "$0")"
WHAT=${1:-all}
ID=${ID:-9}; RUNS=${RUNS:-5}; NS=${NS:-40000}; NL=${NL:-100000}
CORES=$(getconf _NPROCESSORS_ONLN)
if [ "$(uname)" = Darwin ]; then
    MODEL=$(sysctl -n machdep.cpu.brand_string)
    PHYS=$(sysctl -n hw.physicalcpu)
    FAST=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo "$PHYS")   # performance cores
    MEMORY="$(($(sysctl -n hw.memsize) / 1073741824)) GB"
    POWER=$(pmset -g batt | head -1 | cut -d"'" -f2)
    export TMPDIR=/tmp                                  # Open MPI needs a short path
else
    MODEL=$(lscpu | grep '^Model name' | head -1 | cut -d: -f2 | xargs)
    PHYS=$(lscpu -p=CORE,SOCKET | grep -v '^#' | sort -u | wc -l)
    FAST=$PHYS
    MEMORY=$(free -h | awk '/^Mem/ {print $2}')
    export OMP_PLACES=cores OMP_PROC_BIND=close         # one thread per physical core first
fi
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
MPIRUN="mpirun --oversubscribe"
mkdir -p logs

powers() {   # 1 2 4 ... up to $1, and $1 itself
    local p=1; while [ $p -lt "$1" ]; do echo $p; p=$((p * 2)); done; echo "$1"
}
# rec LOG "labels" command...  -> RUNS lines "labels run=k | program output" in logs/LOG.log
rec() {
    local log="logs/$1.log" labels="$2" k; shift 2
    for k in $(seq "$RUNS"); do
        echo "$labels run=$k | $("$@" 2>/dev/null </dev/null)" | tee -a "$log"
    done
}
start() { : > "logs/$1.log"; echo "--- $1"; }

run_cpu() {
    make cpu || exit 1
    { echo "date: $(date)"; echo "Model name: $MODEL"
      echo "physical cores: $PHYS"; echo "logical cores: $CORES"; echo "fast cores: $FAST"
      echo "memory: $MEMORY"; echo "kernel: $(uname -srm)"
      [ -n "$POWER" ] && echo "power: $POWER"
      make -s info
      echo "mpi: $(mpirun --version | head -1)"; } | tee logs/hardware_cpu.log

    start seq
    for n in $NS $NL; do rec seq "prog=seq N=$n M=$n" bin/seq $n $n $ID; done

    start omp_tile_size
    export OMP_NUM_THREADS=$CORES
    for T in 32 64 128 256 512 1024 2048 4096; do
        rec omp_tile_size "prog=omp_tiled N=$NS M=$NS threads=$CORES T=$T" bin/omp_tiled $NS $NS $ID $T; done
    # best T = smallest median; used for all later runs
    BT=$(python3 scripts/best.py logs/omp_tile_size.log T); echo "best T = $BT"

    start omp_scaling
    for t in $(powers "$CORES"); do
        export OMP_NUM_THREADS=$t
        rec omp_scaling "prog=omp_diag N=$NS M=$NS threads=$t" bin/omp_diag $NS $NS $ID
        rec omp_scaling "prog=omp_tiled N=$NS M=$NS threads=$t T=$BT" bin/omp_tiled $NS $NS $ID $BT
    done
    start omp_large
    export OMP_NUM_THREADS=$CORES
    rec omp_large "prog=omp_diag N=$NL M=$NL threads=$CORES" bin/omp_diag $NL $NL $ID
    rec omp_large "prog=omp_tiled N=$NL M=$NL threads=$CORES T=$BT" bin/omp_tiled $NL $NL $ID $BT

    start pingpong
    for k in $(seq "$RUNS"); do $MPIRUN -np 2 bin/pingpong </dev/null | sed "s/^/run=$k | /" | tee -a logs/pingpong.log; done

    P=$FAST; [ "$P" -lt 2 ] && P=2                  # equal cores for the model, at least 2 ranks
    start mpi_block
    for b in 1 2 4 8 16 32 64 128 256 512 1024 2048 4096; do
        rec mpi_block "prog=mpi N=$NS M=$NS P=$P Bh=$b" $MPIRUN -np $P bin/mpi_pipeline $NS $NS $ID $b; done
    BB=$(python3 scripts/best.py logs/mpi_block.log Bh); echo "best Bh = $BB"
    start mpi_strong; start mpi_weak
    for p in $(powers "$CORES"); do
        rec mpi_strong "prog=mpi N=$NS M=$NS P=$p Bh=$BB" $MPIRUN -np $p bin/mpi_pipeline $NS $NS $ID $BB
        m=$((p * NS / 4))
        rec mpi_weak "prog=mpi N=$NS M=$m P=$p Bh=$BB" $MPIRUN -np $p bin/mpi_pipeline $NS $m $ID $BB
    done
    start mpi_large
    rec mpi_large "prog=mpi N=$NL M=$NL P=$P Bh=$BB" $MPIRUN -np $P bin/mpi_pipeline $NL $NL $ID $BB

    start skew_cpu                                  # extension D3
    rec skew_cpu "prog=seq_skew N=$NL M=$NL" bin/seq_skew $NL $NL $ID
    rec skew_cpu "prog=omp_skew N=$NL M=$NL threads=$CORES T=1" bin/omp_skew $NL $NL $ID 1
    rec skew_cpu "prog=omp_skew N=$NL M=$NL threads=$CORES T=$BT" bin/omp_skew $NL $NL $ID $BT

    start memory                                    # peak resident memory at the graded size
    for x in seq omp_diag omp_tiled omp_skew; do
        bash scripts/peak.sh "prog=$x N=$NL M=$NL" bin/$x $NL $NL $ID | tee -a logs/memory.log; done
    $MPIRUN -np $P bash scripts/peak.sh "prog=mpi_rank N=$NL M=$NL" bin/mpi_pipeline $NL $NL $ID \
        2>/dev/null </dev/null | tee -a logs/memory.log
}

run_gpu() {
    make gpu || exit 1
    { echo "date: $(date)"
      echo "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1)"
      echo "nvcc: $(nvcc --version | grep release)"; echo "flags: $(grep '^NVFLAGS' Makefile | cut -d= -f2- | xargs)"
      echo "host: $(lscpu | grep '^Model name' | cut -d: -f2 | xargs)"; } | tee logs/hardware_gpu.log
    start cuda_launch
    rec cuda_launch "prog=launch" bin/cuda_launch
    start cuda
    for n in 10000 $NS $NL; do rec cuda "prog=naive N=$n M=$n" bin/cuda_naive $n $n $ID; done
    for T in 32 64 128 256 512; do rec cuda "prog=tiled N=$NL M=$NL T=$T" bin/cuda_tiled $NL $NL $ID $T; done
    for T in 128 256 512 1024;  do rec cuda "prog=opt N=$NL M=$NL T=$T" bin/cuda_opt $NL $NL $ID $T; done
    BG=$(grep 'prog=opt' logs/cuda.log > logs/.opt; python3 scripts/best.py logs/.opt T); rm -f logs/.opt
    echo "best T of cuda_opt = $BG"
    start skew_gpu
    for T in 1 128 256 512; do rec skew_gpu "prog=cuda_skew N=$NL M=$NL T=$T" bin/cuda_skew $NL $NL $ID $T; done
    start memory_gpu
    for x in cuda_naive cuda_tiled cuda_opt cuda_skew; do
        echo "prog=$x N=$NL M=$NL $(bin/$x $NL $NL $ID 2>&1 >/dev/null | grep gpu_memory)" | tee -a logs/memory_gpu.log; done

    # Profiling: used if the tools exist on this machine (see README)
    NCU=$(command -v ncu || ls /usr/local/cuda/bin/ncu /opt/nvidia/nsight-compute/*/ncu 2>/dev/null | tail -1)
    NSYS=$(command -v nsys || ls /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | tail -1)
    if [ -n "$NCU" ]; then
        # three launches from the middle of the run, where the tile-diagonal is longest
        "$NCU" --kernel-name opt_kernel --launch-skip $((NL / BG - 1)) --launch-count 3 \
            --section SpeedOfLight --section Occupancy --section LaunchStats \
            --section WarpStateStats --section MemoryWorkloadAnalysis \
            bin/cuda_opt $NL $NL $ID "$BG" > logs/nsight_compute.log 2>&1
        echo "Nsight Compute: logs/nsight_compute.log"
    else echo "ncu not found: no Nsight Compute log"; fi
    if [ -n "$NSYS" ]; then
        for x in "cuda_naive $NS $NS $ID" "cuda_opt $NL $NL $ID $BG"; do
            echo "### $x"; "$NSYS" profile --trace=cuda --stats=true --force-overwrite=true -o /tmp/nsys_run bin/$x 2>&1 | grep -v '^\[[0-9]/'   # without progress bars
        done > logs/nsight_systems.log
        echo "Nsight Systems: logs/nsight_systems.log"
    else echo "nsys not found: no Nsight Systems log"; fi
}
case $WHAT in cpu) run_cpu;; gpu) run_gpu;; all) run_cpu; run_gpu;; *) echo "use cpu, gpu or all"; exit 1;; esac
echo "done, raw logs are in logs/"
