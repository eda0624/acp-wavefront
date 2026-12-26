---
title: "Wavefronts at Scale: Parallel Local Sequence Alignment with OpenMP, MPI and CUDA"
subtitle: "Advances in Computer Programming Term Project"
student: Eda Selmani
---

# 1. Problem and setup

The Smith-Waterman recurrence fills an N × M table H in which every cell depends on its left, upper and upper-left neighbors. The programs report the largest value, its first position in row-major order and the sum of all cells modulo 2³². The table for the graded sizes would need 40 GB, so no version stores it: all of them keep only O(N + M) values.

**Personal parameters.** k = 9, k mod 8 = 1: match = 3, mismatch = −3, gap = −5, seed = 9017. For N = M = {{NL}} all versions print:

`{{result_line}}`

**Correctness.** `scripts/test.sh` compares every program with the four public cases (ID 0) and with `reference.c`, which stores the full table, on awkward sizes such as 1 × 700, 513 × 512 and 1025 × 300 for ID 9.

**Method.** Every time is the median of the runs in the log file named next to it. Speedup is always measured against the sequential program `seq` at the same size. Throughput is GCUPS = N·M / time / 10⁹.

{{hw_cpu}}

{{#gpu}}
{{hw_gpu}}
{{/gpu}}

# 2. Summary of results

N = M = {{NL}} (logs: `seq`, `omp_large`, `mpi_large`, `cuda`).

{{summary}}

Peak memory at the same size (logs: `memory`, `memory_gpu`). The full table would need about 38,000 MB.

{{memory}}

# 3. Part A: sequential and OpenMP

**Sequential.** Two row buffers, swapped after each row. It reaches {{seq_gcups}} GCUPS. One cell costs t~c~ = {{tc}} s, measured at N = M = {{NS}}. The loop cannot be vectorized directly, because each cell needs the cell to its left.

**Anti-diagonal version.** Cells with i + j = d depend only on diagonals d − 1 and d − 2, so one diagonal is a parallel loop. Three buffers indexed by the row i are enough. The range of i is max(1, d − M) to min(N, d − 1).

**Tiled version.** The table is cut into T × T tiles and the wavefront runs over tiles. A tile needs only its borders: `top[j]`, the row above it, and `left[0..T]`, the column to its left. `left[0]` is the corner cell. It must be saved separately, because `top` at that column has already been overwritten by the left tile.

**Tie-break.** Each thread keeps its own best cell. Inside a tile the cells are visited in row-major order, so `>` keeps the first one. Results are combined with `better()`: higher score, then smaller i, then smaller j. This is a total order, so the order in which threads finish does not matter.

![Figure 1. Tiled OpenMP version against the tile size, {{cores}} threads, N = M = {{NS}} (log: omp_tile_size).](fig_tile.png){width=11cm}

**Choice of T.** The best size is T = {{BT}}. With T = {{Tmin}} the run takes {{tmin_ratio}} times as long: there are {{tiles_min}} tiles, and each one costs a scheduling step and a share of a barrier. With T = {{Tmax}} it takes {{tmax_ratio}} times as long. There the wavefront has few tiles, so threads wait: if all tiles took equally long, {{busy_max}} of the thread time would be useful, against {{busy_best}} for T = {{BT}}.

![Figure 2. OpenMP speedup, N = M = {{NS}} (log: omp_scaling).](fig_omp.png){width=11cm}

{{omp_table}}

**Comparison of the two versions.** {{tiled_vs_diag}} Three effects favor tiles:

- *Synchronization.* The anti-diagonal version passes {{barriers_diag}} barriers, the tiled one {{barriers_tile}}.
- *Cache.* A tile touches about 2T border values, which stay in the L1 or L2 cache for T² cells. The anti-diagonal version streams through three buffers of length N and through both sequences on every diagonal, and the cells written by one thread are read by another at the chunk borders, which move along the wavefront.
- *Load balance at the start and the end.* The first and last diagonals hold only a few cells but still cost a full barrier. With tiles the same ramp exists, but it consists of a few large pieces of work, and `schedule(dynamic,1)` hands them out one by one.

{{ht_note}}

# 4. Part B: MPI

## 4.1 Ping-pong

Two ranks send a message of n bytes back and forth, for n = 1 byte to 16 MB in powers of two. T(n) is half of the round-trip time, averaged over 20 to 2,000 round trips per size after a short warm-up.

![Figure 3. Ping-pong time and fitted line, two ranks on one machine (log: pingpong).](fig_pingpong.png){width=11cm}

The fit of T(n) = α + β·n gives **α = {{alpha}} µs** and **β = {{beta}} s/byte**, that is a bandwidth of {{bw}} GB/s. I minimized the relative error, because an ordinary least-squares fit would be decided by the 16 MB point alone and give a useless α. The largest deviation is {{pp_err}} at n = {{pp_err_n}} bytes, where the line is {{pp_dir}} the measurement. A single line cannot be exact: MPI sends small messages eagerly and large ones after a handshake, and the copy speed changes when the message no longer fits into a cache level. Both ranks ran on the same machine, so these are shared-memory values. No second machine was available for a measurement between nodes.

## 4.2 Pipeline and global result

Rank r owns columns ⌊Mr/P⌋ + 1 to ⌊M(r+1)/P⌋ and generates only this part of B. For every block row it receives Bₕ + 1 values from rank r − 1 (the corner and the last column), computes its block with the same tile function as Part A, and sends its own last column to rank r + 1. The communication is a chain without a cycle, so blocking send and receive cannot deadlock.

The checksum uses `MPI_Reduce` with `MPI_SUM` on `uint32_t`, which wraps modulo 2³² as required. `MPI_MAXLOC` is not enough for the position: it returns a value with one integer index and breaks ties by the smallest index. With the rank as index, a tie would go to the leftmost rank, although the first cell in row-major order may be in a smaller row on another rank. I therefore reduce the triple (best, i, j) with a user-defined operation that applies `better()`. It returns the maximum of a total order, so it is associative and commutative, and the result does not depend on the reduction tree.

## 4.3 Performance model

One stage computes a block of Bₕ · M/P cells and passes on one message of 4(Bₕ + 1) bytes:

$$T_{\text{stage}} = t_c B_h \frac{M}{P} + \alpha + 4\beta (B_h + 1)$$

There are N/Bₕ block rows, and the last rank starts P − 1 stages after the first one:

$$T(B_h) = \left(\frac{N}{B_h} + P - 1\right)\left(t_c B_h \frac{M}{P} + \alpha + 4\beta (B_h + 1)\right)$$

Multiplying out leaves one term that falls with Bₕ, one that grows and a constant:

$$T(B_h) = \frac{N(\alpha + 4\beta)}{B_h} + (P-1)\left(t_c \frac{M}{P} + 4\beta\right) B_h + \text{const}$$

Setting the derivative to zero gives:

$$B_{\text{opt}} = \sqrt{\frac{N(\alpha + 4\beta)}{(P-1)\left(t_c M/P + 4\beta\right)}}$$

A high latency asks for larger blocks, a slow processor or many ranks for smaller ones. With the measured α, β and t~c~, N = M = {{NS}} and P = {{P}}, the prediction is **B~opt~ = {{bstar}}**.

![Figure 4. Predicted and measured pipeline time, P = {{P}}, N = M = {{NS}} (log: mpi_block).](fig_block.png){width=11cm}

{{block_table}}

The fastest measured height is Bₕ = {{BB}} ({{t_bb}} s). Bₕ = {{near}}, the measured height closest to the prediction, needs {{t_near}} s, which is {{loss}} slower.

**Discussion.** {{flat_note}} {{model_note}} For very small Bₕ the model misses the fixed cost of starting a block and the time a rank loses when its neighbor is briefly interrupted, which happens at each of the N/Bₕ messages. For very large Bₕ the ramp of P − 1 stages dominates, which the model contains.

## 4.4 Scaling

![Figure 5. MPI scaling with Bₕ = {{BBs}}: strong scaling at N = M = {{NS}}, weak scaling with constant cells per rank (logs: mpi_strong, mpi_weak).](fig_mpi.png){width=14cm}

{{mpi_table}}

For P = {{pmax}} and Bₕ = {{BBs}} the ramp of P − 1 stages is only {{ramp}} of all stages, so the pipeline itself costs little. {{mpi_note}}Larger losses come from ranks that share cores, cache and memory bandwidth, since all of them run on one machine.

# 5. Part C: CUDA

{{#gpu}}
**Results on the GPU.** Each kernel keeps an array of partial results in which an entry is written by exactly one thread per launch: one entry per row in the naive kernel, one per tile column in the tiled ones. A tile-diagonal contains at most one tile of each column, so there are no races and no atomics are needed. Inside a block the threads combine their results with a tree in shared memory. At the end a small kernel reduces the array with `merge()` in log₂ steps, and only 16 bytes are copied to the host.

## 5.1 Naive kernel

{{naive_table}}

For N = M = {{GN}} there are N + M − 1 = {{naive_launches}} launches. An empty launch costs {{launch_us}} µs on this system (log: `cuda_launch`), so launching alone accounts for up to {{naive_launch_time}} s of {{naive_time}} s ({{naive_share}}). Throughput grows with N, because longer diagonals spread this fixed cost over more cells. {{nsys_naive}} In addition, every cell reads three values and two characters from global memory and updates its row result there, and the short diagonals at both ends leave most of the GPU idle.

## 5.2 Tiled kernel

One block computes one T × T tile and thread t computes row t. The threads step along the cell anti-diagonals of the tile, with `__syncthreads()` after each of the 2T − 1 steps. The last three diagonals are in shared memory, and global memory holds only the borders. The best size is T = {{bt}} with {{tiled_gcups}} GCUPS, {{tiled_x}} times the naive kernel. It needs {{tiled_launches}} launches, which account for at most {{tiled_share}} of the time.

![Figure 6. CUDA throughput at N = M = {{GN}} (log: cuda).](fig_cuda.png){width=14cm}

{{cuda_table}}

**Effect of the tile size.** Small tiles mean many launches and few cells between border accesses. Large tiles have fewer launches, but also fewer tiles per diagonal, so fewer blocks run at once. In the tiled kernel a larger T also means more threads per block, and on average only about half of them have work, because the tile's own wavefront ramps up and down.

## 5.3 Optimized kernel

1. *Several cells per thread.* A block has 64 threads, and each owns R = T/64 rows. For T = {{bo}}, R = {{opt_R}}. A tile takes T + 63 = {{sync_opt}} steps, so one `__syncthreads()` pays for about {{opt_cps}} cells. In the tiled kernel with T = {{bt}} it is about {{tiled_cps}} cells.
2. *Registers instead of shared memory.* A thread keeps the left and diagonal values of its rows in registers. Only the bottom value of its strip goes through shared memory.
3. *Local copy of B.* The part of B that a tile needs is copied to shared memory once.

The result is {{opt_gcups}} GCUPS with T = {{bo}}, {{opt_x}} times the best tiled run.

**What limits it.** {{profile}}

{{limit}}The {{opt_launches}} launches account for at most {{opt_share}} of the run time, so launch overhead is {{launch_word}}. The longest tile-diagonal has {{opt_blocks}} blocks of 64 threads. The diagonals near both ends have fewer, so even more of the GPU is idle there.
{{/gpu}}

# 6. Part D: extension D3, skewed dependency

Each cell now also considers H[i−1][j+1] + gap for j < M. For ID 9 and N = M = {{NL}} the result is

`{{skew_line}}`

**Why the old anti-diagonals fail.** (i−1, j+1) has the same sum i + j as (i, j). The two cells lie on the same anti-diagonal, but one needs the other, so they cannot be computed at the same time.

**New wavefront.** We look for d = a·i + j such that all neighbors have a smaller d. The new neighbor requires a − 1 > 0, so the smallest integer is a = 2. With d = 2i + j the neighbors lie on d − 1 (left and upper right), d − 2 (above) and d − 3 (upper left). Four buffers replace three, and there are 2N + M − 2 wavefronts instead of N + M − 1. The average wavefront is therefore shorter and there is less parallelism.

**Tiles.** Square tiles in (i, j) no longer work either, because two neighboring tiles would need each other. With the skewed column c = i + j the neighbors of (i, c) are (i−1, c), (i, c−1), (i−1, c−1) and (i−1, c−2). None points to the right, so ordinary tiles in (i, c) are valid and run on tile-diagonals as before. In (i, j) they are parallelograms. The GPU version is the optimized kernel in these coordinates and keeps two old columns instead of one, because of the neighbor c − 2.

{{skew_table}}

Logs: `skew_cpu`, `skew_gpu`. Speedup is against the sequential D3 program, which takes {{skew_cost}} times as long as the plain one because of the additional comparison. The skewed tiles bring the same gain as in Parts A and C: fewer barriers on the CPU, fewer launches on the GPU and border values that stay in fast memory. {{skew_gpu_note}}

# 7. Limits of each version

- *Sequential:* the chain of dependent operations along a row, not memory. Both rows fit into the cache.
- *OpenMP anti-diagonal:* one barrier per diagonal, and data that moves between cores.
- *OpenMP tiled:* the number of cores, and the ramp at the start and end when T is large.
- *MPI:* the same cores. On one machine latency is so small that the block height hardly matters over a wide range. Between machines α would be much larger and so would B~opt~.
- *CUDA naive:* launch overhead and global memory traffic.
- *CUDA tiled and optimized:* see Section 5.3 for the measured evidence.

# Appendix A: how to reproduce

`make cpu && make gpu && make test`, then `bash run_all.sh all` and `python3 scripts/make_report.py`. All numbers in this report are read from `logs/` by that script.

# Appendix B: AI-usage statement

**Tool.** Claude (Anthropic).

**Used for.** Writing the source code of Parts A to D, the test and measurement scripts, the script that builds this report from the logs, the draft of the report text, and starting the GPU measurements on Google Colab.

**Not taken from the tool.** All timings, α, β, t~c~ and B~opt~ come from runs of the programs on the hardware listed in Section 1.

**An example where the tool was wrong.** In the first version of the tiled GPU kernel for D3, tiles completely outside the table were skipped. On the left side the condition only looked at the tile's own rows. The row above such a tile can still contain the cell j = 1, which is a border value of the next tile. When the tile was skipped, this value was lost and 0 was used instead. The score and its position were still correct. Only the checksum was wrong, for example 489273417 instead of 489273430 for the public 20,000 × 20,000 case. The comparison with the public results and with the full-table program showed it. The fix is one character in `src/cuda_skew.cu`: the condition compares with `hi * T + 1` instead of `hi * T + 2`.

**My own part.** I ran the tests and all CPU measurements on my MacBook. The first run was without the charger, so I repeated it with the charger connected, and the times were almost the same. I also ran the tiled version myself with tile sizes 32, 512 and 20000. The result was the same each time and only the run time changed, because the tile size affects the scheduling but not the calculation.
