"""Builds the report from the raw logs: python3 scripts/make_report.py
Reads logs/*.log and report/template.md, writes report/fig_*.png, report/report.md,
report/report.docx and report/report.pdf. No number is typed by hand."""
import os, re, subprocess, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from logs import LOGS, read, med, values

ROOT = os.path.join(LOGS, "..")
REP = os.path.join(ROOT, "report")
log = lambda name: read(os.path.join(LOGS, name + ".log"))
gcups = lambda n, m, t: n * m / t / 1e9
V = {"skew_gpu_note": ""}   # placeholder -> text
missing = []      # logs that do not exist yet

# ---------- plot style ----------
BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e8e8e8",
    "grid.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False, "axes.axisbelow": True})

def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(REP, name + ".png"), dpi=200); plt.close(fig)

def int_axis(ax, ticks, log2=True):
    if log2: ax.set_xscale("log", base=2)
    ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks]); ax.minorticks_off()

def table(head, rows):
    """Markdown table; the number of dashes sets the relative column width in pandoc."""
    width = [max(len(str(r[c])) for r in [head] + rows) + 3 for c in range(len(head))]
    return "\n".join(["| " + " | ".join(head) + " |",
                      "|" + "|".join((":" + "-" * w) if c == 0 else ("-" * w + ":") for c, w in enumerate(width)) + "|"]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])

def f(x, digits=3):
    return "n/a" if x is None else f"{x:#.{digits}g}".rstrip(".") if abs(x) < 1000 else f"{x:,.0f}"

def sci(x):
    m, e = f"{x:.2e}".split("e")
    return f"{m} × 10^{str(int(e)).replace('-', '−')}^"

def hardware(name):
    path = os.path.join(LOGS, name + ".log")
    if not os.path.exists(path): return None
    return {k.strip(): " ".join(v.split()) for k, v in
            (line.split(":", 1) for line in open(path) if ":" in line)}

# ---------- student, parameters ----------
student = hardware("../report/student") or {}
V["student"] = student.get("name", ""); V["student_id"] = student.get("student id", "")

# ---------- Part A and B ----------
def cpu():
    seq, scal, tile, large = log("seq"), log("omp_scaling"), log("omp_tile_size"), log("omp_large")
    hw = hardware("hardware_cpu")
    phys, cores = int(hw["physical cores"]), int(hw["logical cores"])
    fast = int(hw.get("fast cores", phys))
    V["hw_cpu"] = table(["Item", "Value"], [["CPU", hw.get("Model name")],
        ["Cores", f"{phys} physical, {cores} logical" + (f" ({fast} performance, {phys-fast} efficiency)" if fast < phys else "")], ["Memory", hw["memory"]],
        ["System", hw["kernel"]], ["Compiler", hw["compiler"]], ["Flags", "`" + hw["flags"] + "`"],
        ["MPI", hw["mpi"]]]
        + ([["Power", hw["power"]]] if "power" in hw else [])).replace("-:|\n", "-|\n")
    NS, NL = values(seq, "N")[0], values(seq, "N")[-1]
    ts, tl = med(seq, N=NS), med(seq, N=NL)
    tc = ts / NS / NS
    V.update(NS=f"{NS:,}", NL=f"{NL:,}", tc=sci(tc), seq_gcups=f(gcups(NL, NL, tl)), seq_time=f(tl))
    r = [x for x in seq if x["N"] == str(NL)][0]
    V["result_line"] = f"best={r['best']} i={r['i']} j={r['j']} checksum={r['checksum']}"

    # tile size
    Ts = values(tile, "T"); tt = [med(tile, T=T) for T in Ts]
    BT = Ts[int(np.argmin(tt))]
    fig, ax = plt.subplots(figsize=(5.2, 2.7))
    ax.plot(Ts, [gcups(NS, NS, t) for t in tt], "-o", color=BLUE)
    int_axis(ax, Ts); ax.set_ylim(0); ax.set_xlabel("tile size T"); ax.set_ylabel("GCUPS")
    save(fig, "fig_tile")
    def ideal(T, p):      # share of busy threads if all tiles take equally long
        K = -(-NS // T); slots = sum(-(-min(d, 2 * K - d) // p) for d in range(1, 2 * K))
        return K * K / (p * slots)
    V.update(BT=BT, cores=cores, phys=phys, barriers_diag=f"{2*NS-1:,}", barriers_tile=f"{2*-(-NS//BT)-1:,}",
             busy_best=f"{100*ideal(BT, cores):.0f}%", Tmax=Ts[-1], busy_max=f"{100*ideal(Ts[-1], cores):.0f}%",
             Tmin=Ts[0], tmin_ratio=f(tt[0] / min(tt)), tmax_ratio=f(tt[-1] / min(tt)),
             tiles_min=f"{(-(-NS//Ts[0]))**2:,}")
    # scaling
    th = values(scal, "threads")
    d = [med(scal, prog="omp_diag", threads=t) for t in th]
    k = [med(scal, prog="omp_tiled", threads=t) for t in th]
    fig, ax = plt.subplots(figsize=(5.2, 3))
    ax.plot(th, th, "--", color="#999999", lw=1.2, label="ideal")
    ax.plot(th, [ts / x for x in k], "-o", color=BLUE, label=f"tiled, T = {BT}")
    ax.plot(th, [ts / x for x in d], "-s", color=ORANGE, label="anti-diagonal")
    int_axis(ax, th, False); ax.set_ylim(0); ax.set_xlabel("threads"); ax.set_ylabel("speedup over sequential")
    ax.legend(); save(fig, "fig_omp")
    V["omp_table"] = table(["Threads", "Anti-diagonal (s)", "Speedup", "Tiled (s)", "Speedup", "Efficiency (tiled)"],
        [[t, f(a), f(ts / a), f(b), f(ts / b), f"{100*ts/b/t:.0f}%"] for t, a, b in zip(th, d, k)])
    ratio = d[-1] / k[-1]
    V["tiled_vs_diag"] = (f"At {th[-1]} threads the tiled version is {f(ratio)} times faster than the anti-diagonal one."
        if ratio > 1.03 else f"At {th[-1]} threads the two versions take about the same time on this machine "
        f"(ratio {f(ratio)}), so the effects below are small here." if ratio > 0.97 else
        f"At {th[-1]} threads the anti-diagonal version is {f(1/ratio)} times faster on this machine, "
        "so here the effects below are outweighed by others.")
    note = ""
    if d[-1] > ts:
        per = (d[-1] - ts / th[-1]) / (2 * NS - 1)
        note = (f"The anti-diagonal version is even slower than the sequential program and gets worse with more threads. An average "
                f"diagonal has {NS/2:,.0f} cells, which is only {NS/2*tc*1e6:.0f} µs of work for one core and {NS/2*tc*1e6/th[-1]:.0f} µs when {th[-1]} threads "
                f"share it. The measured time contains about {per*1e6:.0f} µs per diagonal on top of that for the barrier, for waking up "
                "waiting threads and for moving data between cores. The overhead is larger than the work. ")
    if fast < phys and fast in th and phys in th:
        gain = k[th.index(fast)] / k[th.index(phys)]
        note += (f"The processor has {fast} performance cores and {phys-fast} slower efficiency cores. Going from {fast} to {phys} threads makes the "
                 f"tiled version {f(gain)} times faster instead of {f(phys/fast)} times, " + ("because the additional threads run on the slower cores. " if gain > 1.05 else
                 "so the slower cores add almost nothing. ") +
                 "`schedule(dynamic,1)` helps here: a slow core simply takes fewer tiles. The static schedule of the anti-diagonal "
                 "version gives every core the same number of cells and waits for the slowest one at each barrier. ")
        e = ts / k[th.index(fast)] / fast
        if e < 0.8:
            note += (f"With {fast} threads the efficiency is only {100*e:.0f}%. The wavefront ramp explains little of this for T = {BT}. The MPI version, which has no "
                     "barriers, shows a similar loss in Section 4.4, so most of it probably comes from the machine and not from "
                     "the algorithm. Possible reasons are a lower clock speed under full load, the shared L2 cache, and macOS moving threads "
                     "to efficiency cores, since it does not allow binding threads to cores. I did not measure these separately. ")
    elif cores > phys:
        note += (f"The machine has {phys} physical cores but {cores} logical ones. Beyond {phys} threads two threads share the arithmetic "
                 "units of one core, so the curve must flatten there even for perfect code. ")
    V["ht_note"] = note
    # ping-pong: least squares on the relative error, otherwise the 16 MB point decides everything
    pp = log("pingpong"); n = np.array(values(pp, "bytes"), float)
    T = np.array([med(pp, "seconds", bytes=int(x)) for x in n])
    (alpha, beta), *_ = np.linalg.lstsq(np.c_[1 / T, n / T], np.ones(len(n)), rcond=None)
    alpha, beta = max(alpha, 0.0), max(beta, 1e-15)
    err = (alpha + beta * n) / T - 1; w = int(np.argmax(abs(err)))
    V.update(alpha=f"{alpha*1e6:.3f}", beta=sci(beta), bw=f(1 / beta / 1e9), pp_err=f"{100*abs(err[w]):.0f}%",
             pp_err_n=f"{int(n[w]):,}", pp_dir="above" if err[w] > 0 else "below", t1b=f"{T[0]*1e6:.3f}")
    fig, ax = plt.subplots(figsize=(5.2, 3))
    ax.loglog(n, T * 1e6, "o", color=BLUE, label="measured (median)")
    ax.loglog(n, (alpha + beta * n) * 1e6, "-", color=ORANGE, label="fit α + β·n")
    ax.set_xlabel("message size n (bytes)"); ax.set_ylabel("T(n) (µs)"); ax.legend(); save(fig, "fig_pingpong")

    # block height: model against measurement
    mb = log("mpi_block"); P = values(mb, "P")[0]; Bs = values(mb, "Bh")
    tm = [med(mb, Bh=b) for b in Bs]
    model = lambda b, N=NS, M=NS, P=P: (N / b + P - 1) * (tc * b * M / P + alpha + 4 * beta * (b + 1))
    star = float(np.sqrt(NS * (alpha + 4 * beta) / ((P - 1) * (tc * NS / P + 4 * beta))))
    x = np.geomspace(Bs[0], Bs[-1], 200)
    fig, ax = plt.subplots(figsize=(5.2, 3))
    ax.plot(x, model(x), "-", color=ORANGE, label="predicted"); ax.plot(Bs, tm, "o", color=BLUE, label="measured (median)")
    if Bs[0] <= star <= Bs[-1]:
        ax.axvline(star, color="#999999", lw=1, ls="--"); ax.text(star * 1.08, 0.03 * max(tm), "predicted optimum", color=MUTED)
    int_axis(ax, Bs); ax.set_ylim(0); ax.set_xlabel("block height Bₕ (rows)"); ax.set_ylabel("time (s)")
    ax.legend(loc="lower right"); save(fig, "fig_block")
    BB = Bs[int(np.argmin(tm))]
    near = min(Bs, key=lambda b: abs(np.log(b / star)))
    V.update(P=P, bstar=f"{star:.0f}", BB=BB, t_bb=f(min(tm)), near=near, t_near=f(med(mb, Bh=near)),
             loss=f"{100*(med(mb, Bh=near)/min(tm)-1):.1f}%", msgs=f"{-(-NS//near):,}")
    slow = med(mb, Bh=near) / min(tm) - 1
    V["flat_note"] = ("The curve is flat around the minimum, because both overhead terms are small there compared with the constant "
        "term N·M·t~c~/P. Small random changes in the run time can therefore move the measured optimum by a large factor, "
        "while the time itself hardly changes." if slow < 0.10 else
        "The constant term N·M·t~c~/P is much larger than both overhead terms, so the model predicts a flat curve. The measurement "
        "favours larger blocks: every block has costs that the model leaves out, such as starting the loops and "
        "waiting for a neighbour that was interrupted, and small blocks pay them more often." if BB > star else
        "The constant term N·M·t~c~/P is much larger than both overhead terms, so the model predicts a flat curve. The measurement "
        "favours smaller blocks: large ones leave more ranks waiting at the start and at the end than the model assumes.")
    V["block_table"] = table(["Bₕ", "Predicted (s)", "Measured (s)", "Measured / predicted"],
        [[b, f(model(b)), f(t), f(t / model(b))] for b, t in zip(Bs, tm)])
    r = np.array([t / model(b) for b, t in zip(Bs, tm)]); flat = r[len(r)//3: 2*len(r)//3+1].mean()
    V["model_note"] = (f"In the middle of the range the measured time is on average {f(flat)} times the prediction. "
        + ("The model is optimistic because t~c~ was measured with one process alone. With all ranks running, one cell costs more, "
           "probably for the same reasons as in Section 3. This factor is almost the same for all block heights, so it shifts the "
           "curve up but hardly moves the optimum." if flat > 1.05 else
           "The model is slightly pessimistic: a rank works on narrow blocks that stay in its cache, so one cell "
           "costs a little less than in the sequential run." if flat < 0.95 else
           "The model is therefore accurate where neither latency nor the pipeline ramp dominates."))

    # scaling
    st, wk = log("mpi_strong"), log("mpi_weak"); ps = values(st, "P")
    s = [med(st, P=p) for p in ps]; w_ = [med(wk, P=p) for p in ps]
    Mw = int([x for x in wk if x["P"] == "1"][0]["M"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.8))
    a1.plot(ps, ps, "--", color="#999999", lw=1.2, label="ideal"); a1.plot(ps, [ts / t for t in s], "-o", color=BLUE, label="MPI")
    a1.set_title("Strong scaling", loc="left", fontsize=9); a1.set_ylabel("speedup over sequential"); a1.legend()
    a2.axhline(1, ls="--", color="#999999", lw=1.2); a2.plot(ps, [w_[0] / t for t in w_], "-o", color=BLUE)
    a2.set_title("Weak scaling", loc="left", fontsize=9); a2.set_ylabel("efficiency T(1) / T(P)")
    for a in (a1, a2): int_axis(a, ps, False); a.set_ylim(0); a.set_xlabel("ranks P")
    save(fig, "fig_mpi")
    V["mpi_table"] = table(["P", "Strong: time (s)", "Speedup", "Efficiency", "Weak: M", "Time (s)", "Efficiency"],
        [[p, f(a), f(ts / a), f"{100*ts/a/p:.0f}%", f"{Mw*p:,}", f(b), f"{100*w_[0]/b:.0f}%"] for p, a, b in zip(ps, s, w_)])
    V["mpi_note"] = (f"Up to P = {fast} the ranks can run on the performance cores, with P = {phys} some must run on efficiency cores. All ranks "
        "own the same number of columns, so the slowest rank sets the speed of the whole pipeline. " if fast < phys else "")
    V["BBs"] = values(st, "Bh")[0]
    V["ramp"] = f"{100*(ps[-1]-1)/(NS/V['BBs']+ps[-1]-1):.1f}%"; V["pmax"] = ps[-1]

    # extension, CPU half
    sk = log("skew_cpu"); t0 = med(sk, prog="seq_skew")
    Tsk = [x for x in values(sk, "T") if x > 1][0]
    t1, t2 = med(sk, prog="omp_skew", T=1), med(sk, prog="omp_skew", T=Tsk)
    rows = [["Sequential", f(t0), f(gcups(NL, NL, t0)), "1"],
            [f"OpenMP, wavefront 2i + j, {cores} threads", f(t1), f(gcups(NL, NL, t1)), f(t0 / t1)],
            [f"OpenMP, skewed tiles T = {Tsk}, {cores} threads", f(t2), f(gcups(NL, NL, t2)), f(t0 / t2)]]
    r = [x for x in sk if x.get("prog") == "seq_skew"][0]
    V["skew_line"] = f"best={r['best']} i={r['i']} j={r['j']} checksum={r['checksum']}"
    V["skew_cost"] = f(t0 / tl)

    ol, ml = log("omp_large"), log("mpi_large")
    summary = [["Sequential", "1 core", tl], ["OpenMP anti-diagonal", f"{cores} threads", med(ol, prog="omp_diag")],
               ["OpenMP tiled", f"{cores} threads, T = {BT}", med(ol, prog="omp_tiled")],
               ["MPI pipeline", f"{ml[0]['P']} ranks, Bₕ = {ml[0]['Bh']}", med(ml)]]
    mem = [x for x in log("memory") if "peak_kb" in x]; names = {"seq": "Sequential", "omp_diag": "OpenMP anti-diagonal", "omp_tiled": "OpenMP tiled",
                                  "omp_skew": "OpenMP D3", "mpi_rank": "MPI, largest rank"}
    memrows = [[names[p], f"{max(int(x['peak_kb']) for x in mem if x['prog'] == p)/1024:.1f} MB"]
               for p in names if any(x["prog"] == p for x in mem)]
    return NL, tl, t0, summary, rows, memrows

# ---------- Part C ----------
def gpu(NL, tl, t0, summary, skrows, memrows):
    c, la = log("cuda"), log("cuda_launch"); hw = hardware("hardware_gpu")
    same = hw["host"] in V["hw_cpu"]
    gpu_name, gpu_mem, gpu_drv = hw["gpu"].split(", ")
    V["hw_gpu"] = (f"GPU: {gpu_name}, {gpu_mem}, driver {gpu_drv}; compiler: {hw['nvcc']}; flags `{hw['flags']}`; host CPU: {hw['host']}." + ("" if same else
        " The CUDA programs ran on Google Colab, because the machine in the table has no NVIDIA GPU. The speedups of the CUDA versions "
        "therefore compare two machines."))
    NL = values(c, "N")[-1]; cost = med(la, "seconds_per_launch")
    nt = med(c, prog="naive", N=NL); n_launch = 2 * NL - 1
    tT, oT = values(c, "T", prog="tiled"), values(c, "T", prog="opt")
    tt, ot = [med(c, prog="tiled", T=T) for T in tT], [med(c, prog="opt", T=T) for T in oT]
    bt, bo = tT[int(np.argmin(tt))], oT[int(np.argmin(ot))]
    lt, lo = 2 * -(-NL // bt) - 1, 2 * -(-NL // bo) - 1
    V.update(launch_us=f"{cost*1e6:.2f}", naive_launches=f"{n_launch:,}", naive_time=f(nt), naive_gcups=f(gcups(NL, NL, nt)),
             naive_launch_time=f(n_launch * cost), naive_share=f"{100*min(1, n_launch*cost/nt):.0f}%", GN=f"{NL:,}",
             bt=bt, bo=bo, tiled_gcups=f(gcups(NL, NL, min(tt))), opt_gcups=f(gcups(NL, NL, min(ot))),
             tiled_x=f(nt / min(tt)), opt_x=f(min(tt) / min(ot)), opt_launches=lo, tiled_launches=f"{lt:,}",
             opt_share=f"{100*lo*cost/min(ot):.1f}%", tiled_share=f"{100*lt*cost/min(tt):.1f}%",
             opt_R=bo // 64, sync_tiled=f"{2*bt-1}", sync_opt=f"{bo+63}", opt_blocks=-(-NL // bo),
             launch_word="not the limit" if lo * cost / min(ot) < 0.1 else "still a visible part of the time",
             tiled_cps=f"{bt*bt/(2*bt-1):.0f}", opt_cps=f"{bo*bo/(bo+63):.0f}")
    V["naive_table"] = table(["N = M", "Launches", "Time (s)", "GCUPS"],
        [[f"{n:,}", f"{2*n-1:,}", f(med(c, prog="naive", N=n)), f(gcups(n, n, med(c, prog="naive", N=n)))] for n in values(c, "N", prog="naive")])
    V["cuda_table"] = table(["Kernel", "T", "Launches", "Time (s)", "GCUPS"],
        [["tiled", T, 2 * -(-NL // T) - 1, f(t), f(gcups(NL, NL, t))] for T, t in zip(tT, tt)] +
        [["optimized", T, 2 * -(-NL // T) - 1, f(t), f(gcups(NL, NL, t))] for T, t in zip(oT, ot)])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.9))
    vals = [gcups(NL, NL, x) for x in (nt, min(tt), min(ot))]
    bars = a1.bar(["naive", f"tiled\nT = {bt}", f"optimized\nT = {bo}"], vals, width=0.55, color=[AQUA, ORANGE, BLUE])
    for b, v in zip(bars, vals): a1.text(b.get_x() + b.get_width() / 2, v, f(v), ha="center", va="bottom", color=INK)
    a1.grid(axis="x", visible=False); a1.set_ylabel("GCUPS"); a1.set_title("Best run of each kernel", loc="left", fontsize=9)
    a2.plot(oT, [gcups(NL, NL, t) for t in ot], "-o", color=BLUE, label="optimized")
    a2.plot(tT, [gcups(NL, NL, t) for t in tt], "-s", color=ORANGE, label="tiled")
    int_axis(a2, sorted(set(tT + oT))); a2.set_ylim(0); a2.set_xlabel("tile size T"); a2.legend(loc="lower center")
    a2.set_title("Effect of the tile size", loc="left", fontsize=9); save(fig, "fig_cuda")
    summary += [["CUDA naive", "", nt], ["CUDA tiled", f"T = {bt}", min(tt)], ["CUDA optimized", f"T = {bo}", min(ot)]]
    sg = log("skew_gpu")
    if sg:
        g1 = med(sg, T=1); Tg = [T for T in values(sg, "T") if T > 1]; tg = [med(sg, T=T) for T in Tg]
        skrows += [["CUDA, one launch per wavefront", f(g1), f(gcups(NL, NL, g1)), f(t0 / g1)],
                   [f"CUDA, skewed tiles T = {Tg[int(np.argmin(tg))]}", f(min(tg)), f(gcups(NL, NL, min(tg))), f(t0 / min(tg))]]
        V["skew_gpu_note"] = (f"The simple GPU version needs {3*NL-2:,} launches. The tiled one takes {f(min(tg) / min(ot))} times as "
                              "long as the optimized kernel without the extra dependency: it has one more comparison per cell, more tile-diagonals and partly empty tiles at the slanted edges.")
    for r in log("memory_gpu"):
        memrows.append([r["prog"].replace("_", " ").replace("cuda", "CUDA") + " (device)", f"{int(r['gpu_memory_bytes'])/2**20:.1f} MB"])
    # Nsight Systems: GPU time of the diagonal kernel at the sweep size
    V["nsys_naive"] = ""
    path = os.path.join(LOGS, "nsight_systems.log")
    if os.path.exists(path):
        m = re.search(r"^\s*[\d.]+\s+([\d,]+)\s+([\d,]+)\s+[\d.,]+\s+([\d.,]+)\s.*diag_kernel", open(path, errors="replace").read(), re.M)
        if m:
            V["nsys_naive"] = (f"Nsight Systems (`logs/nsight_systems.log`, N = M = {values(c, 'N', prog='naive')[1]:,}) shows the same: the {m[2]} "
                f"kernels run for a median of only {float(m[3].replace(',', '')) / 1000:.2f} µs each, about as long as an empty launch.")
    # profiler: copy the metrics that exist in the Nsight Compute text output
    path = os.path.join(LOGS, "nsight_compute.log"); found = []
    if os.path.exists(path):
        text = open(path, errors="replace").read()
        for name in ["Compute (SM) Throughput", "Memory Throughput", "DRAM Throughput", "Waves Per SM",
                     "Achieved Occupancy", "Avg. Active Threads Per Warp", "Warp Cycles Per Issued Instruction",
                     "L1/TEX Hit Rate"]:
            m = re.findall(r"^\s*" + re.escape(name) + r"(?:\s+([%A-Za-z/]+))?\s+([\d.,]+)\s*$", text, re.M)
            m = [x for x in m if x[0] == m[0][0]]      # the same name can appear with another unit
            if m: found.append([name, float(np.median([float(v.replace(",", "")) for _, v in m])), m[0][0]])
    get = lambda name: next((v for n, v, _ in found if n == name), None)
    if found:
        V["profile"] = ("Nsight Compute, median of three launches from the middle of the run (`logs/nsight_compute.log`):\n\n"
                        + table(["Metric", "Value", "Unit"], [[n, f(v), u] for n, v, u in found]))
        sm, mm, dr = get("Compute (SM) Throughput"), get("Memory Throughput"), get("DRAM Throughput")
        t = ""
        if sm is not None and mm is not None:
            t = (f"The SMs run at {f(sm)}% of their peak issue rate and the memory system at {f(mm)}%"
                 + (f" (DRAM alone: {f(dr)}%)" if dr is not None else "") + ". ")
            t += ("Memory bandwidth is therefore not the limit. " if sm > mm else
                  "The memory system is the busier side, so passing values between threads and reading the borders limits this kernel. ")
        wv, wc = get("Waves Per SM"), get("Warp Cycles Per Issued Instruction")
        if wv is not None and wv < 1:
            t += (f"The limit is parallelism: even the longest tile-diagonal fills only {f(wv)} of the block slots of the GPU "
                  "(waves per SM), so the SMs have fewer warps to switch between than they could hold. ")
        if wc is not None:
            t += (f"Each warp issues one instruction every {f(wc)} cycles, because every cell depends on the one computed "
                  "just before it and has to wait for its latency. ")
        if wv is not None and wv < 1:
            t += ("This also explains the tile size: doubling T halves the number of tiles per diagonal and so the number of busy "
                  "slots, while a smaller T needs more launches and more border accesses per cell. ")
        V["limit"] = t
    else:
        V["profile"] = ("Nsight Compute metrics are not available from this machine, so the evidence used here is the "
                        "measured launch cost (`logs/cuda_launch.log`) and the change of GCUPS with the tile size.")
        V["limit"] = ""

if os.path.exists(os.path.join(LOGS, "hardware_cpu.log")):
    NL, tl, t0, summary, skrows, memrows = cpu()
else:
    sys.exit("logs/hardware_cpu.log is missing: run ./run_all.sh cpu first")
have_gpu = os.path.exists(os.path.join(LOGS, "hardware_gpu.log")) and log("cuda")
if have_gpu: gpu(NL, tl, t0, summary, skrows, memrows)
V["summary"] = table(["Version", "Setting", "Time (s)", "GCUPS", "Speedup"],
                     [[a, b, f(t), f(gcups(NL, NL, t)), f(tl / t)] for a, b, t in summary if t])
V["skew_table"] = table(["Version", "Time (s)", "GCUPS", "Speedup"], skrows)
V["memory"] = table(["Program", "Peak memory"], memrows)

# every program must report the same best, i, j and checksum for the same N x M
seen = {}
for name in sorted(os.listdir(LOGS)):
    for r in read(os.path.join(LOGS, name)):
        if "checksum" in r and "N" in r:
            key = (r["N"], r["M"], "skew" in r["prog"])
            res = (r["best"], r["i"], r["j"], r["checksum"])
            if seen.setdefault(key, res) != res:
                sys.exit(f"DIFFERENT RESULTS in {name} for N x M = {key[0]} x {key[1]}: {res} and {seen[key]}")

text = open(os.path.join(REP, "template.md"), encoding="utf-8").read()
if not have_gpu:           # blocks between {{#gpu}} and {{/gpu}} need the CUDA logs
    text = re.sub(r"\{\{#gpu\}\}.*?\{\{/gpu\}\}", "**NOT MEASURED YET: run `./run_all.sh gpu` and build the report again.**", text, flags=re.S)
text = re.sub(r"\{\{[#/]gpu\}\}\n?", "", text)
text = re.sub(r"\{\{(\w+)\}\}", lambda m: str(V[m[1]]) if m[1] in V else missing.append(m[1]) or f"[MISSING {m[1]}]", text)
open(os.path.join(REP, "report.md"), "w", encoding="utf-8").write(text)

os.chdir(REP)
subprocess.run(["pandoc", "--columns=1", "report.md", "-o", "report.docx"]
               + (["--reference-doc=reference.docx"] if os.path.exists("reference.docx") else []), check=True)
try:
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "report.docx"], check=True, stdout=subprocess.DEVNULL)
    print("report/report.pdf written")
except (OSError, subprocess.CalledProcessError):
    print("LibreOffice not found: open report/report.docx in Word and save it as PDF")
if not have_gpu: print("WARNING: no CUDA logs yet, Part C is marked NOT MEASURED YET")
if missing: print("WARNING: missing values:", missing)
if not V["student"]: print("WARNING: fill in report/student.log (name, student id)")
if "[STUDENT" in text: print("REMINDER: complete the [STUDENT ...] line in Appendix B of report/template.md")
