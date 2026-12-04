"""Fig 3: Forward error """

import sys, os, math, json
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.ticker import MaxNLocator
import seaborn as sns
from collections import defaultdict
from typing import Optional, List, Dict, Tuple

# ── Paths ──
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append("/gemini/code/")
sys.path.append("/gemini/code/AAAI27/")
sys.path.append("/gemini/code/AAAI27/FidLIFEXP/analysis")
sys.path.append("/gemini/code/AAAI27/FidLIFEXP/analysis/FidLIF")
sys.path.append("/gemini/code/AAAI27/FidLIFEXP/analysis")
sys.path.append("/gemini/code/AAAI27/FidLIFEXP/analysis/FPT")
sys.path.append("/gemini/code/AAAI27/FidLIFEXP/analysis/FidLIF")

from spikingjelly.activation_based.neuron import ParametricLIFNode

from FidLIF.dynamics.NeuronAdapter import InpdepFastLIFAdapter
from FidLIFEXP.analysis.para_forward import (
    InpdepFastLIFAdapter_Record,
    FPT_iter,
    make_inpdep_models,
    make_fpt_model,
    generate_inputs,
    compute_abs_error,
    inpdep_serial_baseline,
    fpt_serial_baseline,
    sweep as forward_sweep,
)
from FidLIF.fast_solver_timer import FastLIFTimerSolver
from FidLIF.dynamics.FastLIF import FastLIFDynamics

# Colours (unified)
COLOR_OURS = '#0072B2'   # blue — ScanLIF (our method)
COLOR_FPT  = '#D55E00'   # vermillion — FPT
COLOR_PLIF = '#009E73'   # green — PLIF

T_COLORS = {
    32:  '#0072B2',   # blue
    64:  '#E69F00',   # orange
    128: '#009E73',   # green
    256: '#CC79A7',   # purple
}
T_MARKERS = {32: 'o', 64: 's', 128: 'D', 256: '^'}

DEFAULT_SAVE_DIR = "/gemini/code/AAAI27/FidLIFEXP/analysis_output"


# ── Global bold / font-size constants (match fig2_Modified) ──
USE_BOLD  = True   # 改为 False 取消粗体
FONT_LABEL  = 22   # axis labels
FONT_TICK   = 22   # tick labels
FONT_LEGEND = 22   # legend text
FONT_PANEL  = 22   # panel letter
LINE_WIDTH  = 2.8  # line width
MARKER_SIZE = 6.5  # marker size
SPINE_COLOR = '#cccccc'
ALPHA_BAND  = 0.16

if USE_BOLD:
    sns.set_theme(style="ticks", context="paper")
    matplotlib.rcParams.update({
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
    })
else:
    sns.set_theme(style="ticks", context="paper")

# Keep text editable in vector exports
matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Nimbus Sans"],
    # "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
})


def _style_ax(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(SPINE_COLOR)
    ax.spines['bottom'].set_color(SPINE_COLOR)
    ax.spines['left'].set_linewidth(0.5)
    ax.spines['bottom'].set_linewidth(0.5)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.tick_params(labelsize=FONT_TICK, colors='#555555')
    if USE_BOLD:
        plt.setp(ax.get_xticklabels() + ax.get_yticklabels(), fontweight="bold")


def _style_ax_log2(ax, T_vals):
    """Log₂ x-axis with clean power-of-2 ticks, no overlap."""
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(SPINE_COLOR)
    ax.spines['bottom'].set_color(SPINE_COLOR)
    ax.spines['left'].set_linewidth(0.5)
    ax.spines['bottom'].set_linewidth(0.5)
    ax.set_xscale('log', base=2)
    ax.set_xticks(T_vals)
    ax.set_xticklabels([str(t) for t in T_vals])
    ax.minorticks_off()
    ax.tick_params(labelsize=FONT_TICK, colors='#555555')
    if USE_BOLD:
        plt.setp(ax.get_xticklabels() + ax.get_yticklabels(), fontweight="bold")


# FIGURE 3 — forward error vs K

def _prepare_metric_by_T(results, metric, T_list, K_max, log_y=False):
    """Group per-seed metric arrays by T, truncate/pad to K_max.

    If log_y=True, values are log10-transformed BEFORE computing mean/std,
    so the returned means and stds are directly in log10 space.
    """
    by_T = defaultdict(list)
    for r in results:
        if r['T'] in T_list:
            by_T[r['T']].append(r[metric])
    out = {}
    for T in T_list:
        vals_list = by_T.get(T, [])
        if not vals_list:
            out[T] = None
            continue
        padded = np.full((len(vals_list), K_max), np.nan)
        for i, v in enumerate(vals_list):
            L = min(len(v), K_max)
            padded[i, :L] = v[:L]
        if log_y:
            floor = 1e-12
            padded = np.maximum(padded, floor)
            padded = np.log10(padded)
        out[T] = {
            'means': np.nanmean(padded, axis=0),
            'stds': np.nanstd(padded, axis=0),
            'n_valid': np.sum(~np.isnan(padded), axis=0),
        }
    return out


def make_figure3(
    inpdep_results: List[dict],
    fpt_results: List[dict],
    *,
    T_list=(32, 64, 128),
    K_max: int = 5,
    label_ours: str = 'Ours',
    label_fpt: str = 'FPT',
    save_path: Optional[str] = None,
    dpi: int = 150,
    figsize: Tuple[float, float] = (8, 5),
) -> plt.Figure:
    """
    Fig 3: mean abs error vs K (soft serial baseline), both models, T=32,64,128.
    """
    fig, ax = plt.subplots(figsize=figsize)

    line_styles = ['-', '--']
    models = [
        (inpdep_results, label_ours),
        (fpt_results,     label_fpt),
    ]

    for gi, (results, model_label) in enumerate(models):
        data_by_T = _prepare_metric_by_T(results, 'abs_mean', T_list, K_max, log_y=True)
        ls = line_styles[gi % len(line_styles)]

        for ti, T in enumerate(T_list):
            d = data_by_T.get(T)
            if d is None:
                continue
            t_color = T_COLORS.get(T, f'C{ti}')
            t_marker = T_MARKERS.get(T, 'o')
            ks = np.arange(1, K_max + 1)

            means = d['means'].copy()
            stds = d['stds'].copy()
            # log_y transformation already applied in _prepare_metric_by_T
            valid = d['n_valid'] > 0

            ax.plot(ks[valid], means[valid],
                    color=t_color, linestyle=ls,
                    marker=t_marker, markersize=MARKER_SIZE,
                    linewidth=LINE_WIDTH, label='_nolegend_')
            ax.fill_between(ks[valid],
                            means[valid] - stds[valid],
                            means[valid] + stds[valid],
                            color=t_color, alpha=ALPHA_BAND, linewidth=0)

    ax.set_xlim(0.5, K_max + 0.5)
    ax.set_xlabel('Iteration $K$', fontsize=FONT_LABEL, fontweight="bold" if USE_BOLD else "normal")
    ax.set_ylabel('log₁₀ Mean Abs. Error', fontsize=FONT_LABEL, fontweight="bold" if USE_BOLD else "normal")

    # ── Split legend: colours → T, linestyles → method ──
    from matplotlib.lines import Line2D

    legend_T = [
        Line2D([0], [0], color=T_COLORS[T], marker=T_MARKERS[T],
               markersize=MARKER_SIZE, linewidth=LINE_WIDTH, label=f'T={T}')
        for T in T_list
    ]
    legend_method = [
        Line2D([0], [0], color='grey', linestyle=ls,
               linewidth=LINE_WIDTH, label=label)
        for ls, label in zip(line_styles, [label_ours, label_fpt])
    ]

    leg1 = ax.legend(handles=legend_T,
                     loc='lower left', frameon=True, fancybox=True,
                     prop={"weight": "bold", "size": FONT_LEGEND - 2} if USE_BOLD else {"size": FONT_LEGEND - 2})
    ax.add_artist(leg1)
    ax.legend(handles=legend_method,
              loc='lower left', bbox_to_anchor=(0.28, 0.0),
              frameon=True, fancybox=True,
              prop={"weight": "bold", "size": FONT_LEGEND - 2} if USE_BOLD else {"size": FONT_LEGEND - 2})

    _style_ax(ax)
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight', pad_inches=0.05)
        print(f'Fig 3 saved → {save_path}')
    return fig


class _FPTTimeWrapper(nn.Module):
    """FPT with configurable iterations (uses FPT_iter)."""
    def __init__(self, T: int, device, dtype=torch.float32, n_iters=3):
        super().__init__()
        self.fpt = FPT_iter(T=T, device=device, dtype=dtype,
                            max_iter=n_iters, tol=1e-5, decay=0.5, temperature=3.0)
        self.fpt.to(device=device, dtype=dtype)

    def forward(self, x):
        spike, _, _ = self.fpt(x)
        return spike


class _FastLIFTimeWrapper(nn.Module):
    def __init__(self, dim, dt_init=1.0, tau=1.444, temperature=3.0,
                 n_iters=3, device=None, dtype=torch.float32):
        super().__init__()
        self.core = FastLIFDynamics(
            dim=dim, dt_init=dt_init, tau=tau,
            solver_config={"max_iter": n_iters, "tol": 1e-3,
                           "method": "picard", "beta": 1.0},
        )
        self.core.temperature = temperature
        self.core.to(device=device, dtype=dtype)
        self.use_surrogate = True

    def forward(self, x):
        params = tuple(self.core.parameters())
        return FastLIFTimerSolver.apply(x, self.core, self.use_surrogate,
                                        None, None, *params)


class _PLIFTimeWrapper(nn.Module):
    def __init__(self, dim, init_tau=2.0, v_th=1.0, device=None, dtype=torch.float32):
        super().__init__()
        # Try CuPy backend first for speed; fall back to torch
        try:
            backend = 'cupy'
            self.lif = ParametricLIFNode(init_tau=init_tau, v_threshold=v_th,
                                         step_mode='m', backend=backend)
        except Exception:
            backend = 'torch'
            self.lif = ParametricLIFNode(init_tau=init_tau, v_threshold=v_th,
                                         step_mode='m', backend=backend)
        self.lif.to(device=device, dtype=dtype)

    def forward(self, x):
        x_t = x.transpose(0, 1).contiguous()
        spike = self.lif(x_t)
        return spike.transpose(0, 1).contiguous()

    def reset(self):
        self.lif.reset()


# ── Timing helpers ──

def _cuda_event_time(fn, *args, **kwargs):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    result = fn(*args, **kwargs)
    end.record()
    torch.cuda.synchronize()
    return result, start.elapsed_time(end)


def _measure_one(model, x, n_warmup=5, n_measure=30, n_mem=3):
    """Measure fw/bw time + peak memory for a model."""
    def _reset(m):
        if hasattr(m, 'reset'):
            m.reset()

    for _ in range(n_warmup):
        _reset(model)
        out = model(x)
        loss = out.sum()
        loss.backward()
        model.zero_grad(set_to_none=True)

    fw_times, bw_times = [], []
    x = x.contiguous()
    for _ in range(n_measure):
        _reset(model)
        _, fw_ms = _cuda_event_time(model, x)
        _reset(model)
        out = model(x)
        loss = out.sum()
        _, bw_ms = _cuda_event_time(loss.backward)
        model.zero_grad(set_to_none=True)
        fw_times.append(fw_ms)
        bw_times.append(bw_ms)

    fw = np.array(fw_times); bw = np.array(bw_times)
    mem_vals = []
    for _ in range(n_mem):
        _reset(model)
        torch.cuda.reset_peak_memory_stats()
        out = model(x)
        loss = out.sum()
        loss.backward()
        model.zero_grad(set_to_none=True)
        mem_vals.append(torch.cuda.max_memory_allocated() / 1024**2)

    return {
        'fw_mean': float(fw.mean()), 'fw_std': float(fw.std()),
        'bw_mean': float(bw.mean()), 'bw_std': float(bw.std()),
        'total_mean': float((fw + bw).mean()), 'total_std': float((fw + bw).std()),
        'mem_mb': float(np.mean(mem_vals)),
    }


def _run_timing_vs_T(T_list, B, D, n_iters, device, dtype, decay,
                     n_warmup, n_measure, n_mem, seed):
    """Run timing for all 3 models across T at fixed K=n_iters."""
    tau_aligned = -1.0 / math.log(decay)
    results = []
    for T in T_list:
        fpt = _FPTTimeWrapper(T=T, device=device, dtype=dtype, n_iters=n_iters).eval()
        fl  = _FastLIFTimeWrapper(dim=D, dt_init=1.0, tau=tau_aligned,
                                  temperature=3.0, n_iters=n_iters,
                                  device=device, dtype=dtype).eval()
        pl  = _PLIFTimeWrapper(dim=D, init_tau=tau_aligned, v_th=1.0,
                               device=device, dtype=dtype).eval()

        g = torch.Generator(device='cpu'); g.manual_seed(seed)
        x_cpu = torch.randn(B, T, D, generator=g, dtype=dtype)
        x_3d = x_cpu.to(device=device).requires_grad_(True)
        x_4d = x_3d.unsqueeze(-1).requires_grad_(True)

        r_fpt = _measure_one(fpt, x_3d, n_warmup, n_measure, n_mem)
        r_fl  = _measure_one(fl,  x_4d, n_warmup, n_measure, n_mem)
        r_pl  = _measure_one(pl,  x_3d, n_warmup, n_measure, n_mem)
        results.append({
            'T': T,
            'fpt_fw': r_fpt['fw_mean'], 'fpt_fw_std': r_fpt['fw_std'],
            'fpt_bw': r_fpt['bw_mean'], 'fpt_bw_std': r_fpt['bw_std'],
            'fpt_total': r_fpt['total_mean'], 'fpt_total_std': r_fpt['total_std'],
            'fpt_mem': r_fpt['mem_mb'],
            'fl_fw': r_fl['fw_mean'], 'fl_fw_std': r_fl['fw_std'],
            'fl_bw': r_fl['bw_mean'], 'fl_bw_std': r_fl['bw_std'],
            'fl_total': r_fl['total_mean'], 'fl_total_std': r_fl['total_std'],
            'fl_mem': r_fl['mem_mb'],
            'pl_fw': r_pl['fw_mean'], 'pl_fw_std': r_pl['fw_std'],
            'pl_bw': r_pl['bw_mean'], 'pl_bw_std': r_pl['bw_std'],
            'pl_total': r_pl['total_mean'], 'pl_total_std': r_pl['total_std'],
            'pl_mem': r_pl['mem_mb'],
        })
        print(f"  T={T:4d}  F fw={r_fpt['fw_mean']:.1f} bw={r_fpt['bw_mean']:.1f}  "
              f"L fw={r_fl['fw_mean']:.1f} bw={r_fl['bw_mean']:.1f}  "
              f"P fw={r_pl['fw_mean']:.1f} bw={r_pl['bw_mean']:.1f} ms")
    return results


def _run_mem_vs_K(K_list, T, B, D, device, dtype, decay,
                  n_warmup, n_measure, n_mem, seed):
    """Measure FPT + FastLIF memory at various K, T fixed. PLIF once."""
    tau_aligned = -1.0 / math.log(decay)
    results = []
    g = torch.Generator(device='cpu'); g.manual_seed(seed)
    x_cpu = torch.randn(B, T, D, generator=g, dtype=dtype)
    x_3d = x_cpu.to(device=device).requires_grad_(True)
    x_4d = x_3d.unsqueeze(-1).requires_grad_(True)

    for K in K_list:
        fpt = _FPTTimeWrapper(T=T, device=device, dtype=dtype, n_iters=K).eval()
        fl  = _FastLIFTimeWrapper(dim=D, dt_init=1.0, tau=tau_aligned,
                                  temperature=3.0, n_iters=K,
                                  device=device, dtype=dtype).eval()
        r_fpt = _measure_one(fpt, x_3d, n_warmup, n_measure, n_mem)
        r_fl  = _measure_one(fl,  x_4d, n_warmup, n_measure, n_mem)
        results.append({
            'K': K,
            'fpt_mem': r_fpt['mem_mb'], 'fl_mem': r_fl['mem_mb'],
        })
        print(f"  K={K}  F mem={r_fpt['mem_mb']:.1f} MiB  L mem={r_fl['mem_mb']:.1f} MiB")

    # PLIF once
    pl = _PLIFTimeWrapper(dim=D, init_tau=tau_aligned, v_th=1.0,
                          device=device, dtype=dtype).eval()
    r_pl = _measure_one(pl, x_3d, n_warmup, n_measure, n_mem)
    pl_mem = r_pl['mem_mb']
    print(f"  PLIF mem={pl_mem:.1f} MiB")
    return results, pl_mem


def make_figure4(
    *,
    # ── timing vs T ──
    T_list=(32, 64, 128, 256, 512, 1024),
    B_time=128, D_time=1024,
    n_iters_time=3,
    # ── memory vs K ──
    T_mem=256,
    K_mem_list=(1, 2, 3, 4, 5),
    B_mem=128, D_mem=1024,
    # ── measurement ──
    n_warmup=5, n_measure=30, n_mem=3,
    decay=0.5, seed=42,
    device='cuda', dtype=torch.float32,
    # ── labels ──
    label_ours='Ours', label_fpt='FPT', label_plif='PLIF',
    # ── output ──
    save_path=None, dpi=150,
    figsize=(18, 5.5),
) -> plt.Figure:
    """
    Fig 4: 3-panel timing + memory.

    Left  — total time vs T        (log₂ x-axis)
    Middle — backward time vs T
    Right — peak memory vs K at T=256
    """
    # ── 1) Run timing benchmarks ──
    print("Fig 4: timing vs T (K=3) …")
    results_T = _run_timing_vs_T(
        list(T_list), B_time, D_time, n_iters_time,
        device, dtype, decay, n_warmup, n_measure, n_mem, seed,
    )

    print("Fig 4: memory vs K (T=256) …")
    results_K, plif_mem = _run_mem_vs_K(
        list(K_mem_list), T_mem, B_mem, D_mem,
        device, dtype, decay, n_warmup, n_measure, n_mem, seed + 1,
    )

    # ── 2) Build 3-panel figure ──
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(1, 3, wspace=0.35,
                          left=0.06, right=0.98, top=0.93, bottom=0.14)

    Ts_arr = np.array([r['T'] for r in results_T])
    Ks_arr = np.array([r['K'] for r in results_K])

    # ── (a) Total time vs T (log₂ x, log y) ──
    ax_a = fig.add_subplot(gs[0])
    for prefix, color, lbl in [
        ('fpt', COLOR_FPT, label_fpt),
        ('fl',  COLOR_OURS, label_ours),
        ('pl',  COLOR_PLIF, label_plif),
    ]:
        m = np.array([r[f'{prefix}_total'] for r in results_T])
        s = np.array([r[f'{prefix}_total_std'] for r in results_T])
        ax_a.plot(Ts_arr, m, 'o-', color=color, label=lbl, linewidth=LINE_WIDTH, markersize=MARKER_SIZE)
        ax_a.fill_between(Ts_arr, m - s, m + s, color=color, alpha=ALPHA_BAND, linewidth=0)
    ax_a.set_yscale('log')
    ax_a.set_xlabel('Time Steps $T$', fontsize=FONT_LABEL, fontweight="bold" if USE_BOLD else "normal")
    ax_a.set_ylabel('Total Time (ms)', fontsize=FONT_LABEL, fontweight="bold" if USE_BOLD else "normal")
    ax_a.legend(frameon=True, fancybox=True, fontsize=FONT_LEGEND - 2,
                prop={"weight": "bold"} if USE_BOLD else {})
    ax_a.text(-0.10, 1.02, '(a)', transform=ax_a.transAxes,
              fontsize=12, fontweight='bold', va='bottom', ha='left')
    _style_ax_log2(ax_a, Ts_arr)

    # ── (b) Backward time vs T (log₂ x, log y) ──
    ax_b = fig.add_subplot(gs[1])
    for prefix, color, lbl in [
        ('fpt', COLOR_FPT, label_fpt),
        ('fl',  COLOR_OURS, label_ours),
        ('pl',  COLOR_PLIF, label_plif),
    ]:
        m = np.array([r[f'{prefix}_bw'] for r in results_T])
        s = np.array([r[f'{prefix}_bw_std'] for r in results_T])
        ax_b.plot(Ts_arr, m, 'o-', color=color, label=lbl, linewidth=LINE_WIDTH, markersize=MARKER_SIZE)
        ax_b.fill_between(Ts_arr, m - s, m + s, color=color, alpha=ALPHA_BAND, linewidth=0)
    ax_b.set_yscale('log')
    ax_b.set_xlabel('Time Steps $T$', fontsize=FONT_LABEL, fontweight="bold" if USE_BOLD else "normal")
    ax_b.set_ylabel('Backward Time (ms)', fontsize=FONT_LABEL, fontweight="bold" if USE_BOLD else "normal")
    ax_b.legend(frameon=True, fancybox=True, fontsize=FONT_LEGEND - 2,
                prop={"weight": "bold"} if USE_BOLD else {})
    ax_b.text(-0.10, 1.02, '(b)', transform=ax_b.transAxes,
              fontsize=12, fontweight='bold', va='bottom', ha='left')
    _style_ax_log2(ax_b, Ts_arr)

    # ── (c) Memory vs K (T=256) ──
    ax_c = fig.add_subplot(gs[2])
    for prefix, color, lbl in [
        ('fpt', COLOR_FPT, label_fpt),
        ('fl',  COLOR_OURS, label_ours),
    ]:
        m = np.array([r[f'{prefix}_mem'] for r in results_K])
        ax_c.plot(Ks_arr, m, 's-', color=color, label=lbl, linewidth=LINE_WIDTH, markersize=MARKER_SIZE)
    ax_c.axhline(y=plif_mem, color=COLOR_PLIF, linestyle='--',
                 linewidth=LINE_WIDTH, label=f'{label_plif} ({plif_mem:.0f} MiB)')
    ax_c.set_xlabel('Iterations $K$', fontsize=FONT_LABEL, fontweight="bold" if USE_BOLD else "normal")
    ax_c.set_ylabel('Peak GPU Memory (MiB)', fontsize=FONT_LABEL, fontweight="bold" if USE_BOLD else "normal")
    ax_c.legend(frameon=True, fancybox=True, fontsize=FONT_LEGEND - 2,
                loc='upper left', prop={"weight": "bold"} if USE_BOLD else {})
    ax_c.text(-0.10, 1.02, '(c)', transform=ax_c.transAxes,
              fontsize=12, fontweight='bold', va='bottom', ha='left')
    _style_ax(ax_c)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight', pad_inches=0.05)
        print(f'Fig 4 saved → {save_path}')
    return fig


if __name__ == "__main__":
    import argparse
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str,
                        default="/gemini/code/AAAI27/FidLIFEXP/analysis_output/para_forward/test")
    parser.add_argument("--save_dir", type=str, default=DEFAULT_SAVE_DIR)
    parser.add_argument("--tag", type=str, default="fig3")
    parser.add_argument("--fmt", type=str, default="pdf")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--B_time", type=int, default=128)
    parser.add_argument("--D_time", type=int, default=1024)
    parser.add_argument("--B_mem", type=int, default=128)
    parser.add_argument("--D_mem", type=int, default=1024)
    parser.add_argument("--T_mem", type=int, default=256,
                        help="T for memory-vs-K panel (right)")
    parser.add_argument("--K_mem_list", type=int, nargs='+', default=[1, 2, 3, 4, 5],
                        help="K values for memory-vs-K panel")
    parser.add_argument("--T_list", type=int, nargs='+',
                        default=[32, 64, 128, 256, 512],
                        help="T values for time-vs-T panels")
    parser.add_argument("--n_warmup", type=int, default=5)
    parser.add_argument("--n_measure", type=int, default=30)
    parser.add_argument("--skip_timing", action="store_true",
                        help="Skip Fig 4 (timing benchmarks are slow)")
    args = parser.parse_args()

    dtype = torch.float32

    # ── Fig 3: forward error vs K ──
    raw_dir = os.path.join(args.results_dir, "raw")

    def _load(name):
        p = os.path.join(raw_dir, f"{name}_results.json")
        return json.load(open(p)) if os.path.exists(p) else []

    inpdep_results = _load("inpdep")
    fpt_results = _load("fpt")

    if not inpdep_results or not fpt_results:
        print("No saved results. Running forward sweep …")
        T_list = [32, 64, 128]
        inpdep_results, fpt_results = forward_sweep(
            T_list=T_list, D=32, B=8, seeds=list(range(5)),
            max_iter=50, tol=1e-3, decay=0.5,
            inpdep_temperature=5.0, fpt_temperature=5.0,
            amp=1.0, device="cuda", dtype=dtype,
            run_inpdep_flag=True, run_fpt_flag=True,
        )
        from para_forward import save_results as _save_fwd
        _save_fwd(inpdep_results, fpt_results, save_dir=args.results_dir, tag="")

    fig3_path = os.path.join(args.save_dir, args.tag, f"fig3.{args.fmt}")
    make_figure3(inpdep_results, fpt_results,
                 save_path=fig3_path, dpi=args.dpi)

    # ── Fig 4: timing + memory ──
    if not args.skip_timing:
        fig4_path = os.path.join(args.save_dir, args.tag, f"fig4.{args.fmt}")
        make_figure4(
            T_list=args.T_list,
            B_time=args.B_time, D_time=args.D_time,
            T_mem=args.T_mem,
            K_mem_list=args.K_mem_list,
            B_mem=args.B_mem, D_mem=args.D_mem,
            n_warmup=args.n_warmup, n_measure=args.n_measure,
            decay=0.5, device='cuda', dtype=dtype,
            save_path=fig4_path, dpi=args.dpi,
        )
    else:
        print("Skipped Fig 4 (--skip_timing)")

    print("\nDone.")
