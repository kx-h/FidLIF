"""Figure 2 — Combined 3-panel figure for paper."""

import sys, os, math
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.ticker import MaxNLocator, PercentFormatter
from collections import defaultdict
from typing import Optional, List, Dict, Tuple

# ── Seaborn for colour / style (fallback if not installed) ──
try:
    import seaborn as sns
    _HAS_SEABORN = True
except ImportError:
    _HAS_SEABORN = False

# ── Paths ──
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append("/gemini/code/")
sys.path.append("/gemini/code/AAAI27/")
sys.path.append("/gemini/code/AAAI27/FidLIFEXP/analysis/FidLIF")

from FidLIF.dynamics.NeuronAdapter import InpdepFastLIFAdapter
from FidLIFEXP.analysis.para_forward import (
    InpdepFastLIFAdapter_Record,
    FPT_iter,
    make_inpdep_models,
    make_fpt_model,
    generate_inputs,
    inpdep_hard_serial_baseline,
    fpt_hard_serial_baseline,
)
from inpdep_fast_implicit_iter import InpdepFastImplicitSolver_Record


# ═══════════════════════════════════════════════════════
# Global style setup  (修改 USE_BOLD 即可统一控制粗体)
# ═══════════════════════════════════════════════════════

USE_BOLD = True  # 改为 False 则取消所有粗体

if _HAS_SEABORN:
    sns.set_theme(style="ticks", context="paper")
    if USE_BOLD:
        matplotlib.rcParams.update({
            "font.weight": "bold",
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
        })

# Keep text editable in vector exports and use the same typography everywhere.
matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Nimbus Sans"],
    # "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
})

# ── Colour palette (colour-blind-safe Okabe--Ito) ──
# Warm → cool → neutral also makes the refinement K=1 → K=3 → LIF intuitive.
COLOR_K1   = "#D55E00"   # vermillion — coarse approximation
COLOR_K3   = "#0072B2"   # blue — refined approximation
COLOR_LIF  = "#202124"   # near-black — serial reference
COLOR_OURS = "#D55E00"
COLOR_FPT  = "#0072B2"
# Sequence lengths use one coherent, high-contrast palette.
T_COLORS = {
    32:  "#0072B2",   # blue
    64:  "#E69F00",   # orange
    128: "#009E73",   # bluish green
    256: "#CC79A7",   # reddish purple
}
T_MARKERS = {
    32:  "o",
    64:  "s",
    128: "D",
    256: "^",
}
ALPHA_BAND = 0.16

'''
# ── Paper-level font-size constants (larger, publication-ready) ──
FONT_LABEL    = 14   # axis labels
FONT_TICK     = 12   # tick labels
FONT_LEGEND   = 12   # legend text
FONT_PANEL    = 14   # panel letter e.g. (a)
FONT_TITLE    = 14   # subplot titles
LINE_WIDTH    = 2.3
MARKER_SIZE   = 6.5
'''
FONT_LABEL    = 18   # axis labels  → 印刷后 ~10pt
FONT_TICK     = 18   # tick labels  → 印刷后 ~9pt
FONT_LEGEND   = 18   # legend text  → 印刷后 ~9pt
FONT_PANEL    = 18   # panel letter → 印刷后 ~10pt
FONT_TITLE    = 18   # subplot titles
LINE_WIDTH    = 3.0  # 印刷后 ~2pt
MARKER_SIZE   = 10   # 印刷后 ~5pt

# ── Default panel labels (configurable) ──
DEFAULT_LABELS = {
    'a': '(a) Membrane Trajectory',
    'b': '(b) Membrane Abs. Error',
    'c': '(c) Spike Mismatch',
}


# ═══════════════════════════════════════════════════════
# Trajectory helpers
# ═══════════════════════════════════════════════════════

def _select_best_neuron(spk_hard, target_rate=0.15, rate_min=0.03, rate_max=0.50):
    """Select (b_idx, d_idx) closest to target_rate within [rate_min, rate_max]."""
    rates = spk_hard.float().mean(dim=1)  # [B, D]
    diff = (rates - target_rate).abs()
    mask = (rates > rate_min) & (rates < rate_max)
    if mask.any():
        diff[~mask] = float('inf')
    flat_idx = int(diff.argmin().item())
    B, D = rates.shape
    return flat_idx // D, flat_idx % D, float(rates[flat_idx // D, flat_idx % D])


def _get_trajectory_data(
    *, T=32, D=32, B=8, seed=0,
    decay=0.5, temperature=5.0, amp=1.0, tol=1e-3, max_iter=50,
    target_rate=0.15, max_tries=20,
    device='cuda', dtype=torch.float32,
    cache_dir: Optional[str] = None,
):
    """Search for a good neuron and return trajectory arrays.

    If cache_dir is provided and a cached .npz exists, load from cache
    (skipping re-computation) and log '本次为重新绘制'.
    Otherwise generate fresh data and save to cache_dir.
    """
    from FidLIFEXP.analysis.para_forward import inpdep_serial_baseline

    # ── Build cache path ──
    cache_file = None
    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = os.path.join(
            cache_dir,
            f"traj_T{T}_D{D}_B{B}_seed{seed}_decay{decay}_temp{temperature}_amp{amp}.npz",
        )
        if os.path.exists(cache_file):
            print(f'  [cache] Loading trajectory from {cache_file}')
            print(f'  >>> 本次为重新绘制 (re-plot from cached data)')
            loaded = np.load(cache_file, allow_pickle=True)
            return {
                'v_k1': loaded['v_k1'], 'v_k3': loaded['v_k3'],
                'v_lif': loaded['v_lif'],
                'spk_k1': loaded['spk_k1'], 'spk_k3': loaded['spk_k3'],
                'spk_lif': loaded['spk_lif'],
                'v_th': float(loaded['v_th']),
                'rate': float(loaded['rate']),
                'T_actual': int(loaded['T_actual']),
                'seed_used': int(loaded['seed_used']),
            }

    # ── Generate fresh data ──
    found = False
    seed_used = seed  # will be updated to the actual seed that succeeded
    for attempt in range(max_tries):
        s = seed + attempt
        adapter_rec, adapter_serial = make_inpdep_models(
            D=D, device=device, dtype=dtype,
            max_iter=max_iter, tol=tol, decay=decay,
            temperature=temperature, seed=s,
        )
        _, x_inp = generate_inputs(B, T, D, seed=s, amp=amp,
                                   device=device, dtype=dtype)
        _, spk_hard = inpdep_hard_serial_baseline(adapter_serial, x_inp)
        b_idx, d_idx, rate = _select_best_neuron(
            spk_hard, target_rate=target_rate)
        mask = (spk_hard.float().mean(dim=1) > 0.03) & (spk_hard.float().mean(dim=1) < 0.50)
        if mask.any():
            found = True
            seed_used = s
            print(f'  Trajectory neuron: seed={s}, b={b_idx}, d={d_idx}, rate={rate:.3f}')
            break
        else:
            print(f'  Trajectory search {attempt+1}: seed={s}, no neuron in [0.03, 0.50]')

    if not found:
        seed_used = seed + max_tries - 1
        b_idx, d_idx, rate = _select_best_neuron(
            spk_hard, target_rate=target_rate, rate_min=0.0, rate_max=1.0)
        print(f'  Trajectory fallback: seed={seed_used}, '
              f'b={b_idx}, d={d_idx}, rate={rate:.3f}')

    # ── Full recording ──
    with torch.no_grad():
        x4 = x_inp.unsqueeze(-1)
        v_hard, spk_hard = inpdep_hard_serial_baseline(adapter_serial, x_inp)
        _, v_history, K_actual = adapter_rec(x4)
        v_th = float(adapter_rec.core.v_th[d_idx])

        v_lif  = v_hard[b_idx, :, d_idx].cpu().numpy()
        v_k1   = v_history[0, b_idx, :, d_idx].cpu().numpy()
        k3_idx = min(2, K_actual - 1)
        v_k3   = v_history[k3_idx, b_idx, :, d_idx].cpu().numpy()

        spk_lif = spk_hard[b_idx, :, d_idx].cpu().numpy()
        spk_k1  = (v_history[0, b_idx, :, d_idx] >= v_th).float().cpu().numpy()
        spk_k3  = (v_history[k3_idx, b_idx, :, d_idx] >= v_th).float().cpu().numpy()

    # ── Save to cache ──
    result = {
        'v_k1': v_k1, 'v_k3': v_k3, 'v_lif': v_lif,
        'spk_k1': spk_k1, 'spk_k3': spk_k3, 'spk_lif': spk_lif,
        'v_th': v_th, 'rate': rate, 'T_actual': T,
        'seed_used': seed_used,
    }
    if cache_file is not None:
        np.savez(cache_file,
                 v_k1=v_k1, v_k3=v_k3, v_lif=v_lif,
                 spk_k1=spk_k1, spk_k3=spk_k3, spk_lif=spk_lif,
                 v_th=v_th, rate=rate, T_actual=T,
                 seed_used=seed_used)
        print(f'  [cache] Trajectory saved → {cache_file}')
    return result


# ═══════════════════════════════════════════════════════
# Metric helpers (adapted from para_forward.py)
# ═══════════════════════════════════════════════════════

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
    for T_val in T_list:
        vals_list = by_T.get(T_val, [])
        if not vals_list:
            out[T_val] = None
            continue
        padded = np.full((len(vals_list), K_max), np.nan)
        for i, v in enumerate(vals_list):
            L = min(len(v), K_max)
            padded[i, :L] = v[:L]
        if log_y:
            floor = 1e-12
            padded = np.maximum(padded, floor)
            padded = np.log10(padded)
        out[T_val] = {
            'means': np.nanmean(padded, axis=0),
            'stds': np.nanstd(padded, axis=0),
            'n_valid': np.sum(~np.isnan(padded), axis=0),
        }
    return out


# ═══════════════════════════════════════════════════════
# Panel plotting functions (axes-level)
# ═══════════════════════════════════════════════════════

def _style_ax(ax, grid=False, spine_color='#cccccc'):
    """Minimal paper style: faint left/bottom spines only, larger ticks."""
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(spine_color)
    ax.spines['bottom'].set_color(spine_color)
    ax.spines['left'].set_linewidth(0.5)
    ax.spines['bottom'].set_linewidth(0.5)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.tick_params(labelsize=FONT_TICK, colors='#555555')
    if USE_BOLD:
        plt.setp(ax.get_xticklabels() + ax.get_yticklabels(), fontweight="bold")
    if grid:
        ax.grid(True, alpha=0.25, color='#cccccc', linewidth=0.4)


def _plot_trajectory_panel(
    ax_mem,
    ax_rast,
    data,
    legend_ax=None,
    legend_ncol=3,
    legend_loc='upper center',
    legend_bbox=(0.5, 1.01),
    legend_frame=True,
    legend_compact=False,
    show_legend=True,
):
    """Draw membrane trajectories and three clearly separated spike strips.

    Raster is rendered as three horizontal strips,
    ordered K=1 (top) → K=3 (middle) → LIF (bottom) — progressive refinement.
    A wide layout can supply ``legend_ax`` for a vertical side legend; a narrow
    layout uses a compact horizontal legend inside the membrane panel.
    """
    v_k1, v_k3, v_lif = data['v_k1'], data['v_k3'], data['v_lif']
    spk_k1, spk_k3, spk_lif = data['spk_k1'], data['spk_k3'], data['spk_lif']
    v_th = data['v_th']
    T = data['T_actual']
    t = np.arange(T)

    # ── Tight y-limits ──
    v_all = np.concatenate([v_k1, v_k3, v_lif])
    v_pad = 0.12 * (v_all.max() - v_all.min()) + 0.02
    y_lo = v_all.min() - v_pad
    y_hi = v_all.max() + v_pad
    if v_th > y_hi - 0.02:
        y_hi = v_th + 0.05 * abs(v_th) + 0.03

    # ── Membrane ──
    ax_mem.plot(t, v_k1, color=COLOR_K1, linewidth=LINE_WIDTH * 0.85, linestyle='-',
                zorder=3, label='K=1')
    ax_mem.plot(t, v_k3, color=COLOR_K3, linewidth=LINE_WIDTH * 1.05, linestyle='-',
                zorder=4, label='K=3')
    ax_mem.plot(t, v_lif, color=COLOR_LIF, linewidth=LINE_WIDTH * 1.15, linestyle='--',
                zorder=5, label='LIF')

    ax_mem.axhline(y=v_th, color='#888888', linestyle=':', linewidth=1.0,
                   alpha=0.8, zorder=2)

    ax_mem.set_ylabel('Membrane\npotential', fontsize=FONT_LABEL, labelpad=4)
    ax_mem.set_ylim(y_lo, y_hi)
    _style_ax(ax_mem, grid=False)
    ax_mem.tick_params(axis='y', labelsize=FONT_TICK - 0.5)
    if USE_BOLD:
        plt.setp(ax_mem.get_yticklabels(), fontweight="bold")

    # ── Legend (membrane panel or external axis) ──
    if show_legend:
        handles, labels = ax_mem.get_legend_handles_labels()
        if legend_ax is not None:
            legend_ax.legend(handles, labels, frameon=True, fancybox=False,
                             loc='center left',
                             ncol=1,
                             borderaxespad=0.2, edgecolor='#cccccc',
                             borderpad=0.5, labelspacing=0.7,
                             handlelength=2.6,
                             prop={"weight": "bold", "size": FONT_LEGEND} if USE_BOLD else {"size": FONT_LEGEND})
            legend_ax.axis('off')
        else:
            legend_fontsize = FONT_LEGEND - 1 if legend_compact else FONT_LEGEND
            ax_mem.legend(handles, labels, frameon=legend_frame, fancybox=False,
                          loc=legend_loc,
                          bbox_to_anchor=legend_bbox,
                          ncol=legend_ncol, borderaxespad=0.2,
                          edgecolor='#cccccc',
                        borderpad=0.25 if legend_compact else 0.20,      # 原来 0.35
                        labelspacing=0.25 if legend_compact else 0.35,   # 原来 0.5
                        handletextpad=0.45 if legend_compact else 0.50,  # 原来 0.8
                        columnspacing=0.6 if legend_compact else 0.50,   # 原来 1.0
                        handlelength=1.55 if legend_compact else 1.50,   # 原来 2.2
                          framealpha=1.0,
                          prop={"weight": "bold", "size": legend_fontsize} if USE_BOLD else {"size": legend_fontsize})

    # ── Raster: full-height spike bars (K=1 → K=3 → LIF) ──
    raster_data = [
        (spk_k1, 'K=1', COLOR_K1),   # top    — worst approximation
        (spk_k3, 'K=3', COLOR_K3),   # middle — refined
        (spk_lif, 'LIF', COLOR_LIF), # bottom — ground truth
    ]
    strip_h = 0.72
    for row, (spikes, rlabel, rcolor) in enumerate(raster_data):
        y0 = 2.5 - row  # top=2.5, middle=1.5, bottom=0.5
        # A neutral row background separates the spike trains without adding
        # large blocks of competing colour.
        ax_rast.axhspan(y0 - strip_h / 2, y0 + strip_h / 2,
                        color='#F2F3F5', linewidth=0, zorder=0)
        ax_rast.text(-0.015, y0, rlabel, transform=ax_rast.get_yaxis_transform(),
                     ha='right', va='center', fontsize=FONT_TICK - 1,
                     color=rcolor, fontweight='bold')

        # Long rounded bars remain visible after the figure is reduced to
        # single-column paper size.  A small cap dot reinforces sparse spikes.
        spike_times = np.where(spikes > 0.5)[0]
        if spike_times.size:
            ax_rast.vlines(
                spike_times,
                y0 - strip_h * 0.38,
                y0 + strip_h * 0.38,
                colors=rcolor,
                linewidth=2.3,
                capstyle='round',
                zorder=2,
            )
            ax_rast.scatter(
                spike_times,
                np.full_like(spike_times, y0 + strip_h * 0.38, dtype=float),
                s=8,
                color=rcolor,
                edgecolors='none',
                zorder=3,
            )

    ax_rast.set_xlim(-0.5, T - 0.5)
    ax_rast.set_ylim(0.02, 2.98)
    ax_rast.set_xlabel('Time step', fontsize=FONT_LABEL)
    # Remove all spines and y-axis from raster
    for spine in ax_rast.spines.values():
        spine.set_visible(False)
    ax_rast.set_yticks([])
    ax_rast.tick_params(left=False, labelleft=False)
    # Keep only bottom spine for x-axis
    ax_rast.spines['bottom'].set_visible(True)
    ax_rast.spines['bottom'].set_color('#cccccc')
    ax_rast.spines['bottom'].set_linewidth(0.5)
    ax_rast.tick_params(axis='x', labelsize=FONT_TICK, colors='#444444',
                        length=3, width=0.7)
    if USE_BOLD:
        plt.setp(ax_rast.get_xticklabels(), fontweight="bold")

    ax_mem.set_xlabel('')
    plt.setp(ax_mem.get_xticklabels(), visible=False)


def _plot_metric_panel(
    ax,
    results_groups: List[Tuple[List[dict], str, str]],
    metric: str,
    *,
    T_list=(32, 64, 128),
    K_max=5,
    log_y=False,
    y_label='',
    x_label='Iteration $K$',
    legend_loc='best',
    legend_ncol=1,
    legend_outside=False,
    percent_y=False,
    tight_y=False,
):
    """Draw metric-vs-K curves for one or more result groups.

    If legend_outside=True, the legend is placed to the right of the axes.
    """
    line_styles = ['-', '--', '-.', ':']
    plotted_lowers, plotted_uppers = [], []

    for gi, (results, model_label, model_color) in enumerate(results_groups):
        data_by_T = _prepare_metric_by_T(results, metric, T_list, K_max, log_y=log_y)
        ls = line_styles[gi % len(line_styles)]

        for ti, T_val in enumerate(T_list):
            d = data_by_T.get(T_val)
            if d is None:
                continue
            t_color = T_COLORS.get(T_val, f'C{ti}')
            t_marker = T_MARKERS.get(T_val, 'o')
            ks = np.arange(1, K_max + 1)

            means = d['means'].copy()
            stds = d['stds'].copy()
            # log_y transformation already applied in _prepare_metric_by_T
            if percent_y:
                means = 100.0 * means
                stds = 100.0 * stds

            valid = d['n_valid'] > 0

            if len(results_groups) > 1:
                lbl = f'{model_label} T={T_val}'
            else:
                lbl = f'T={T_val}'

            ax.plot(ks[valid], means[valid],
                    color=t_color, linestyle=ls,
                    marker=t_marker, markersize=MARKER_SIZE,
                    linewidth=LINE_WIDTH * 0.75, label=lbl,
                    markeredgewidth=0.8, markeredgecolor='white')
            lower = means[valid] - stds[valid]
            upper = means[valid] + stds[valid]
            if percent_y:
                lower = np.maximum(lower, 0.0)
            ax.fill_between(ks[valid],
                            lower,
                            upper,
                            color=t_color, alpha=ALPHA_BAND, linewidth=0)
            plotted_lowers.extend(lower[np.isfinite(lower)])
            plotted_uppers.extend(upper[np.isfinite(upper)])

    ax.set_xlim(0.5, K_max + 0.5)
    if tight_y and plotted_lowers and plotted_uppers:
        data_lo = float(min(plotted_lowers))
        data_hi = float(max(plotted_uppers))
        span = max(data_hi - data_lo, 0.05 * max(abs(data_hi), 1e-9))
        pad = 0.08 * span
        ax.set_ylim(max(0.0, data_lo - pad), data_hi + pad)
    elif not log_y:
        ax.set_ylim(bottom=0)
    if percent_y:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=1))
    ax.set_xlabel(x_label, fontsize=FONT_LABEL)
    ax.set_ylabel(y_label, fontsize=FONT_LABEL, labelpad=3)
    _style_ax(ax, grid=False)
    if legend_loc is not None:
        if legend_outside:
            ax.legend(frameon=True, fancybox=False,
                      loc='center left', bbox_to_anchor=(1.01, 0.5),
                      ncol=legend_ncol, edgecolor='#cccccc',
                      borderpad=0.4, borderaxespad=0.3,
                      prop={"weight": "bold", "size": FONT_LEGEND} if USE_BOLD else {"size": FONT_LEGEND})
        else:
            ax.legend(frameon=True, fancybox=False,
                      loc=legend_loc, ncol=legend_ncol,
                      edgecolor='#cccccc', borderpad=0.3,
                      prop={"weight": "bold", "size": FONT_LEGEND} if USE_BOLD else {"size": FONT_LEGEND})


# ═══════════════════════════════════════════════════════
# Figure builders — wide & narrow layouts
# ═══════════════════════════════════════════════════════

from datetime import datetime

def _save_config(save_dir: str, layout: str, **kwargs):
    """Save all run parameters to a config log file."""
    os.makedirs(save_dir, exist_ok=True)
    config_path = os.path.join(save_dir, "fig2_config.txt")
    with open(config_path, 'w') as f:
        f.write(f"# Figure 2 config — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"layout = {layout}\n")
        for k, v in sorted(kwargs.items()):
            if k in ('inpdep_results',):
                f.write(f"{k} = [{len(v)} entries]\n")
            elif isinstance(v, torch.dtype):
                f.write(f"{k} = {str(v)}\n")
            else:
                f.write(f"{k} = {v}\n")
    print(f'  [config] Saved → {config_path}')


def _build_traj_data(
    *, traj_T, traj_D, traj_B, seed, decay, temperature, amp,
    tol, max_iter, target_rate, device, dtype, cache_dir=None,
):
    """Shared trajectory-data helper for both layouts."""
    return _get_trajectory_data(
        T=traj_T, D=traj_D, B=traj_B, seed=seed,
        decay=decay, temperature=temperature, amp=amp,
        tol=tol, max_iter=max_iter, target_rate=target_rate,
        device=device, dtype=dtype,
        cache_dir=cache_dir,
    )


# ─────────────────────────────────────────────────────
# Wide layout  (spanning two columns, ~14 × 7 in)
# ─────────────────────────────────────────────────────

def make_figure2_wide(
    inpdep_results: List[dict],
    *,
    # ── trajectory ──
    traj_T: int = 32,
    traj_D: int = 32,
    traj_B: int = 8,
    seed: int = 0,
    decay: float = 0.5,
    temperature: float = 5.0,
    amp: float = 1.0,
    tol: float = 1e-3,
    max_iter: int = 50,
    target_rate: float = 0.15,
    # ── metric panels ──
    T_list: List[int] = None,
    K_max: int = 5,
    # ── labels ──
    panel_labels: Optional[Dict[str, str]] = None,
    label_ours: str = 'ScanLIF',
    # ── output ──
    save_path: Optional[str] = None,
    cache_dir: Optional[str] = None,
    dpi: int = 150,
    figsize: Tuple[float, float] = (14, 7),
    device: str = 'cuda',
    dtype: torch.dtype = torch.float32,
) -> plt.Figure:
    """
    Wide 3-panel Figure 2.

    Layout:
      +---------------------------------------------------------+
      |            (a) Trajectory + top horizontal legend       |
      +-----------------------------+---------------------------+
      |  (b) Abs Error              |  (c) Mismatch             |
      +-----------------------------+---------------------------+
    """
    if T_list is None:
        T_list = [32, 64, 128]
    if panel_labels is None:
        panel_labels = DEFAULT_LABELS

    traj_data = _build_traj_data(
        traj_T=traj_T, traj_D=traj_D, traj_B=traj_B, seed=seed,
        decay=decay, temperature=temperature, amp=amp,
        tol=tol, max_iter=max_iter, target_rate=target_rate,
        device=device, dtype=dtype,
        cache_dir=cache_dir,
    )

    # ── Save config ──
    if cache_dir is not None:
        _save_config(cache_dir, 'wide',
                     traj_T=traj_T, traj_D=traj_D, traj_B=traj_B,
                     seed=seed, seed_used=traj_data['seed_used'],
                     decay=decay, temperature=temperature, amp=amp,
                     tol=tol, max_iter=max_iter, target_rate=target_rate,
                     v_th=traj_data['v_th'], rate=traj_data['rate'],
                     T_list=T_list, K_max=K_max, dpi=dpi, dtype=dtype)

    # ── Figure ──
    fig = plt.figure(figsize=figsize)
    # Both rows use the full figure width.  The trajectory legend sits
    # horizontally at the top, where a wide figure has ample room.
    gs = fig.add_gridspec(2, 1,
                          height_ratios=[0.43, 0.57],
                          hspace=0.42,
                          left=0.07, right=0.96,
                          top=0.94, bottom=0.10)

    # ── Panel (a): trajectory + top horizontal legend ──
    gs_a = gs[0].subgridspec(
        2, 1, height_ratios=[0.68, 0.32], hspace=0.04
    )
    ax_mem = fig.add_subplot(gs_a[0])
    ax_rast = fig.add_subplot(gs_a[1], sharex=ax_mem)

    _plot_trajectory_panel(
        ax_mem, ax_rast, traj_data,
        legend_ax=None,
        legend_ncol=3,
        legend_loc='upper center',
        legend_bbox=(0.5, 1.02),
        legend_frame=False,
    )
    ax_mem.text(-0.04, 1.02, panel_labels.get('a', '(a)'),
                transform=ax_mem.transAxes, fontsize=FONT_PANEL, fontweight='bold',
                va='bottom', ha='left')

    # ── Panels (b,c): full-width bottom row ──
    gs_bottom = gs[1].subgridspec(1, 2, wspace=0.30)

    # ── Panel (b): Abs Error vs K ──
    ax_b = fig.add_subplot(gs_bottom[0])
    _plot_metric_panel(
        ax_b,
        [(inpdep_results, label_ours, COLOR_OURS)],
        metric='abs_mean_hard',
        T_list=T_list, K_max=K_max, log_y=True,
        y_label=r'$\log_{10}$ Mean Abs. Error',
        legend_loc='upper right',
        legend_ncol=1,
        legend_outside=False,
    )
    ax_b.text(-0.12, 1.04, panel_labels.get('b', '(b)'),
              transform=ax_b.transAxes, fontsize=FONT_PANEL, fontweight='bold',
              va='bottom', ha='left')

    # ── Panel (c): Spike mismatch vs K ──
    ax_c = fig.add_subplot(gs_bottom[1])
    _plot_metric_panel(
        ax_c,
        [(inpdep_results, label_ours, COLOR_OURS)],
        metric='mismatch_hard',
        T_list=T_list, K_max=K_max, log_y=False,
        y_label='Spike Mismatch Rate',
        legend_loc='upper right',
        legend_ncol=1,
        legend_outside=False,
        percent_y=True,
        tight_y=True,
    )
    ax_c.text(-0.12, 1.04, panel_labels.get('c', '(c)'),
              transform=ax_c.transAxes, fontsize=FONT_PANEL, fontweight='bold',
              va='bottom', ha='left')

    # ── Save ──
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight', pad_inches=0.05)
        print(f'Figure 2 (wide) saved → {save_path}')

    return fig


# ─────────────────────────────────────────────────────
# Narrow layout  (single column, ~7 × 9 in)
# ─────────────────────────────────────────────────────

def make_figure2_narrow(
    inpdep_results: List[dict],
    *,
    # ── trajectory ──
    traj_T: int = 32,
    traj_D: int = 32,
    traj_B: int = 8,
    seed: int = 0,
    decay: float = 0.5,
    temperature: float = 5.0,
    amp: float = 1.0,
    tol: float = 1e-3,
    max_iter: int = 50,
    target_rate: float = 0.15,
    # ── metric panels ──
    T_list: List[int] = None,
    K_max: int = 5,
    # ── labels ──
    panel_labels: Optional[Dict[str, str]] = None,
    label_ours: str = 'ScanLIF',
    # ── output ──
    save_path: Optional[str] = None,
    cache_dir: Optional[str] = None,
    dpi: int = 150,
    figsize: Tuple[float, float] = (6.8, 8.5),
    device: str = 'cuda',
    dtype: torch.dtype = torch.float32,
) -> plt.Figure:
    """
    Narrow single-column 3-panel Figure 2.

    Layout (stacked vertically):
      +---------------------------+
      |    (a) Trajectory         |
      |    [membrane]             |
      |    [raster + legend]      |
      +---------------------------+
      |    (b) Abs Error          |
      +---------------------------+
      |    (c) Mismatch           |
      +---------------------------+
    """
    if T_list is None:
        T_list = [32, 64, 128]
    if panel_labels is None:
        panel_labels = DEFAULT_LABELS

    traj_data = _build_traj_data(
        traj_T=traj_T, traj_D=traj_D, traj_B=traj_B, seed=seed,
        decay=decay, temperature=temperature, amp=amp,
        tol=tol, max_iter=max_iter, target_rate=target_rate,
        device=device, dtype=dtype,
        cache_dir=cache_dir,
    )

    # ── Save config ──
    if cache_dir is not None:
        _save_config(cache_dir, 'narrow',
                     traj_T=traj_T, traj_D=traj_D, traj_B=traj_B,
                     seed=seed, seed_used=traj_data['seed_used'],
                     decay=decay, temperature=temperature, amp=amp,
                     tol=tol, max_iter=max_iter, target_rate=target_rate,
                     v_th=traj_data['v_th'], rate=traj_data['rate'],
                     T_list=T_list, K_max=K_max, dpi=dpi, dtype=dtype)

    # ── Figure: 3 rows × 1 col ──
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, 1,
                          height_ratios=[0.34, 0.31, 0.35],
                          hspace=0.48,
                          left=0.14, right=0.95,
                          top=0.96, bottom=0.06)

    # ── Panel (a): trajectory ──
    gs_a = gs[0].subgridspec(
        2, 1, height_ratios=[0.66, 0.34], hspace=0.04
    )
    ax_mem = fig.add_subplot(gs_a[0])
    ax_rast = fig.add_subplot(gs_a[1], sharex=ax_mem)

    _plot_trajectory_panel(
        ax_mem, ax_rast, traj_data,
        legend_ax=None,
        legend_ncol=3,
        legend_loc='lower right',
        legend_bbox=(1.0, 1.015),
        legend_frame=False,
        legend_compact=True,
    )
    ax_mem.text(-0.07, 1.03, panel_labels.get('a', '(a)'),
                transform=ax_mem.transAxes, fontsize=FONT_PANEL, fontweight='bold',
                va='bottom', ha='left')

    # ── Panel (b): Abs Error ──
    ax_b = fig.add_subplot(gs[1])
    _plot_metric_panel(
        ax_b,
        [(inpdep_results, label_ours, COLOR_OURS)],
        metric='abs_mean_hard',
        T_list=T_list, K_max=K_max, log_y=True,
        y_label=r'$\log_{10}$ Mean Abs. Error',
        legend_loc='upper right',
        legend_ncol=len(T_list),
        legend_outside=False,
    )
    ax_b.text(-0.08, 1.04, panel_labels.get('b', '(b)'),
              transform=ax_b.transAxes, fontsize=FONT_PANEL, fontweight='bold',
              va='bottom', ha='left')

    # ── Panel (c): Spike mismatch ──
    ax_c = fig.add_subplot(gs[2])
    _plot_metric_panel(
        ax_c,
        [(inpdep_results, label_ours, COLOR_OURS)],
        metric='mismatch_hard',
        T_list=T_list, K_max=K_max, log_y=False,
        y_label='Spike Mismatch Rate',
        legend_loc='upper right',
        legend_ncol=len(T_list),
        legend_outside=False,
        percent_y=True,
        tight_y=True,
    )
    ax_c.text(-0.08, 1.04, panel_labels.get('c', '(c)'),
              transform=ax_c.transAxes, fontsize=FONT_PANEL, fontweight='bold',
              va='bottom', ha='left')

    # ── Save ──
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight', pad_inches=0.05)
        print(f'Figure 2 (narrow) saved → {save_path}')

    return fig


# ─────────────────────────────────────────────────────
# Row layout  (three panels in one short horizontal strip)
# ─────────────────────────────────────────────────────

def make_figure2_row(
    inpdep_results: List[dict],
    *,
    # ── trajectory ──
    traj_T: int = 32,
    traj_D: int = 32,
    traj_B: int = 8,
    seed: int = 0,
    decay: float = 0.5,
    temperature: float = 5.0,
    amp: float = 1.0,
    tol: float = 1e-3,
    max_iter: int = 50,
    target_rate: float = 0.15,
    # ── metric panels ──
    T_list: List[int] = None,
    K_max: int = 5,
    # ── labels ──
    panel_labels: Optional[Dict[str, str]] = None,
    label_ours: str = 'ScanLIF',
    # ── output ──
    save_path: Optional[str] = None,
    cache_dir: Optional[str] = None,
    dpi: int = 150,
    figsize: Tuple[float, float] = (14, 3.8),
    device: str = 'cuda',
    dtype: torch.dtype = torch.float32,
) -> plt.Figure:
    """Short, full-width layout with all three panels in a single row.

    Panel (a) is slightly wider because it contains both the membrane trace and
    the three spike strips.  Its separate line legend is intentionally omitted:
    the coloured K=1/K=3/LIF strip labels directly below the trace provide the
    same mapping without consuming vertical space.
    """
    if T_list is None:
        T_list = [32, 64, 128]
    if panel_labels is None:
        panel_labels = DEFAULT_LABELS

    traj_data = _build_traj_data(
        traj_T=traj_T, traj_D=traj_D, traj_B=traj_B, seed=seed,
        decay=decay, temperature=temperature, amp=amp,
        tol=tol, max_iter=max_iter, target_rate=target_rate,
        device=device, dtype=dtype,
        cache_dir=cache_dir,
    )

    if cache_dir is not None:
        _save_config(cache_dir, 'row',
                     traj_T=traj_T, traj_D=traj_D, traj_B=traj_B,
                     seed=seed, seed_used=traj_data['seed_used'],
                     decay=decay, temperature=temperature, amp=amp,
                     tol=tol, max_iter=max_iter, target_rate=target_rate,
                     v_th=traj_data['v_th'], rate=traj_data['rate'],
                     T_list=T_list, K_max=K_max, dpi=dpi, dtype=dtype)

    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(
        1, 3,
        width_ratios=[1.42, 1.0, 1.0],
        wspace=0.38,
        left=0.065, right=0.985,
        top=0.82, bottom=0.22,
    )

    # ── Panel (a): membrane + spike strips; strip labels double as legend ──
    gs_a = gs[0].subgridspec(
        2, 1, height_ratios=[0.67, 0.33], hspace=0.04
    )
    ax_mem = fig.add_subplot(gs_a[0])
    ax_rast = fig.add_subplot(gs_a[1], sharex=ax_mem)
    _plot_trajectory_panel(
        ax_mem, ax_rast, traj_data,
        show_legend=True,
        legend_ncol=3,
        legend_loc='upper center',
        legend_bbox=(0.5, 1.1),
        legend_frame=False,
    )
    ax_mem.text(-0.10, 1.08, panel_labels.get('a', '(a)'),
                transform=ax_mem.transAxes, fontsize=FONT_PANEL,
                fontweight='bold', va='bottom', ha='left')

    # ── Panel (b): membrane error ──
    ax_b = fig.add_subplot(gs[1])
    _plot_metric_panel(
        ax_b,
        [(inpdep_results, label_ours, COLOR_OURS)],
        metric='abs_mean_hard',
        T_list=T_list, K_max=K_max, log_y=True,
        y_label=r'$\log_{10}$ Mean Abs. Error',
        legend_loc='upper right',
        legend_ncol=1,
        legend_outside=False,
    )
    ax_b.text(-0.16, 1.08, panel_labels.get('b', '(b)'),
              transform=ax_b.transAxes, fontsize=FONT_PANEL,
              fontweight='bold', va='bottom', ha='left')

    # ── Panel (c): mismatch in percent with a tight adaptive y-range ──
    ax_c = fig.add_subplot(gs[2])
    _plot_metric_panel(
        ax_c,
        [(inpdep_results, label_ours, COLOR_OURS)],
        metric='mismatch_hard',
        T_list=T_list, K_max=K_max, log_y=False,
        y_label='Spike Mismatch Rate',
        legend_loc='upper right',
        legend_ncol=1,
        legend_outside=False,
        percent_y=True,
        tight_y=True,
    )
    ax_c.text(-0.16, 1.08, panel_labels.get('c', '(c)'),
              transform=ax_c.transAxes, fontsize=FONT_PANEL,
              fontweight='bold', va='bottom', ha='left')

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight', pad_inches=0.05)
        print(f'Figure 2 (row) saved → {save_path}')

    return fig


# ═══════════════════════════════════════════════════════
# Backward-compatible wrapper
# ═══════════════════════════════════════════════════════

def make_figure2(
    inpdep_results: List[dict],
    *,
    traj_T: int = 32,
    traj_D: int = 32,
    traj_B: int = 8,
    seed: int = 0,
    decay: float = 0.5,
    temperature: float = 5.0,
    amp: float = 1.0,
    tol: float = 1e-3,
    max_iter: int = 50,
    target_rate: float = 0.15,
    T_list: List[int] = None,
    K_max: int = 5,
    panel_labels: Optional[Dict[str, str]] = None,
    label_ours: str = 'ScanLIF',
    save_path: Optional[str] = None,
    cache_dir: Optional[str] = None,
    dpi: int = 150,
    figsize: Tuple[float, float] = (14, 7),
    device: str = 'cuda',
    dtype: torch.dtype = torch.float32,
) -> plt.Figure:
    """Backward-compatible wrapper — delegates to make_figure2_wide."""
    return make_figure2_wide(
        inpdep_results,
        traj_T=traj_T, traj_D=traj_D, traj_B=traj_B, seed=seed,
        decay=decay, temperature=temperature, amp=amp,
        tol=tol, max_iter=max_iter, target_rate=target_rate,
        T_list=T_list, K_max=K_max,
        panel_labels=panel_labels, label_ours=label_ours,
        save_path=save_path, cache_dir=cache_dir,
        dpi=dpi, figsize=figsize,
        device=device, dtype=dtype,
    )


# ═══════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse, json
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    parser = argparse.ArgumentParser(description="Generate Figure 2 for paper")
    parser.add_argument("--results_dir", type=str,
                        default="/gemini/code/AAAI27/FidLIFEXP/analysis_output/para_forward/test",
                        help="Directory containing raw sweep results")
    parser.add_argument("--save_dir", type=str,
                        default="/gemini/code/AAAI27/FidLIFEXP/analysis_output/para_forward/test/figures",
                        help="Directory to save output figures")
    parser.add_argument("--save_path", type=str, default=None,
                        help="Single output path (overrides --save_dir when --layout is not 'both')")
    parser.add_argument("--layout", type=str, default="all",
                        choices=["wide", "narrow", "row", "both", "all"],
                        help=("Figure layout: wide (two rows), narrow (one column), "
                              "row (one short horizontal row), both (wide+narrow), "
                              "or all"))
    parser.add_argument("--traj_T", type=int, default=32)
    parser.add_argument("--traj_D", type=int, default=32)
    parser.add_argument("--traj_B", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0,
                        help="Initial seed for trajectory neuron search")
    parser.add_argument("--decay", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=5.0)
    parser.add_argument("--amp", type=float, default=1.0)
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--max_iter", type=int, default=50)
    parser.add_argument("--target_rate", type=float, default=0.15)
    parser.add_argument("--K_max", type=int, default=5)
    parser.add_argument("--dpi", type=int, default=500)
    args = parser.parse_args()

    dtype = torch.float32

    # ── Load results from saved files ──
    raw_dir = os.path.join(args.results_dir, "raw")

    def _load_results(name):
        path = os.path.join(raw_dir, f"{name}_results.json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
        return []

    inpdep_results = _load_results("inpdep")

    if not inpdep_results:
        print("No saved results found. Running sweep (Inpdep only)...")
        from FidLIFEXP.analysis.para_forward import sweep
        T_list = [32, 64, 128]
        seeds = list(range(5))
        inpdep_results, _ = sweep(
            T_list=T_list, D=args.traj_D, B=8, seeds=seeds,
            max_iter=args.max_iter, tol=args.tol, decay=args.decay,
            inpdep_temperature=args.temperature,
            fpt_temperature=args.temperature,
            amp=args.amp, device="cuda", dtype=dtype,
            run_inpdep_flag=True, run_fpt_flag=False,
        )

    # ── Determine save paths and cache dir ──
    if args.save_path:
        wide_path = args.save_path
        base, ext = os.path.splitext(args.save_path)
        narrow_path = args.save_path if args.layout == "narrow" else f"{base}_narrow{ext}"
        row_path = args.save_path if args.layout == "row" else f"{base}_row{ext}"
        cache_dir = os.path.dirname(args.save_path) or "."
    else:
        os.makedirs(args.save_dir, exist_ok=True)
        wide_path = os.path.join(args.save_dir, "fig2_wide.pdf")
        narrow_path = os.path.join(args.save_dir, "fig2_narrow.pdf")
        row_path = os.path.join(args.save_dir, "fig2_row.pdf")
        cache_dir = args.save_dir

    # ── Common keyword arguments ──
    common_kwargs = dict(
        traj_T=args.traj_T, traj_D=args.traj_D, traj_B=args.traj_B,
        seed=args.seed,
        decay=args.decay, temperature=args.temperature, amp=args.amp,
        tol=args.tol, max_iter=args.max_iter, target_rate=args.target_rate,
        K_max=args.K_max, dpi=args.dpi, device="cuda", dtype=dtype,
        cache_dir=cache_dir,
    )

    # ── Generate ──
    if args.layout in ("wide", "both", "all"):
        make_figure2_wide(inpdep_results, save_path=wide_path, **common_kwargs)
    if args.layout in ("narrow", "both", "all"):
        make_figure2_narrow(inpdep_results, save_path=narrow_path, **common_kwargs)
    if args.layout in ("row", "all"):
        make_figure2_row(inpdep_results, save_path=row_path, **common_kwargs)

    print("Done.")