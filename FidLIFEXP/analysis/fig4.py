"""Figure 3.5 — Combined 4-panel figure (2x2)."""

import sys, os, math, json
import subprocess
from datetime import datetime
import torch
import torch.nn as nn
import numpy as np
np.int = int
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.ticker import MaxNLocator, LogLocator, NullFormatter
import seaborn as sns
from collections import defaultdict
from typing import Optional, List, Dict, Tuple
from matplotlib.ticker import FuncFormatter 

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

from FidLIF.dynamics.NeuronAdapter import (
    InpdepFastLIFAdapter, SurrogateSigmoid,
)
from FidLIFEXP.analysis.para_forward import (
    InpdepFastLIFAdapter_Record,
    FPT_iter,
    make_inpdep_models,
    make_fpt_model,
    generate_inputs,
    compute_abs_error,
    inpdep_serial_baseline,
    fpt_serial_baseline,
    inpdep_hard_serial_baseline,
    fpt_hard_serial_baseline,
    sweep as forward_sweep,
)
from inpdep_fast_implicit_iter import InpdepFastImplicitSolver_Record
from FidLIFEXP.analysis.FidLIF.fast_solver_timer import FastLIFTimerSolver
from FidLIF.dynamics.FastLIF import FastLIFDynamics

# Colours & style (unified with fig2)
COLOR_OURS = "#0072B2"   # blue — ScanLIF (our method)
COLOR_FPT  = "#D55E00"   # vermillion — FPT
COLOR_PLIF = "#009E73"   # green — PLIF

T_COLORS = {
    32:  "#0072B2",   # blue
    64:  "#E69F00",   # orange
    128: "#009E73",   # green
    256: "#CC79A7",   # purple
}
T_MARKERS = {32: "o", 64: "s", 128: "D", 256: "^"}
ALPHA_BAND = 0.16  # (原 0.18, 与 fig2_Modified 统一)
LINE_WIDTH  = 2.8
MARKER_SIZE = 6.5

FONT_LABEL  = 18.2   # (原 14)
FONT_TICK   = 18.2   # (原 13)
FONT_LEGEND = 18.2  # (原 14)
FONT_PANEL  = 18.2   # (原 14)

# ── 全局粗体开关 (与 fig2_Modified 统一) ──
USE_BOLD = True  # 改为 False 则取消所有粗体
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

DEFAULT_SAVE_DIR = "/gemini/code/AAAI27/FidLIFEXP/analysis_output/fig3_5"


def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    ax.spines["left"].set_linewidth(0.5)
    ax.spines["bottom"].set_linewidth(0.5)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.tick_params(labelsize=FONT_TICK, colors="#555555")
    if USE_BOLD:
        plt.setp(ax.get_xticklabels() + ax.get_yticklabels(), fontweight="bold")


def _style_ax_log2(ax, T_vals):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xscale("log", base=2)
    ax.set_xticks(T_vals)
    ax.set_xticklabels([f'$2^{{{int(np.log2(t))}}}$' for t in T_vals])
    ax.minorticks_off()
    ax.tick_params(labelsize=FONT_TICK)
    if USE_BOLD:
        plt.setp(ax.get_xticklabels() + ax.get_yticklabels(), fontweight="bold")


def _prepare_metric_by_T(results, metric, T_list, K_max):
    by_T = defaultdict(list)
    for r in results:
        if r["T"] in T_list:
            by_T[r["T"]].append(r[metric])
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
        out[T] = {
            "means": np.nanmean(padded, axis=0),
            "stds": np.nanstd(padded, axis=0),
            "n_valid": np.sum(~np.isnan(padded), axis=0),
        }
    return out


def _save_config(save_dir, **kwargs):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "fig3_5_config.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# fig3_5 config — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        for k, v in sorted(kwargs.items()):
            f.write(f"{k} = {v}\n")
    print(f"  [config] → {path}")


def _get_hardware_info():
    info = {
        "python": sys.version.split()[0],
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda if torch.cuda.is_available() else "N/A",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
    }
    try:
        import triton
        info["triton"] = triton.__version__
    except ImportError:
        info["triton"] = "N/A"
    # GPU driver
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=5)
        info["nvidia_driver"] = result.stdout.strip()
    except Exception:
        info["nvidia_driver"] = "N/A"
    return info


# Panel (b): backward gradient error vs K

GRAD_GROUPS = ["input", "log_dt", "v_rest", "v_th", "base_tau", "base_R", "delta_tau", "delta_R"]


@torch.enable_grad()
def _compute_backward_vs_K_single(
    B, T, D, seed, K_max,
    decay, temperature, amp, tol,
    device, dtype,
    use_param_gen: bool = True,
):
    """For one (T, seed), compare parallel adjoint vs serial BPTT for K=1..K_max.

    If use_param_gen=True, sets input_dependent=True so the param_gen network
    is active and its gradients are included in the comparison.

    Returns dict: {K: {'max_rel': float, 'max_abs': float, 'min_cos': float}, ...}
    """
    # ── Base adapter (used for state_dict copy) ──
    adapter_rec_base, adapter_serial = make_inpdep_models(
        D=D, device=device, dtype=dtype,
        max_iter=K_max, tol=tol, decay=decay,
        temperature=temperature, seed=seed,
        input_dependent=use_param_gen,
    )
    for ad in (adapter_serial, adapter_rec_base):
        ad.core.tau_min = 0.5; ad.core.tau_max = 3.0
        ad.core.R_min   = 0.5; ad.core.R_max   = 2.0
        ad.core.v_th.requires_grad_(True)

    base_state = {k: v.clone() for k, v in adapter_rec_base.state_dict().items()}

    # Build the list of gradient group names
    grad_groups = list(GRAD_GROUPS)
    if not use_param_gen:
        grad_groups = [g for g in grad_groups if g not in ("delta_tau", "delta_R")]

    # ── Input ──
    _, x_inp = generate_inputs(B, T, D, seed=seed, amp=amp,
                               device=device, dtype=dtype)
    x = x_inp.unsqueeze(-1)

    # Serial BPTT (ground truth, done once)
    # param_gen.step() 不走 __call__, hook 捕获不到. 用 monkey-patch 拦截.
    x_serial = x.detach().clone().requires_grad_(True)
    adapter_serial.zero_grad()

    _step_dt_list = []
    _step_dR_list = []
    if use_param_gen:
        _orig_step = adapter_serial.param_gen.step
        def _capture_step(self, x):
            dt, dR = _orig_step(x)
            dt.retain_grad(); dR.retain_grad()
            _step_dt_list.append(dt)
            _step_dR_list.append(dR)
            return dt, dR
        import types
        adapter_serial.param_gen.step = types.MethodType(_capture_step, adapter_serial.param_gen)

    adapter_serial.force_step_hard = True
    adapter_serial.mem_output = True
    v_serial = adapter_serial(x_serial).squeeze(-1)
    loss_serial = v_serial.sum()
    loss_serial.backward()

    if use_param_gen:
        adapter_serial.param_gen.step = _orig_step  # restore

    gs = {
        "input":    x_serial.grad.detach().clone(),
        "log_dt":   adapter_serial.core.log_dt.grad.detach().clone(),
        "v_rest":   adapter_serial.core.v_rest.grad.detach().clone(),
        "v_th":     adapter_serial.core.v_th.grad.detach().clone(),
        "base_tau": adapter_serial.core.base_tau.grad.detach().clone(),
        "base_R":   adapter_serial.core.base_R.grad.detach().clone(),
    }
    if use_param_gen:
        gs["delta_tau"] = torch.stack([dt.grad.detach() for dt in _step_dt_list], dim=1)
        gs["delta_R"]   = torch.stack([dR.grad.detach() for dR in _step_dR_list], dim=1)

    # For each K, parallel adjoint
    eps = 1e-8
    result_by_K = {}

    for K in range(1, K_max + 1):
        # Fresh adapter with max_iter=K, same parameters
        adapter_k, _ = make_inpdep_models(
            D=D, device=device, dtype=dtype,
            max_iter=K, tol=tol, decay=decay,
            temperature=temperature, seed=seed,
            input_dependent=use_param_gen,
        )
        adapter_k.load_state_dict(base_state, strict=False)
        # Verify param_gen weights were actually loaded
        if use_param_gen:
            pk = adapter_k.param_gen.state_dict()
            pb = adapter_rec_base.param_gen.state_dict()
            for key in pb:
                if key in pk and not torch.allclose(pk[key], pb[key]):
                    print(f"  [WARN] param_gen.{key} NOT loaded correctly!")
        adapter_k.core.tau_min = 0.5; adapter_k.core.tau_max = 3.0
        adapter_k.core.R_min   = 0.5; adapter_k.core.R_max   = 2.0
        adapter_k.core.v_th.requires_grad_(True)

        x_par = x.detach().clone().requires_grad_(True)
        adapter_k.zero_grad()

        # Manual forward to expose delta_tau/delta_R
        packed, meta = adapter_k._pack(x_par)
        B2, T_dim, D_dim, _ = packed.shape
        I_3d = packed[..., 0]

        if use_param_gen:
            delta_tau, delta_R = adapter_k.param_gen(I_3d)
            delta_tau.retain_grad(); delta_R.retain_grad()  # non-leaf
            tau, R = adapter_k.core.compute_params(delta_tau, delta_R)
        else:
            delta_tau = delta_R = None
            tau = adapter_k.core.tau_min + (adapter_k.core.tau_max - adapter_k.core.tau_min) * torch.sigmoid(
                adapter_k.core.base_tau.view(1, 1, -1))
            R = adapter_k.core.R_min + (adapter_k.core.R_max - adapter_k.core.R_min) * torch.sigmoid(
                adapter_k.core.base_R.view(1, 1, -1))
        tau = tau.expand(B2, T_dim, D_dim).contiguous()
        R   = R.expand(B2, T_dim, D_dim).contiguous()

        adapter_k.core.log_dt.grad   = None
        adapter_k.core.v_rest.grad   = None
        adapter_k.core.v_th.grad     = None
        adapter_k.core.base_tau.grad = None
        adapter_k.core.base_R.grad   = None

        bound = (adapter_k.core.state_lower_bound, adapter_k.core.state_upper_bound)
        states, _, K_actual = InpdepFastImplicitSolver_Record.apply(
            packed, adapter_k.core, True, None, bound,
            tau, R,
            adapter_k.core.log_dt,
            adapter_k.core.v_rest,
            adapter_k.core.v_th,
        )
        v_par = states[..., 0]

        loss_par = v_par.sum()
        loss_par.backward()

        gp = {
            "input":    x_par.grad.detach().clone(),
            "log_dt":   adapter_k.core.log_dt.grad.detach().clone(),
            "v_rest":   adapter_k.core.v_rest.grad.detach().clone(),
            "v_th":     adapter_k.core.v_th.grad.detach().clone(),
            "base_tau": adapter_k.core.base_tau.grad.detach().clone(),
            "base_R":   adapter_k.core.base_R.grad.detach().clone(),
        }
        if use_param_gen:
            gp["delta_tau"] = delta_tau.grad.detach().clone()
            gp["delta_R"]   = delta_R.grad.detach().clone()

        # ── Compare ──
        rels, abss, coss = [], [], []
        for g_name in grad_groups:
            gp_t = gp[g_name]; gs_t = gs[g_name]
            if gp_t is None or gs_t is None:
                continue  # skip if param_gen grad not available
            rel = float(((gp_t - gs_t).abs() / (gs_t.abs() + eps)).mean().item())
            abs_err = float((gp_t - gs_t).abs().mean().item())
            cos = float(torch.nn.functional.cosine_similarity(
                gp_t.flatten().float(), gs_t.flatten().float(), dim=0).item())
            rels.append(rel); abss.append(abs_err); coss.append(cos)

        result_by_K[K] = {
            "max_rel": max(rels), "max_abs": max(abss), "min_cos": min(coss),
            "K_actual": K_actual if isinstance(K_actual, int) else int(K_actual),
        }

    return {"T": T, "seed": seed, "by_K": result_by_K}


def sweep_backward_vs_K(
    T_list, D, B, seeds, K_max,
    decay, temperature, amp, tol,
    device, dtype,
    cache_dir=None,
    use_param_gen: bool = True,
):
    """Sweep backward error vs K.  Returns list of per-(T,seed) dicts."""
    results = []

    # ── Check cache ──
    cache_file = None
    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = os.path.join(cache_dir, "backward_vs_K_results.json")
        if os.path.exists(cache_file):
            print(f"  [cache] Loading backward results from {cache_file}")
            print(f"  >>> 本次为重新绘制 (re-plot from cached data)")
            with open(cache_file) as f:
                return json.load(f)

    for T in T_list:
        print(f"\nBackward vs K: T={T}", end="", flush=True)
        for seed in seeds:
            r = _compute_backward_vs_K_single(
                B, T, D, seed, K_max,
                decay, temperature, amp, tol,
                device, dtype,
                use_param_gen=use_param_gen,
            )
            results.append(r)
            print(f" s{seed}({r['by_K'][1]['max_rel']:.2e}→{r['by_K'][K_max]['max_rel']:.2e})",
                  end="", flush=True)
        print()

    if cache_file is not None:
        with open(cache_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  [cache] Backward results saved → {cache_file}")

    return results


def _prepare_backward_by_T(bwd_results, T_list, K_max):
    """Aggregate backward results: for each T, compute mean±std of log10(max_rel) per K.

    The returned means and stds are in log10 space (i.e. log10 of the original
    relative error).  When plotting on a log-scale y-axis, exponentiate back:
    ``10**means`` for the line and ``10**(means ± stds)`` for the error band.
    """
    by_T = defaultdict(list)
    for r in bwd_results:
        by_T[r["T"]].append(r)

    out = {}
    for T_val in T_list:
        runs = by_T.get(T_val, [])
        if not runs:
            out[T_val] = None
            continue
        # runs[i]["by_K"][K]["max_rel"]
        n_runs = len(runs)
        means = np.full(K_max, np.nan)
        stds  = np.full(K_max, np.nan)
        for ki in range(K_max):
            K = ki + 1
            vals = []
            for run in runs:
                byK = run["by_K"]
                if str(K) in byK:
                    vals.append(byK[str(K)]["max_rel"])
                elif K in byK:
                    vals.append(byK[K]["max_rel"])
            if vals:
                # Compute mean and std directly in log10 space
                log_vals = np.log10(np.array(vals, dtype=np.float64))
                means[ki] = np.mean(log_vals)
                stds[ki]  = np.std(log_vals)
        out[T_val] = {"means": means, "stds": stds}
    return out




class _FPTTimeWrapper(nn.Module):
    def __init__(self, T, device, dtype=torch.float32, n_iters=3):
        super().__init__()
        self.fpt = FPT_iter(T=T, device=device, dtype=dtype,
                            max_iter=n_iters, tol=1e-5, decay=0.5, temperature=3.0)
        self.fpt.to(device=device, dtype=dtype)
    def forward(self, x):
        spike, _, _ = self.fpt(x); return spike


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

        backend = "torch"
        self.lif = ParametricLIFNode(init_tau=init_tau, v_threshold=v_th,
                                        step_mode="m", backend=backend)
        self.lif.to(device=device, dtype=dtype)
    def forward(self, x):
        x_t = x.transpose(0, 1).contiguous()
        spike = self.lif(x_t)
        return spike.transpose(0, 1).contiguous()
    def reset(self):
        self.lif.reset()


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
    def _reset(m):
        if hasattr(m, "reset"): m.reset()
    for _ in range(n_warmup):
        _reset(model); out = model(x); loss = out.sum()
        loss.backward(); model.zero_grad(set_to_none=True)

    fw_times, bw_times = [], []
    x = x.contiguous()
    for _ in range(n_measure):
        _reset(model); _, fw_ms = _cuda_event_time(model, x)
        _reset(model); out = model(x); loss = out.sum()
        _, bw_ms = _cuda_event_time(loss.backward)
        model.zero_grad(set_to_none=True)
        fw_times.append(fw_ms); bw_times.append(bw_ms)

    fw = np.array(fw_times); bw = np.array(bw_times)
    mem_vals = []
    for _ in range(n_mem):
        _reset(model); torch.cuda.reset_peak_memory_stats()
        out = model(x); loss = out.sum(); loss.backward()
        model.zero_grad(set_to_none=True)
        mem_vals.append(torch.cuda.max_memory_allocated() / 1024**2)

    return {
        "fw_mean": float(fw.mean()), "fw_std": float(fw.std()),
        "bw_mean": float(bw.mean()), "bw_std": float(bw.std()),
        "total_mean": float((fw + bw).mean()), "total_std": float((fw + bw).std()),
        "mem_mb": float(np.mean(mem_vals)),
    }


def _run_timing(T_list, B, D, n_iters, device, dtype, decay, seed,
                n_warmup=5, n_measure=30, n_mem=3):
    tau_aligned = -1.0 / math.log(decay)
    results = []
    for T in T_list:
        fpt = _FPTTimeWrapper(T=T, device=device, dtype=dtype, n_iters=n_iters).eval()
        fl  = _FastLIFTimeWrapper(dim=D, dt_init=1.0, tau=tau_aligned,
                                  temperature=3.0, n_iters=n_iters,
                                  device=device, dtype=dtype).eval()
        pl  = _PLIFTimeWrapper(dim=D, init_tau=tau_aligned, v_th=1.0,
                               device=device, dtype=dtype).eval()

        g = torch.Generator(device="cpu"); g.manual_seed(seed)
        x_cpu = torch.randn(B, T, D, generator=g, dtype=dtype)
        x_3d = x_cpu.to(device=device).requires_grad_(True)
        x_4d = x_3d.unsqueeze(-1).requires_grad_(True)

        r_fpt = _measure_one(fpt, x_3d, n_warmup, n_measure, n_mem)
        r_fl  = _measure_one(fl,  x_4d, n_warmup, n_measure, n_mem)
        r_pl  = _measure_one(pl,  x_3d, n_warmup, n_measure, n_mem)
        results.append({
            "T": T,
            "fpt_total": r_fpt["total_mean"], "fpt_total_std": r_fpt["total_std"],
            "fpt_bw":    r_fpt["bw_mean"],    "fpt_bw_std":    r_fpt["bw_std"],
            "fpt_mem": r_fpt["mem_mb"],
            "fl_total": r_fl["total_mean"], "fl_total_std": r_fl["total_std"],
            "fl_bw":    r_fl["bw_mean"],    "fl_bw_std":    r_fl["bw_std"],
            "fl_mem": r_fl["mem_mb"],
            "pl_total": r_pl["total_mean"], "pl_total_std": r_pl["total_std"],
            "pl_bw":    r_pl["bw_mean"],    "pl_bw_std":    r_pl["bw_std"],
            "pl_mem": r_pl["mem_mb"],
        })
        print(f"  T={T:4d}  F={r_fpt['total_mean']:.1f}  L={r_fl['total_mean']:.1f}  P={r_pl['total_mean']:.1f} ms")
    return results


def _run_memory_vs_K(K_list, T, B, D, device, dtype, decay, seed,
                     n_warmup=5, n_measure=30, n_mem=3):
    tau_aligned = -1.0 / math.log(decay)
    results = []
    g = torch.Generator(device="cpu"); g.manual_seed(seed)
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
        results.append({"K": K, "fpt_mem": r_fpt["mem_mb"], "fl_mem": r_fl["mem_mb"]})
        print(f"  K={K}  F mem={r_fpt['mem_mb']:.1f} MiB  L mem={r_fl['mem_mb']:.1f} MiB")

    pl = _PLIFTimeWrapper(dim=D, init_tau=tau_aligned, v_th=1.0,
                          device=device, dtype=dtype).eval()
    r_pl = _measure_one(pl, x_3d, n_warmup, n_measure, n_mem)
    pl_mem = r_pl["mem_mb"]
    print(f"  PLIF mem={pl_mem:.1f} MiB")
    return results, pl_mem


# Figure 3.5  — backward gradient error vs K
# ═══════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════

def make_figure3_5(
    inpdep_results: List[dict],
    fpt_results: List[dict],
    backward_results: List[dict],
    timing_results: Optional[List[dict]] = None,
    mem_results: Optional[List[dict]] = None,
    plif_mem: Optional[float] = None,
    *,
    T_list=(32, 64, 128),
    K_max: int = 5,
    label_ours: str = "Ours",
    label_fpt: str = "FPT",
    label_plif: str = "PLIF",
    save_path: Optional[str] = None,
    dpi: int = 150,
    figsize: Tuple[float, float] = (10, 7.5),
) -> plt.Figure:
    """
    2×2 Figure 3.5.

    (a) Top-left:     Backward max grad error vs K (ScanLIF)
    (b) Top-right:    Backward time vs T           (K=3, all models)
    (c) Bottom-left:  Total time vs T              (K=3, all models)
    (d) Bottom-right: Peak memory vs K             (T=256)
    """
    # ── Figure ──
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 2,
                          hspace=0.48, wspace=0.28,
                          left=0.10, right=0.97,
                          top=0.94, bottom=0.10)

    # Panel (a): Backward max gradient error vs K
    ax_a = fig.add_subplot(gs[0, 0])
    bwd_by_T = _prepare_backward_by_T(backward_results, T_list, K_max)
    for ti, T in enumerate(T_list):
        d = bwd_by_T.get(T)
        if d is None or np.all(np.isnan(d["means"])):
            continue
        t_color = T_COLORS.get(T, f"C{ti}")
        t_marker = T_MARKERS.get(T, "o")
        ks = np.arange(1, K_max + 1)
        valid = ~np.isnan(d["means"])
        ax_a.plot(ks[valid], 10.0 ** d["means"][valid], color=t_color,
                  marker=t_marker, markersize=MARKER_SIZE, linewidth=LINE_WIDTH * 0.75,
                  label=f"T={T}")
        ax_a.fill_between(ks[valid],
                          10.0 ** (d["means"][valid] - d["stds"][valid]),
                          10.0 ** (d["means"][valid] + d["stds"][valid]),
                          color=t_color, alpha=ALPHA_BAND, linewidth=0)

    ax_a.set_xlim(0.5, K_max + 0.5)
    ax_a.set_yscale("log")
    ax_a.yaxis.set_major_locator(LogLocator(base=10))
    ax_a.yaxis.set_minor_locator(LogLocator(base=10, subs=[]))
    ax_a.yaxis.set_minor_formatter(NullFormatter())
    ax_a.set_xlabel("Iteration $K$", fontsize=FONT_LABEL, fontweight="bold")
    ax_a.set_ylabel("Max Gradient Relative Error", fontsize=FONT_LABEL - 1, fontweight="bold")
    _style_ax(ax_a)
    ax_a.legend(frameon=True, edgecolor="#cccccc",
                loc="upper right", prop={"weight": "bold", "size": FONT_LEGEND - 1})
    ax_a.set_title("(a) Backward Grad. Error", fontsize=FONT_PANEL, fontweight="bold", pad=6)

    # Panel (b): Backward time vs T
    ax_b = fig.add_subplot(gs[0, 1])
    if timing_results is not None:
        Ts_arr = np.array([r["T"] for r in timing_results])
        for prefix, color, lbl in [
            ("fpt", COLOR_FPT, label_fpt),
            ("fl",  COLOR_OURS, label_ours),
            ("pl",  COLOR_PLIF, label_plif),
        ]:
            m = np.array([r[f"{prefix}_bw"] for r in timing_results])
            s = np.array([r[f"{prefix}_bw_std"] for r in timing_results])
            ax_b.plot(Ts_arr, m, "o-", color=color, label=lbl,
                      linewidth=LINE_WIDTH * 0.75, markersize=MARKER_SIZE)
            ax_b.fill_between(Ts_arr, m - s, m + s, color=color,
                              alpha=ALPHA_BAND, linewidth=0)
        ax_b.set_yscale("log")
        _style_ax_log2(ax_b, Ts_arr)
        ax_b.set_xlabel("Time Steps $T$", fontsize=FONT_LABEL, fontweight="bold")
        ax_b.set_ylabel("Backward Time (ms)", fontsize=FONT_LABEL, fontweight="bold")
        ax_b.legend(frameon=True, edgecolor="#cccccc",
                    prop={"weight": "bold", "size": FONT_LEGEND - 1})
    else:
        ax_b.text(0.5, 0.5, "Timing data not available\n(run with --run_timing)",
                  transform=ax_b.transAxes, ha="center", va="center", fontsize=10)
        _style_ax(ax_b)
    ax_b.set_title("(b) Backward Time vs $T$", fontsize=FONT_PANEL, fontweight="bold", pad=6)

    # Panel (c): Total time vs T
    ax_c = fig.add_subplot(gs[1, 0])
    if timing_results is not None:
        Ts_arr = np.array([r["T"] for r in timing_results])
        for prefix, color, lbl in [
            ("fpt", COLOR_FPT, label_fpt),
            ("fl",  COLOR_OURS, label_ours),
            ("pl",  COLOR_PLIF, label_plif),
        ]:
            m = np.array([r[f"{prefix}_total"] for r in timing_results])
            s = np.array([r[f"{prefix}_total_std"] for r in timing_results])
            ax_c.plot(Ts_arr, m, "o-", color=color, label=lbl,
                      linewidth=LINE_WIDTH * 0.75, markersize=MARKER_SIZE)
            ax_c.fill_between(Ts_arr, m - s, m + s, color=color,
                              alpha=ALPHA_BAND, linewidth=0)
        ax_c.set_yscale("log")
        _style_ax_log2(ax_c, Ts_arr)
        ax_c.set_xlabel("Time Steps $T$", fontsize=FONT_LABEL, fontweight="bold")
        ax_c.set_ylabel("Total Time (ms)", fontsize=FONT_LABEL, fontweight="bold")
        ax_c.legend(frameon=True, edgecolor="#cccccc",
                    prop={"weight": "bold", "size": FONT_LEGEND - 1})
    else:
        ax_c.text(0.5, 0.5, "Timing data not available\n(run with --run_timing)",
                  transform=ax_c.transAxes, ha="center", va="center", fontsize=10)
        _style_ax(ax_c)
    ax_c.set_title("(c) Total Time vs $T$", fontsize=FONT_PANEL, fontweight="bold", pad=6)

    # Panel (d): Peak memory vs K
    ax_d = fig.add_subplot(gs[1, 1])
    if mem_results is not None:
        Ks_arr = np.array([r["K"] for r in mem_results])
        for prefix, color, lbl in [
            ("fpt", COLOR_FPT, label_fpt),
            ("fl",  COLOR_OURS, label_ours),
        ]:
            m = np.array([r[f"{prefix}_mem"] for r in mem_results])
            ax_d.plot(Ks_arr, m, "s-", color=color, label=lbl,
                      linewidth=LINE_WIDTH * 0.75, markersize=MARKER_SIZE)
        if plif_mem is not None:
            ax_d.axhline(y=plif_mem, color=COLOR_PLIF, linestyle="--",
                         linewidth=LINE_WIDTH * 0.75, label=label_plif)
        ax_d.set_xlabel("Iterations $K$", fontsize=FONT_LABEL, fontweight="bold")
        ax_d.set_ylabel("Peak GPU Memory (MiB)", fontsize=FONT_LABEL, fontweight="bold")
        ax_d.legend(frameon=True, edgecolor="#cccccc",
                    loc="upper left", prop={"weight": "bold", "size": FONT_LEGEND - 1})
        _style_ax(ax_d)
    else:
        ax_d.text(0.5, 0.5, "Memory data not available\n(run with --run_timing)",
                  transform=ax_d.transAxes, ha="center", va="center", fontsize=10)
        _style_ax(ax_d)
    ax_d.set_title("(d) Peak Memory vs $K$", fontsize=FONT_PANEL, fontweight="bold", pad=6)

    # ── Save ──
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight", pad_inches=0.05)
        print(f"Figure 3.5 saved → {save_path}")

    return fig


# ═══════════════════════════════════════════════════════
# FIGURE 3.5 — horizontal 1×4 layout
# ═══════════════════════════════════════════════════════

def make_figure3_5_horizontal(
    inpdep_results: List[dict],
    fpt_results: List[dict],
    backward_results: List[dict],
    timing_results: Optional[List[dict]] = None,
    mem_results: Optional[List[dict]] = None,
    plif_mem: Optional[float] = None,
    *,
    T_list=(32, 64, 128),
    K_max: int = 5,
    label_ours: str = "Ours",
    label_fpt: str = "FPT",
    label_plif: str = "PLIF",
    save_path: Optional[str] = None,
    dpi: int = 150,
    figsize: Tuple[float, float] = (14, 4.2),
) -> plt.Figure:
    """1×4 horizontal layout — same 4 panels side-by-side."""
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(1, 4,
                          wspace=0.32,
                          left=0.05, right=0.98,
                          top=0.92, bottom=0.18)

    # ── Panel (a): Backward max gradient error vs K ──
    ax_a = fig.add_subplot(gs[0, 0])
    bwd_by_T = _prepare_backward_by_T(backward_results, T_list, K_max)
    for ti, T in enumerate(T_list):
        d = bwd_by_T.get(T)
        if d is None or np.all(np.isnan(d["means"])):
            continue
        t_color = T_COLORS.get(T, f"C{ti}")
        t_marker = T_MARKERS.get(T, "o")
        ks = np.arange(1, K_max + 1)
        valid = ~np.isnan(d["means"])
        ax_a.plot(ks[valid], 10.0 ** d["means"][valid], color=t_color,
                  marker=t_marker, markersize=MARKER_SIZE, linewidth=LINE_WIDTH * 0.75,
                  label=f"T={T}")
        ax_a.fill_between(ks[valid],
                          10.0 ** (d["means"][valid] - d["stds"][valid]),
                          10.0 ** (d["means"][valid] + d["stds"][valid]),
                          color=t_color, alpha=ALPHA_BAND, linewidth=0)

    ax_a.set_xlim(0.5, K_max + 0.5)
    ax_a.set_yscale("log")
    ax_a.yaxis.set_major_locator(LogLocator(base=10))
    ax_a.yaxis.set_minor_locator(LogLocator(base=10, subs=[]))
    ax_a.yaxis.set_minor_formatter(NullFormatter())
    ax_a.set_xlabel("Iteration $K$", fontsize=FONT_LABEL, fontweight="bold")
    ax_a.set_ylabel("Max Gradient Relative Error", fontsize=FONT_LABEL - 1, fontweight="bold")
    _style_ax(ax_a)
    ax_a.legend(frameon=True, edgecolor="#cccccc",
                loc="upper right", prop={"weight": "bold", "size": FONT_LEGEND - 2})
    ax_a.set_title("(a) Backward Grad. Err.", fontsize=FONT_PANEL - 1,
                   fontweight="bold", pad=2)

    # ── Panel (b): Backward time vs T ──
    ax_b = fig.add_subplot(gs[0, 1])
    if timing_results is not None:
        Ts_arr = np.array([r["T"] for r in timing_results])
        for prefix, color, lbl in [
            ("fpt", COLOR_FPT, label_fpt),
            ("fl",  COLOR_OURS, label_ours),
            ("pl",  COLOR_PLIF, label_plif),
        ]:
            m = np.array([r[f"{prefix}_bw"] for r in timing_results])
            s = np.array([r[f"{prefix}_bw_std"] for r in timing_results])
            ax_b.plot(Ts_arr, m, "o-", color=color, label=lbl,
                      linewidth=LINE_WIDTH * 0.75, markersize=MARKER_SIZE)
            ax_b.fill_between(Ts_arr, m - s, m + s, color=color,
                              alpha=ALPHA_BAND, linewidth=0)
        ax_b.set_yscale("log")
        _style_ax_log2(ax_b, Ts_arr)
        ax_b.set_xlabel("Time Steps $T$", fontsize=FONT_LABEL, fontweight="bold")
        ax_b.set_ylabel("Backward Time (ms)", fontsize=FONT_LABEL, fontweight="bold")
        ax_b.legend(frameon=True, edgecolor="#cccccc",
                    prop={"weight": "bold", "size": FONT_LEGEND - 2})
    else:
        ax_b.text(0.5, 0.5, "Timing data not available\n(run with --run_timing)",
                  transform=ax_b.transAxes, ha="center", va="center", fontsize=8)
        _style_ax(ax_b)
    ax_b.set_title("(b) Backward Time", fontsize=FONT_PANEL - 1,
                   fontweight="bold", pad=2)

    # ── Panel (c): Total time vs T ──
    ax_c = fig.add_subplot(gs[0, 2])
    if timing_results is not None:
        Ts_arr = np.array([r["T"] for r in timing_results])
        for prefix, color, lbl in [
            ("fpt", COLOR_FPT, label_fpt),
            ("fl",  COLOR_OURS, label_ours),
            ("pl",  COLOR_PLIF, label_plif),
        ]:
            m = np.array([r[f"{prefix}_total"] for r in timing_results])
            s = np.array([r[f"{prefix}_total_std"] for r in timing_results])
            ax_c.plot(Ts_arr, m, "o-", color=color, label=lbl,
                      linewidth=LINE_WIDTH * 0.75, markersize=MARKER_SIZE)
            ax_c.fill_between(Ts_arr, m - s, m + s, color=color,
                              alpha=ALPHA_BAND, linewidth=0)
        ax_c.set_yscale("log")
        _style_ax_log2(ax_c, Ts_arr)
        ax_c.set_xlabel("Time Steps $T$", fontsize=FONT_LABEL, fontweight="bold")
        ax_c.set_ylabel("Total Time (ms)", fontsize=FONT_LABEL, fontweight="bold")
        ax_c.legend(frameon=True, edgecolor="#cccccc",
                    prop={"weight": "bold", "size": FONT_LEGEND - 2})
    else:
        ax_c.text(0.5, 0.5, "Timing data not available\n(run with --run_timing)",
                  transform=ax_c.transAxes, ha="center", va="center", fontsize=8)
        _style_ax(ax_c)
    ax_c.set_title("(c) Total Time", fontsize=FONT_PANEL - 1,
                   fontweight="bold", pad=2)

    # ── Panel (d): Peak memory vs K ──
    ax_d = fig.add_subplot(gs[0, 3])
    if mem_results is not None:
        Ks_arr = np.array([r["K"] for r in mem_results])
        for prefix, color, lbl in [
            ("fpt", COLOR_FPT, label_fpt),
            ("fl",  COLOR_OURS, label_ours),
        ]:
            m = np.array([r[f"{prefix}_mem"] for r in mem_results])
            ax_d.plot(Ks_arr, m, "s-", color=color, label=lbl,
                      linewidth=LINE_WIDTH * 0.75, markersize=MARKER_SIZE)
        if plif_mem is not None:
            ax_d.axhline(y=plif_mem, color=COLOR_PLIF, linestyle="--",
                         linewidth=LINE_WIDTH * 0.75, label=label_plif)
        ax_d.set_xlabel("Iterations $K$", fontsize=FONT_LABEL, fontweight="bold")
        ax_d.set_ylabel("Peak GPU Memory (GiB)", fontsize=FONT_LABEL, fontweight="bold")
        ax_d.yaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x/1024:.1f}'))
        ax_d.legend(frameon=True, edgecolor="#cccccc",
                    loc="upper left", prop={"weight": "bold", "size": FONT_LEGEND - 2})
        _style_ax(ax_d)
    else:
        ax_d.text(0.5, 0.5, "Memory data not available\n(run with --run_timing)",
                  transform=ax_d.transAxes, ha="center", va="center", fontsize=8)
        _style_ax(ax_d)
    ax_d.set_title("(d) Peak Memory", fontsize=FONT_PANEL - 1,
                   fontweight="bold", pad=4)

    # ── Save ──
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight", pad_inches=0.05)
        print(f"Figure 3.5 (horizontal) saved → {save_path}")

    return fig


# ═══════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    parser = argparse.ArgumentParser(description="Generate Figure 3.5 (2×2 grid or 1×4 horizontal)")
    parser.add_argument("--results_dir", type=str,
                        default="/gemini/code/AAAI27/FidLIFEXP/analysis_output/para_forward/test",
                        help="Directory with sweep results (inpdep/fpt_results.json)")
    parser.add_argument("--save_dir", type=str, default=DEFAULT_SAVE_DIR,
                        help="Output directory for figure + data")
    parser.add_argument("--tag", type=str, default="test")
    parser.add_argument("--dpi", type=int, default=500)
    parser.add_argument("--layout", type=str, default="horizontal",
                        choices=["grid", "horizontal"],
                        help="Figure layout: 'grid' (2×2) or 'horizontal' (1×4)")
    # ── forward sweep ──
    parser.add_argument("--B_fwd", type=int, default=64)
    parser.add_argument("--D_fwd", type=int, default=128)
    parser.add_argument("--n_seeds_fwd", type=int, default=5)
    parser.add_argument("--decay", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=5.0)
    parser.add_argument("--amp", type=float, default=1.0)
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--max_iter", type=int, default=50)
    # ── backward sweep ──
    parser.add_argument("--B_bwd", type=int, default=128)
    parser.add_argument("--D_bwd", type=int, default=1024)
    parser.add_argument("--n_seeds_bwd", type=int, default=5)
    parser.add_argument("--K_max", type=int, default=5)
    parser.add_argument("--skip_backward", action="store_true",
                        help="Skip backward gradient sweep")
    parser.add_argument("--no_param_gen", action="store_true",
                        help="Disable param_gen in backward comparison (use static params)")
    # ── timing ──
    parser.add_argument("--run_timing", action="store_true",
                        help="Run timing benchmarks (slow; skip if cached)")
    parser.add_argument("--B_time", type=int, default=128)
    parser.add_argument("--D_time", type=int, default=1024)
    parser.add_argument("--T_time_list", type=int, nargs="+",
                        default=[32, 64, 128, 256, 512, 1024])
    parser.add_argument("--n_iters_time", type=int, default=3)
    parser.add_argument("--T_mem", type=int, default=256)
    parser.add_argument("--K_mem_list", type=int, nargs="+",
                        default=[1, 2, 3, 4, 5])
    parser.add_argument("--B_mem", type=int, default=128)
    parser.add_argument("--D_mem", type=int, default=1024)
    parser.add_argument("--n_warmup", type=int, default=5)
    parser.add_argument("--n_measure", type=int, default=30)
    parser.add_argument("--dtype", type=str, default="float32",
                        choices=["float32", "float64"],
                        help="Floating-point precision for backward sweep")
    args = parser.parse_args()

    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    out_dir = os.path.join(args.save_dir, args.tag)
    os.makedirs(out_dir, exist_ok=True)

    # ── Hardware info ──
    hw = _get_hardware_info()
    print("Hardware:")
    for k, v in hw.items():
        print(f"  {k}: {v}")

    # Load / run forward sweep data
    raw_dir = os.path.join(args.results_dir, "raw")

    def _load(name):
        p = os.path.join(raw_dir, f"{name}_results.json")
        return json.load(open(p)) if os.path.exists(p) else []

    inpdep_results = _load("inpdep")
    fpt_results = _load("fpt")

    T_list = [32, 64, 128]

    if not inpdep_results or not fpt_results:
        print("No saved sweep results. Running forward sweep …")
        seeds = list(range(args.n_seeds_fwd))
        inpdep_results, fpt_results = forward_sweep(
            T_list=T_list, D=args.D_fwd, B=args.B_fwd, seeds=seeds,
            max_iter=args.max_iter, tol=args.tol, decay=args.decay,
            inpdep_temperature=args.temperature,
            fpt_temperature=args.temperature,
            amp=args.amp, device="cuda", dtype=dtype,
            run_inpdep_flag=True, run_fpt_flag=True,
        )
        from para_forward import save_results as _save_fwd
        _save_fwd(inpdep_results, fpt_results, save_dir=args.results_dir, tag="")

    # Backward gradient vs K
    if args.skip_backward:
        backward_results = []
        print("Skipped backward sweep (--skip_backward)")
    else:
        bwd_seeds = list(range(args.n_seeds_bwd))
        backward_results = sweep_backward_vs_K(
            T_list=T_list, D=args.D_bwd, B=args.B_bwd,
            seeds=bwd_seeds, K_max=args.K_max,
            decay=args.decay, temperature=args.temperature,
            amp=args.amp, tol=args.tol,
            device="cuda", dtype=dtype,
            cache_dir=out_dir,
            use_param_gen=not args.no_param_gen,
        )

    # ═══ Timing / memory ═══
    timing_results = None
    mem_results = None
    plif_mem = None
    timing_cache = os.path.join(out_dir, "timing_results.json")

    if args.run_timing:
        print("\nRunning timing benchmarks …")
        timing_results = _run_timing(
            T_list=args.T_time_list, B=args.B_time, D=args.D_time,
            n_iters=args.n_iters_time, device="cuda", dtype=dtype,
            decay=args.decay, seed=42,
            n_warmup=args.n_warmup, n_measure=args.n_measure,
        )
        mem_results, plif_mem = _run_memory_vs_K(
            K_list=args.K_mem_list, T=args.T_mem,
            B=args.B_mem, D=args.D_mem,
            device="cuda", dtype=dtype, decay=args.decay, seed=43,
            n_warmup=args.n_warmup, n_measure=args.n_measure,
        )
        with open(timing_cache, "w") as f:
            json.dump({"timing": timing_results, "memory": mem_results,
                       "plif_mem": plif_mem}, f, indent=2)
        print(f"  [cache] Timing saved → {timing_cache}")
    elif os.path.exists(timing_cache):
        print(f"  [cache] Loading timing from {timing_cache}")
        with open(timing_cache) as f:
            tc = json.load(f)
        timing_results = tc.get("timing")
        mem_results = tc.get("memory")
        plif_mem = tc.get("plif_mem")
    else:
        print("Timing data not available. Run with --run_timing to generate.")

    # Save config
    _save_config(out_dir,
                 B_fwd=args.B_fwd, D_fwd=args.D_fwd, n_seeds_fwd=args.n_seeds_fwd,
                 B_bwd=args.B_bwd, D_bwd=args.D_bwd, n_seeds_bwd=args.n_seeds_bwd,
                 K_max=args.K_max, decay=args.decay, temperature=args.temperature,
                 amp=args.amp, tol=args.tol, max_iter=args.max_iter,
                 use_param_gen=not args.no_param_gen,
                 T_time_list=args.T_time_list, T_mem=args.T_mem,
                 K_mem_list=args.K_mem_list,
                 B_time=args.B_time, D_time=args.D_time,
                 B_mem=args.B_mem, D_mem=args.D_mem,
                 n_iters_time=args.n_iters_time,
                 n_warmup=args.n_warmup, n_measure=args.n_measure,
                 **hw)

    # ═══ Generate figure ═══
    fig_path = os.path.join(out_dir, "fig3_5.pdf")
    if args.layout == "horizontal":
        fig_path = os.path.join(out_dir, "fig3_5_horizontal.pdf")
        make_figure3_5_horizontal(
            inpdep_results, fpt_results,
            backward_results,
            timing_results=timing_results,
            mem_results=mem_results,
            plif_mem=plif_mem,
            T_list=T_list, K_max=args.K_max,
            save_path=fig_path, dpi=args.dpi,
        )
    else:
        make_figure3_5(
            inpdep_results, fpt_results,
            backward_results,
            timing_results=timing_results,
            mem_results=mem_results,
            plif_mem=plif_mem,
            T_list=T_list, K_max=args.K_max,
            save_path=fig_path, dpi=args.dpi,
        )

    print("\nDone.")
