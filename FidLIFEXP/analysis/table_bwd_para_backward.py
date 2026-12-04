"""Backward gradient comparison: parallel adjoint vs serial BPTT."""

import sys, os, math, json
import torch
import torch.nn as nn
import numpy as np
from collections import defaultdict
from typing import Optional, List, Dict, Tuple

# ── Paths ──
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append("/gemini/code/")
sys.path.append("/gemini/code/AAAI27/")
sys.path.append("/gemini/code/AAAI27/FidLIFEXP/analysis/FidLIF")

from FidLIF.dynamics.NeuronAdapter import InpdepFastLIFAdapter
from FidLIFEXP.analysis.para_forward import (
    InpdepFastLIFAdapter_Record,
    make_inpdep_models,
    generate_inputs,
)
from inpdep_fast_implicit_iter import InpdepFastImplicitSolver_Record

DEFAULT_SAVE_DIR = "/gemini/code/AAAI27/FidLIFEXP/analysis_output/para_backward"

# Single-run gradient comparison



@torch.enable_grad()
def compare_gradients_single(
    B: int, T: int, D: int, *,
    seed: int = 0,
    decay: float = 0.5,
    temperature: float = 5.0,
    amp: float = 1.0,
    tol: float = 1e-3,
    max_iter: int = 0,          # 0 = no iteration, use explicit_guess as-is
    device: str = 'cuda',
    dtype: torch.dtype = torch.float32,
    use_param_gen: bool = True,
) -> dict:
    """
    Compare parallel adjoint gradients vs serial BPTT for one run.

    If use_param_gen=True, sets use_static_params=False so param_gen is active
    and its gradients are included.

    Returns a flat dict with per-gradient-group metrics plus meta.
    """
    # ── 1) Models (non-trivial tau/R range so base_tau / base_R get gradients) ──
    adapter_rec, adapter_serial = make_inpdep_models(
        D=D, device=device, dtype=dtype,
        max_iter=max_iter, tol=tol, decay=decay,
        temperature=temperature, seed=seed,
    )
    # Override to non-trivial ranges
    for ad in (adapter_serial, adapter_rec):
        ad.core.tau_min = 0.5
        ad.core.tau_max = 3.0
        ad.core.R_min   = 0.5
        ad.core.R_max   = 2.0
        ad.core.v_th.requires_grad_(True)
        if use_param_gen:
            ad.use_static_params = False  # activate param_gen

    # ── 2) Input ──
    _, x_inp = generate_inputs(B, T, D, seed=seed, amp=amp,
                               device=device, dtype=dtype)
    x = x_inp.unsqueeze(-1)

    # Serial BPTT
    x_grad = x.detach().clone().requires_grad_(True)
    adapter_serial.zero_grad()

    _step_dt_list = []
    _step_dR_list = []
    if use_param_gen:
        _orig_step = adapter_serial.param_gen.step
        def _capture_step(self, x):
            dt, dR = _orig_step(x)
            dt.retain_grad(); dR.retain_grad()  # non-leaf, must explicitly retain
            _step_dt_list.append(dt)
            _step_dR_list.append(dR)
            return dt, dR
        import types
        adapter_serial.param_gen.step = types.MethodType(_capture_step, adapter_serial.param_gen)

    adapter_serial.force_step_hard = True
    adapter_serial.mem_output = True
    v_serial = adapter_serial(x_grad).squeeze(-1)

    loss_serial = v_serial.sum()
    loss_serial.backward()

    if use_param_gen:
        adapter_serial.param_gen.step = _orig_step  # restore

    gs_input    = x_grad.grad.detach().clone()
    gs_log_dt   = adapter_serial.core.log_dt.grad.detach().clone()
    gs_v_rest   = adapter_serial.core.v_rest.grad.detach().clone()
    gs_v_th     = adapter_serial.core.v_th.grad.detach().clone()
    gs_base_tau = adapter_serial.core.base_tau.grad.detach().clone()
    gs_base_R   = adapter_serial.core.base_R.grad.detach().clone()
    if use_param_gen:
        # stack per-timestep grads → [B, T, D] to match parallel shape
        gs_delta_tau = torch.stack([dt.grad.detach() for dt in _step_dt_list], dim=1)
        gs_delta_R   = torch.stack([dR.grad.detach() for dR in _step_dR_list], dim=1)
    else:
        gs_delta_tau = gs_delta_R = None

    v_serial_det = v_serial.detach()
    x_grad.grad = None

    # Parallel adjoint (manual forward to expose delta_tau/delta_R)
    adapter_rec.load_state_dict(adapter_serial.state_dict(), strict=False)

    packed, meta = adapter_rec._pack(x_grad)
    B2, T_dim, D_dim, _ = packed.shape
    I_3d = packed[..., 0]

    if use_param_gen:
        delta_tau, delta_R = adapter_rec.param_gen(I_3d)
        delta_tau.retain_grad(); delta_R.retain_grad()  # non-leaf
        tau, R = adapter_rec.core.compute_params(delta_tau, delta_R)
    else:
        delta_tau = delta_R = None
        tau = adapter_rec.core.tau_min + (adapter_rec.core.tau_max - adapter_rec.core.tau_min) * torch.sigmoid(
            adapter_rec.core.base_tau.view(1, 1, -1))
        R = adapter_rec.core.R_min + (adapter_rec.core.R_max - adapter_rec.core.R_min) * torch.sigmoid(
            adapter_rec.core.base_R.view(1, 1, -1))
    tau = tau.expand(B2, T_dim, D_dim).contiguous()
    R   = R.expand(B2, T_dim, D_dim).contiguous()

    adapter_rec.core.log_dt.grad   = None
    adapter_rec.core.v_rest.grad   = None
    adapter_rec.core.v_th.grad     = None
    adapter_rec.core.base_tau.grad = None
    adapter_rec.core.base_R.grad   = None

    bound = (adapter_rec.core.state_lower_bound, adapter_rec.core.state_upper_bound)
    states, _, K_par = InpdepFastImplicitSolver_Record.apply(
        packed, adapter_rec.core, True,
        v_serial_det.unsqueeze(-1),
        bound,
        tau, R,
        adapter_rec.core.log_dt,
        adapter_rec.core.v_rest,
        adapter_rec.core.v_th,
    )
    v_par = states[..., 0]

    loss_par = v_par.sum()
    loss_par.backward()

    gp_input    = x_grad.grad.detach().clone()
    gp_log_dt   = adapter_rec.core.log_dt.grad.detach().clone()
    gp_v_rest   = adapter_rec.core.v_rest.grad.detach().clone()
    gp_v_th     = adapter_rec.core.v_th.grad.detach().clone()
    gp_base_tau = adapter_rec.core.base_tau.grad.detach().clone()
    gp_base_R   = adapter_rec.core.base_R.grad.detach().clone()
    gp_delta_tau = delta_tau.grad.detach().clone() if use_param_gen else None
    gp_delta_R   = delta_R.grad.detach().clone()   if use_param_gen else None

    # Compare
    eps = 1e-8

    def _metrics(gp, gs):
        rel = ((gp - gs).abs() / (gs.abs() + eps)).mean().item()
        abs_err = (gp - gs).abs().mean().item()
        cos = float(torch.nn.functional.cosine_similarity(
            gp.flatten().float(), gs.flatten().float(), dim=0).item())
        return rel, abs_err, cos

    fwd_err = float((v_par.detach() - v_serial_det).abs().max().item())

    out = {'T': T, 'seed': seed, 'K_par': K_par, 'fwd_err': fwd_err}

    pairs = [
        ('input',    gp_input,    gs_input),
        ('log_dt',   gp_log_dt,   gs_log_dt),
        ('v_rest',   gp_v_rest,   gs_v_rest),
        ('v_th',     gp_v_th,     gs_v_th),
        ('base_tau', gp_base_tau, gs_base_tau),
        ('base_R',   gp_base_R,   gs_base_R),
    ]
    if use_param_gen:
        pairs.append(('delta_tau', gp_delta_tau, gs_delta_tau))
        pairs.append(('delta_R',   gp_delta_R,   gs_delta_R))

    for name, gp, gs in pairs:
        if gp is None or gs is None:
            continue
        r, a, c = _metrics(gp, gs)
        out[f'{name}_rel_mean'] = r
        out[f'{name}_abs_mean'] = a
        out[f'{name}_cos_sim']  = c
        # gradient norms — diagnose zero-gradient issue
        out[f'{name}_norm_gs'] = float(gs.abs().max().item())
        out[f'{name}_norm_gp'] = float(gp.abs().max().item())

    return out


def sweep_backward(
    T_list: List[int],
    D: int, B: int,
    seeds: List[int], *,
    max_iter: int = 0,
    tol: float = 1e-3,
    device: str = 'cuda',
    dtype: torch.dtype = torch.float32,
    decay: float = 0.5,
    temperature: float = 5.0,
    amp: float = 1.0,
    use_param_gen: bool = True,
) -> List[dict]:
    """Sweep over T and seeds."""
    results = []
    for T in T_list:
        print(f"\nT = {T:4d}  ", end="", flush=True)
        for seed in seeds:
            r = compare_gradients_single(
                B, T, D, seed=seed,
                decay=decay, temperature=temperature, amp=amp,
                tol=tol, max_iter=max_iter,
                device=device, dtype=dtype,
                use_param_gen=use_param_gen,
            )
            results.append(r)
            mcos = min(r[f'{g}_cos_sim'] for g in GRAD_GROUPS if f'{g}_cos_sim' in r)
            dt_norm = r.get('delta_tau_norm_gs', -1) if use_param_gen else -1
            print(f"s{seed}: fwd={r['fwd_err']:.1e} min_cos={mcos:.6f} |dt|={dt_norm:.2e}  ",
                  end="", flush=True)
        print()
    return results




GRAD_GROUPS = ['input', 'log_dt', 'v_rest', 'v_th', 'base_tau', 'base_R', 'delta_tau', 'delta_R']

def make_latex_table(results: List[dict], *, caption: str = "", label: str = "") -> str:
    """
    Build a LaTeX table from gradient comparison results.

    For each T, aggregates ALL gradient groups and ALL seeds:
      - Max relative error  = max over groups & seeds of rel_mean
      - Max absolute error   = max over groups & seeds of abs_mean
      - Min cosine similarity = min over groups & seeds of cos_sim
    """
    by_T = defaultdict(list)
    for r in results:
        by_T[r['T']].append(r)

    T_sorted = sorted(by_T.keys())

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"  \centering")
    if caption:
        lines.append(r"  \caption{" + caption + "}")
    if label:
        lines.append(r"  \label{" + label + "}")
    lines.append(r"  \begin{tabular}{r r r r}")
    lines.append(r"    \toprule")
    lines.append(r"    \(T\) & Max relative error & Max absolute error & Min cosine similarity \\")
    lines.append(r"    \midrule")

    for T in T_sorted:
        runs = by_T[T]
        max_rel = max(r[f'{g}_rel_mean'] for r in runs for g in GRAD_GROUPS if f'{g}_rel_mean' in r)
        max_abs = max(r[f'{g}_abs_mean'] for r in runs for g in GRAD_GROUPS if f'{g}_abs_mean' in r)
        min_cos = min(r[f'{g}_cos_sim'] for r in runs for g in GRAD_GROUPS if f'{g}_cos_sim' in r)
        lines.append(
            f"    {T:5d} & {max_rel:17.6e} & {max_abs:17.6e} & {min_cos:20.12f} \\\\"
        )

    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def make_plain_table(results: List[dict]) -> str:
    """Plain-text table for console output."""
    by_T = defaultdict(list)
    for r in results:
        by_T[r['T']].append(r)

    T_sorted = sorted(by_T.keys())
    hdr = f"{'T':>5s}  {'Max rel err':>14s}  {'Max abs err':>14s}  {'Min cos sim':>14s}"
    sep = "-" * len(hdr)
    lines = [hdr, sep]

    for T in T_sorted:
        runs = by_T[T]
        max_rel = max(r[f'{g}_rel_mean'] for r in runs for g in GRAD_GROUPS if f'{g}_rel_mean' in r)
        max_abs = max(r[f'{g}_abs_mean'] for r in runs for g in GRAD_GROUPS if f'{g}_abs_mean' in r)
        min_cos = min(r[f'{g}_cos_sim'] for r in runs for g in GRAD_GROUPS if f'{g}_cos_sim' in r)
        lines.append(f"{T:5d}  {max_rel:14.6e}  {max_abs:14.6e}  {min_cos:14.12f}")

    return "\n".join(lines)


def save_results(results, save_dir=DEFAULT_SAVE_DIR, tag=""):
    raw_dir = os.path.join(save_dir, tag, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    with open(os.path.join(raw_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)

    tbl = make_plain_table(results)
    with open(os.path.join(raw_dir, "table.txt"), "w") as f:
        f.write(tbl + "\n")

    tex = make_latex_table(results,
                           caption="Gradient verification: parallel adjoint vs serial BPTT.",
                           label="tab:grad_verify")
    with open(os.path.join(raw_dir, "table.tex"), "w") as f:
        f.write(tex + "\n")

    print(f"\nSaved {len(results)} runs → {raw_dir}")
    print(f"\n{tbl}\n")



if __name__ == "__main__":
    import argparse
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    parser = argparse.ArgumentParser(description="Backward gradient verification")
    parser.add_argument("--B", type=int, default=8)
    parser.add_argument("--D", type=int, default=32)
    parser.add_argument("--T_min", type=int, default=32)
    parser.add_argument("--T_max", type=int, default=1024)
    parser.add_argument("--T_step", type=int, default=1)
    parser.add_argument("--n_seeds", type=int, default=5)
    parser.add_argument("--max_iter", type=int, default=0,
                        help="Fixed-point iterations (0 = no iteration, pure pass-through)")
    parser.add_argument("--no_param_gen", action="store_true",
                        help="Disable param_gen in gradient comparison")
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--decay", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=5.0)
    parser.add_argument("--amp", type=float, default=1.0)
    parser.add_argument("--save_dir", type=str, default=DEFAULT_SAVE_DIR)
    parser.add_argument("--tag", type=str, default="test")
    parser.add_argument("--dtype", type=str, default="float32",
                        choices=["float32", "float64"],
                        help="Floating-point precision")
    args = parser.parse_args()

    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    T_list = []
    t = args.T_min
    while t <= args.T_max:
        T_list.append(t)
        t = t * 2 if args.T_step <= 1 else t * args.T_step
    T_list = sorted(set(T_list))
    seeds = list(range(args.n_seeds))

    print(f"Backward verification: B={args.B}, D={args.D}, T={T_list}, seeds={seeds}")
    print(f"decay={args.decay}, temperature={args.temperature}, amp={args.amp}")
    print(f"max_iter={args.max_iter} (0 = no iteration, pure pass-through)")

    results = sweep_backward(
        T_list=T_list, D=args.D, B=args.B, seeds=seeds,
        max_iter=args.max_iter, tol=args.tol,
        decay=args.decay, temperature=args.temperature, amp=args.amp,
        device="cuda", dtype=dtype,
        use_param_gen=not args.no_param_gen,
    )

    save_results(results, save_dir=args.save_dir, tag=args.tag)
    print("\nDone.")
