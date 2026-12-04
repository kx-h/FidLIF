"""Forward propagation experiment: parallel neuron vs serial baseline."""

import sys, os, math, json
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from collections import defaultdict
from typing import Optional, List, Dict, Tuple

# ── Path setup ──
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append("/gemini/code/")
sys.path.append("/gemini/code/AAAI27/")

from FidLIF.dynamics.NeuronAdapter import (
    InpdepFastLIFAdapter,
    SurrogateSigmoid,
    SurrogateSampling,
)
from FidLIF.utils.surrogate import spike_heaviside_with_sigmoid_grad

# Recording solver for parallel iteration history
sys.path.append("/gemini/code/AAAI27/FidLIFEXP/analysis/FidLIF")
from inpdep_fast_implicit_iter import InpdepFastImplicitSolver_Record

# ═══════════════════════════════════════════════════════
# colour / style (mirrors iter_times.py)
# ═══════════════════════════════════════════════════════
COLOR_INPDEP = "#d73027"
COLOR_FPT    = "#2166ac"
ALPHA_BAND   = 0.2
DEFAULT_SAVE_DIR = "/gemini/code/AAAI27/FidLIFEXP/analysis_output/para_forward"

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")


# ═══════════════════════════════════════════════════════
# 1.  InpdepFastLIF — Adapter subclass with recording solver
# ═══════════════════════════════════════════════════════

class InpdepFastLIFAdapter_Record(InpdepFastLIFAdapter):
    """
    Subclass of InpdepFastLIFAdapter that uses the recording solver.
    Returns (output, v_history, K) on forward() call.
    Mirrors iter_times.py pattern exactly.
    """

    def forward(self, x: torch.Tensor):
        packed, meta = self._pack(x)
        B2, T, D, _ = packed.shape
        I_3d = packed[..., 0]

        # Skin 1: generate params (static or input-dependent)
        if not self.input_dependent:
            tau = self.core.tau_min + (self.core.tau_max - self.core.tau_min) * torch.sigmoid(
                self.core.base_tau.view(1, 1, -1)
            )
            R = self.core.R_min + (self.core.R_max - self.core.R_min) * torch.sigmoid(
                self.core.base_R.view(1, 1, -1)
            )
            tau = tau.expand(B2, T, D).contiguous()
            R = R.expand(B2, T, D).contiguous()
        else:
            do_spatial_pool = self.spatial_pool and meta[3] is not None
            if do_spatial_pool:
                I_pooled, P = self._spatial_pool_seq(I_3d, meta)
                delta_tau, delta_R = self.param_gen(I_pooled)
                delta_tau = self._spatial_broadcast_seq(delta_tau, meta, P)
                delta_R = self._spatial_broadcast_seq(delta_R, meta, P)
            else:
                delta_tau, delta_R = self.param_gen(I_3d)
            tau, R = self.core.compute_params(delta_tau, delta_R)

        # Skin 2: recording solver
        bound = (self.core.state_lower_bound, self.core.state_upper_bound)
        states, x_history, K = InpdepFastImplicitSolver_Record.apply(
            packed, self.core, True, None, bound,
            tau, R, self.core.log_dt, self.core.v_rest, self.core.v_th,
        )
        v = states[..., 0]  # [B*, T, D]

        # Output spike with STE (same as parent)
        spk = spike_heaviside_with_sigmoid_grad(
            v=v,
            v_th=self.core.v_th,
            scale=float(self.core.temperature) if not self.temp_sche else float(self.final_temperature),
            use_surrogate=not self.output_spike_hard,
            grad_scale_ratio=self.grad_scale_ratio,
        )
        if self.is_sample:
            spk = SurrogateSampling.apply(spk)

        out = self._unpack(v if self.mem_output else spk, meta)
        return out, x_history, K


# ═══════════════════════════════════════════════════════
# 2.  FPT_iter — exact copy from iter_times.py (official FPT paper implementation)
# ═══════════════════════════════════════════════════════

class FPT_iter(nn.Module):
    """
    FPT with iterative refinement UNTIL CONVERGENCE.
    Exact copy from iter_times.py — matches official FPT paper code.

    Returns:
        spike:     [B, T, D]  final output spike (after SurrogateSampling)
        h_history: [K, T, B*D]  h_seq at each iteration
        k:         int  number of iterations executed
    """

    def __init__(
        self,
        T: int,
        surrogate_function=None,
        device=None,
        tol: float = 1e-4,
        max_iter: int = 50,
        dtype: torch.dtype = torch.float32,
        decay: float = 0.5,
        temperature: float = 3.0,
    ):
        super().__init__()
        self.dtype = dtype
        self.T = T
        self.SurrogateSampling = SurrogateSampling.apply
        self.SurrogateSigmoid = SurrogateSigmoid.apply
        self.threshold = torch.tensor([1.0], device=device, dtype=dtype)
        self.max_iter_val = max_iter
        self.lam = torch.tensor([decay], device=device, dtype=dtype)
        self.device = device
        # alpha * 3 = temperature  →  alpha = temperature / 3
        self.alpha = torch.tensor([temperature / 3.0], device=device, dtype=dtype)

        self.fc = nn.Linear(T, T, device=device, dtype=dtype)
        nn.init.constant_(self.fc.bias, -1)

        Lambda = self._generate_lambda_matrix()
        self.fc.weight.data = Lambda

        self.tol = tol

    def _generate_lambda_matrix(self):
        Lambda = torch.zeros((self.T, self.T), device=self.device, dtype=self.dtype)
        for i in range(self.T):
            for j in range(i + 1):
                Lambda[i, j] = self.lam ** (i - j)
        return Lambda

    def forward(self, x_seq: torch.Tensor):
        B, T_in, *feature_dims = x_seq.shape
        x_seq_t = x_seq.transpose(0, 1)
        x_flat = x_seq_t.flatten(1)

        # iter 1: initial guess (no spikes)
        h_seq = torch.addmm(
            self.fc.bias.unsqueeze(1),
            torch.tril(self.fc.weight),
            x_flat,
        )
        spike = self.SurrogateSigmoid(h_seq, self.alpha)
        h_history = [h_seq.clone()]
        k = 1

        for iter_k in range(2, self.max_iter_val + 1):
            h_new = torch.addmm(
                self.fc.bias.unsqueeze(1),
                torch.tril(self.fc.weight),
                x_flat - spike,
            ) + spike

            spike = self.SurrogateSigmoid(h_new, self.alpha * 3)

            diff_norm = torch.max(torch.abs(h_new - h_seq))
            curr_norm = torch.max(torch.abs(h_new))
            rel_diff = diff_norm / (curr_norm + 1e-6)

            h_history.append(h_new.clone())
            h_seq = h_new
            k = iter_k

            if rel_diff < self.tol:
                break

        spike_out = spike.view(x_seq_t.shape).transpose(0, 1)
        spike_out = self.SurrogateSampling(spike_out)
        return spike_out, torch.stack(h_history), k


# ═══════════════════════════════════════════════════════
# 3.  Serial baselines (ground truth)
# ═══════════════════════════════════════════════════════

@torch.no_grad()
def inpdep_serial_baseline(
    adapter: InpdepFastLIFAdapter,
    x: torch.Tensor,  # [B, T, D]  or [B, T, D, 1]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Run InpdepFastLIFAdapter in serial mode as ground truth.

    Returns:
      v_serial:    [B, T, D]  membrane potential (mem_output=True)
      spk_serial:  [B, T, D]  output spike (output_spike_hard=True)
    """
    if x.dim() == 3:
        x = x.unsqueeze(-1)  # → [B, T, D, 1]

    # Get membrane potential
    adapter.force_step_hard = True
    adapter.mem_output = True
    v = adapter(x).squeeze(-1)  # ensure [B,T,D]

    # Get output spike
    adapter.mem_output = False
    spk = adapter(x).squeeze(-1)

    # Reset for parallel mode
    adapter.force_step_hard = False
    return v, spk


@torch.no_grad()
def fpt_serial_baseline(
    fpt: FPT_iter,
    x_seq: torch.Tensor,  # [B, T, D]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Causal serial FPT — mathematically identical to the fixed-point equation
    h = bias + Lambda(x - s) + s, solved causally in one pass.

    Per-timestep:
      y_t = lambda*y_{t-1} + (x_t - s_t)     decayed sum of net input
      h_t = bias[t] + lambda*y_{t-1} + x_t   membrane potential
      s_t = sigma(alpha*3 * h_t)              surrogate spike (same temp as FPT_iter)
        
        * Here, the bias plays the role of the threshold
    Returns:
      h_seq:   [B, T, D]  membrane potential trajectory
      s_seq:   [B, T, D]  soft spike trajectory
    """
    B, T_in, D = x_seq.shape
    assert T_in == fpt.T

    lam = fpt.lam.to(device=x_seq.device, dtype=x_seq.dtype)
    bias = fpt.fc.bias.to(device=x_seq.device, dtype=x_seq.dtype)
    alpha_val = float(fpt.alpha) * 3.0  # same as FPT_iter (iter >= 2)

    y = torch.zeros(B, D, device=x_seq.device, dtype=x_seq.dtype)
    h_list, s_list = [], []

    for t in range(T_in):
        h_t = lam * y + x_seq[:, t, :] + bias[t]
        s_t = SurrogateSigmoid.apply(h_t, alpha_val)

        h_list.append(h_t)
        s_list.append(s_t)

        y = lam * y + (x_seq[:, t, :] - s_t)

    h_seq = torch.stack(h_list, dim=1)
    s_seq = torch.stack(s_list, dim=1)
    return h_seq, s_seq


@torch.no_grad()
def inpdep_hard_serial_baseline(
    adapter: InpdepFastLIFAdapter,
    x: torch.Tensor,  # [B, T, D]  or [B, T, D, 1]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Run InpdepFastLIFAdapter in serial mode with HARD heaviside physics.
    This is the TRUE causal LIF — no surrogate, strict hard reset.

    Uses step_out_spike_hard=True → use_surrogate=False in physics step.
    Returns v [B,T,D] and spk [B,T,D].
    """
    if x.dim() == 3:
        x = x.unsqueeze(-1)

    adapter.force_step_hard = True
    adapter.step_out_spike_hard = True   # hard spike in physics
    adapter.mem_output = True
    v = adapter(x).squeeze(-1)

    adapter.mem_output = False
    spk = adapter(x).squeeze(-1)

    # Restore soft for parallel
    adapter.force_step_hard = False
    adapter.step_out_spike_hard = False
    return v, spk


@torch.no_grad()
def fpt_hard_serial_baseline(
    fpt: FPT_iter,
    x_seq: torch.Tensor,  # [B, T, D]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Causal serial FPT with HARD heaviside — TRUE causal solution.
    Spike = H(h >= 0) instead of sigma.  Same as 'forward_step_hard' in FPT paper.
    Returns h_seq [B,T,D] and s_seq [B,T,D].
    """
    B, T_in, D = x_seq.shape
    assert T_in == fpt.T

    lam = fpt.lam.to(device=x_seq.device, dtype=x_seq.dtype)
    bias = fpt.fc.bias.to(device=x_seq.device, dtype=x_seq.dtype)

    y = torch.zeros(B, D, device=x_seq.device, dtype=x_seq.dtype)
    h_list, s_list = [], []

    for t in range(T_in):
        h_t = lam * y + x_seq[:, t, :] + bias[t]
        s_t = (h_t >= 0).to(h_t.dtype)  # HARD heaviside

        h_list.append(h_t)
        s_list.append(s_t)

        y = lam * y + (x_seq[:, t, :] - s_t)

    h_seq = torch.stack(h_list, dim=1)
    s_seq = torch.stack(s_list, dim=1)
    return h_seq, s_seq


# ═══════════════════════════════════════════════════════
# 4.  Data generation
# ═══════════════════════════════════════════════════════

def generate_inputs(
    B: int, T: int, D: int, *,
    seed: int = 42,
    amp: float = 0.8,
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
    structured: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns (x_fpt [B,T,D], x_inpdep [B,T,D])."""
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)

    if structured:
        import math as _math
        t = torch.linspace(0, 4 * _math.pi, T, device=device, dtype=dtype).view(1, T, 1)
        freq = 1.0 + 0.5 * torch.randn(B, 1, D, generator=g, dtype=dtype).to(device)
        phase = torch.rand(B, 1, D, generator=g, dtype=dtype).to(device) * 2 * _math.pi
        sinusoid = torch.sin(freq * t + phase)
        rw = torch.randn(B, T, D, generator=g, dtype=dtype).to(device).cumsum(dim=1) * 0.3
        noise = torch.randn(B, T, D, generator=g, dtype=dtype).to(device) * 0.5
        x = (sinusoid * 0.6 + rw + noise) * amp
        x = x + 0.1 * torch.randn(B, T, D, generator=g, dtype=dtype).to(device)
    else:
        x = amp * torch.randn(B, T, D, generator=g, dtype=dtype).to(device=device)

    return x.contiguous(), x.contiguous()


# ═══════════════════════════════════════════════════════
# 5.  Metrics
# ═══════════════════════════════════════════════════════

def compute_rel_error(tensor: torch.Tensor, baseline: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return (tensor - baseline).abs() / (baseline.abs() + eps)

def compute_abs_error(tensor: torch.Tensor, baseline: torch.Tensor) -> torch.Tensor:
    return (tensor - baseline).abs()

def spike_mismatch_rate(spk_parallel: torch.Tensor, spk_serial: torch.Tensor) -> float:
    """Fraction of positions where parallel spike != serial spike.
    Both inputs are hard (0/1) spikes of shape [B, T, D].
    Uses element-wise comparison and mean over all (B,T,D) positions."""
    return float((spk_parallel != spk_serial).float().mean().item())

def spike_rate(spk: torch.Tensor) -> float:
    return float(spk.mean().item())


# ═══════════════════════════════════════════════════════
# 6.  Single run per model
# ═══════════════════════════════════════════════════════

@torch.no_grad()
def run_inpdep(
    adapter_rec: InpdepFastLIFAdapter_Record,
    adapter_serial: InpdepFastLIFAdapter,
    x: torch.Tensor,  # [B, T, D]
) -> dict:
    """Run InpdepFastLIF serial baseline + parallel recording."""
    B, T, D = x.shape
    x4 = x.unsqueeze(-1)  # [B, T, D, 1]

    # ── Serial baseline ──
    v_serial, spk_serial = inpdep_serial_baseline(adapter_serial, x)

    # ── Hard serial baseline (true causal, hard spikes) ──
    v_hard, spk_hard = inpdep_hard_serial_baseline(adapter_serial, x)

    # ── Parallel recording ──
    _, v_history, K = adapter_rec(x4)
    # v_history: [K, B, T, D]

    K_actual = v_history.shape[0]

    # vs soft serial
    rel_mean, rel_max = [], []
    abs_mean, abs_max = [], []
    mismatch_rates = []
    spike_rates_par = []

    # vs hard serial
    rel_mean_hard, rel_max_hard = [], []
    abs_mean_hard, abs_max_hard = [], []
    mismatch_rates_hard = []

    for k in range(K_actual):
        vk = v_history[k]  # [B, T, D]
        spk_k = (vk >= adapter_rec.core.v_th).to(vk.dtype)

        # ── vs soft serial ──
        rel_k = compute_rel_error(vk, v_serial)
        abs_k = compute_abs_error(vk, v_serial)
        rel_mean.append(float(rel_k.mean().item()))
        rel_max.append(float(rel_k.max().item()))
        abs_mean.append(float(abs_k.mean().item()))
        abs_max.append(float(abs_k.max().item()))
        mismatch_rates.append(spike_mismatch_rate(spk_k, spk_serial))
        spike_rates_par.append(spike_rate(spk_k))

        # ── vs hard serial ──
        rel_k_h = compute_rel_error(vk, v_hard)
        abs_k_h = compute_abs_error(vk, v_hard)
        rel_mean_hard.append(float(rel_k_h.mean().item()))
        rel_max_hard.append(float(rel_k_h.max().item()))
        abs_mean_hard.append(float(abs_k_h.mean().item()))
        abs_max_hard.append(float(abs_k_h.max().item()))
        mismatch_rates_hard.append(spike_mismatch_rate(spk_k, spk_hard))

    return {
        "K": K_actual,
        # vs soft serial
        "rel_mean": rel_mean, "rel_max": rel_max,
        "abs_mean": abs_mean, "abs_max": abs_max,
        "mismatch": mismatch_rates,
        "spike_rate_serial": spike_rate(spk_serial),
        "spike_rate_par": spike_rates_par,
        # vs hard serial
        "rel_mean_hard": rel_mean_hard, "rel_max_hard": rel_max_hard,
        "abs_mean_hard": abs_mean_hard, "abs_max_hard": abs_max_hard,
        "mismatch_hard": mismatch_rates_hard,
        "spike_rate_serial_hard": spike_rate(spk_hard),
    }


@torch.no_grad()
def run_fpt(
    fpt: FPT_iter,
    x: torch.Tensor,  # [B, T, D]
) -> dict:
    """Run FPT serial baseline + parallel (FPT_iter)."""
    B, T, D = x.shape

    # ── Serial baseline (soft sigmoid) ──
    h_serial, s_serial = fpt_serial_baseline(fpt, x)
    spk_serial_hard = (h_serial >= 0).to(h_serial.dtype)

    # ── Hard serial baseline (true causal, hard heaviside) ──
    h_hard, s_hard = fpt_hard_serial_baseline(fpt, x)
    spk_hard_hard = (h_hard >= 0).to(h_hard.dtype)

    # ── Parallel (FPT_iter) ──
    _, h_history, K = fpt(x)
    # h_history: [K, T, B*D]

    K_actual = h_history.shape[0]

    # vs soft serial
    rel_mean, rel_max = [], []
    abs_mean, abs_max = [], []
    mismatch_rates = []
    spike_rates_par = []

    # vs hard serial
    rel_mean_hard, rel_max_hard = [], []
    abs_mean_hard, abs_max_hard = [], []
    mismatch_rates_hard = []

    for k in range(K_actual):
        hk = h_history[k]  # [T, B*D]
        hk_3d = hk.reshape(T, B, D).permute(1, 0, 2).contiguous()  # [B, T, D]
        spk_k_hard = (hk_3d >= 0).to(hk_3d.dtype)

        # ── vs soft serial ──
        rel_k = compute_rel_error(hk_3d, h_serial)
        abs_k = compute_abs_error(hk_3d, h_serial)
        rel_mean.append(float(rel_k.mean().item()))
        rel_max.append(float(rel_k.max().item()))
        abs_mean.append(float(abs_k.mean().item()))
        abs_max.append(float(abs_k.max().item()))
        mismatch_rates.append(spike_mismatch_rate(spk_k_hard, spk_serial_hard))
        spike_rates_par.append(spike_rate(spk_k_hard))

        # ── vs hard serial ──
        rel_k_h = compute_rel_error(hk_3d, h_hard)
        abs_k_h = compute_abs_error(hk_3d, h_hard)
        rel_mean_hard.append(float(rel_k_h.mean().item()))
        rel_max_hard.append(float(rel_k_h.max().item()))
        abs_mean_hard.append(float(abs_k_h.mean().item()))
        abs_max_hard.append(float(abs_k_h.max().item()))
        mismatch_rates_hard.append(spike_mismatch_rate(spk_k_hard, spk_hard_hard))

    return {
        "K": K_actual,
        # vs soft serial
        "rel_mean": rel_mean, "rel_max": rel_max,
        "abs_mean": abs_mean, "abs_max": abs_max,
        "mismatch": mismatch_rates,
        "spike_rate_serial": spike_rate(spk_serial_hard),
        "spike_rate_par": spike_rates_par,
        # vs hard serial
        "rel_mean_hard": rel_mean_hard, "rel_max_hard": rel_max_hard,
        "abs_mean_hard": abs_mean_hard, "abs_max_hard": abs_max_hard,
        "mismatch_hard": mismatch_rates_hard,
        "spike_rate_serial_hard": spike_rate(spk_hard_hard),
    }


# ═══════════════════════════════════════════════════════
# 7.  Model factory (aligned physics, mirrors iter_times.py)
# ═══════════════════════════════════════════════════════

def make_inpdep_models(
    D: int, *,
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
    max_iter: int = 50,
    tol: float = 1e-5,
    decay: float = 0.5,
    temperature: float = 3.0,
    seed: int = 42,
    input_dependent: bool = False,
) -> Tuple[InpdepFastLIFAdapter_Record, InpdepFastLIFAdapter]:
    tau_aligned = -1.0 / math.log(decay)

    torch.manual_seed(seed)
    adapter_rec = InpdepFastLIFAdapter_Record(
        dim=D, dt_init=1.0,
        temperature=temperature,
        tau=tau_aligned,
        temp_sche=False,
        is_sample=False,
        output_spike_hard=True,
        step_out_spike_hard=False,
        max_iter=max_iter,
        tol=tol,
        v_th_init=1.0,
        trainable_v_th=False,
        mem_output=True,              # return v for recording
        input_dependent=input_dependent,
        tau_min=tau_aligned, tau_max=tau_aligned,   # pin tau
        R_min=1.0, R_max=1.0,                        # pin R
        quasi_newton_ratio=1.0,
        grad_scale_ratio=1.0,
    ).to(device=device, dtype=dtype)
    adapter_rec.eval()

    torch.manual_seed(seed)
    adapter_serial = InpdepFastLIFAdapter(
        dim=D,
        dt_init=1.0,
        temperature=temperature,
        tau=tau_aligned,
        temp_sche=False,
        is_sample=False,
        output_spike_hard=True,
        step_out_spike_hard=False,
        max_iter=max_iter,
        tol=tol,
        v_th_init=1.0,
        trainable_v_th=False,
        mem_output=False,
        input_dependent=input_dependent,
        tau_min=tau_aligned, tau_max=tau_aligned,   # pin tau
        R_min=1.0, R_max=1.0,                        # pin R
        quasi_newton_ratio=1.0,
        grad_scale_ratio=1.0,
    ).to(device=device, dtype=dtype)
    adapter_serial.eval()

    return adapter_rec, adapter_serial


def make_fpt_model(
    T: int, *,
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
    max_iter: int = 50,
    tol: float = 1e-5,
    decay: float = 0.5,
    temperature: float = 3.0,
) -> FPT_iter:
    """Create FPT_iter.  temperature = alpha*3 in the FPT formulation."""
    fpt = FPT_iter(
        T=T, device=device, tol=tol, max_iter=max_iter,
        dtype=dtype, decay=decay, temperature=temperature,
    )
    fpt.to(device=device, dtype=dtype)
    fpt.eval()
    return fpt


# ═══════════════════════════════════════════════════════
# 8.  Sweep
# ═══════════════════════════════════════════════════════

def sweep(
    T_list: List[int],
    D: int, B: int,
    seeds: List[int], *,
    max_iter: int = 50,
    tol: float = 1e-5,
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
    decay: float = 0.5,
    inpdep_temperature: float = 3.0,
    fpt_temperature: float = 3.0,
    structured: bool = False,
    amp: float = 0.8,
    run_inpdep_flag: bool = True,
    run_fpt_flag: bool = True,
) -> Tuple[List[dict], List[dict]]:
    """Sweep over T."""
    inpdep_results, fpt_results = [], []

    for T in T_list:
        print(f"\nT = {T:4d}  ", end="", flush=True)

        if run_inpdep_flag:
            adapter_rec, adapter_serial = make_inpdep_models(
                D=D, device=device, dtype=dtype,
                max_iter=max_iter, tol=tol, decay=decay,
                temperature=inpdep_temperature, seed=42,
            )

        if run_fpt_flag:
            fpt = make_fpt_model(
                T=T, device=device, dtype=dtype,
                max_iter=max_iter, tol=tol, decay=decay,
                temperature=fpt_temperature,
            )

        for seed in seeds:
            x_fpt, x_inp = generate_inputs(
                B, T, D, seed=seed, amp=amp,
                device=device, dtype=dtype, structured=structured,
            )

            if run_inpdep_flag:
                r_inp = run_inpdep(adapter_rec, adapter_serial, x_inp)
                r_inp["T"] = T
                r_inp["seed"] = seed
                inpdep_results.append(r_inp)
                print(f"Inp(K={r_inp['K']}) ", end="", flush=True)

            if run_fpt_flag:
                r_fpt = run_fpt(fpt, x_fpt)
                r_fpt["T"] = T
                r_fpt["seed"] = seed
                fpt_results.append(r_fpt)
                print(f"FPT(K={r_fpt['K']}) ", end="", flush=True)

        print()

    return inpdep_results, fpt_results


# ═══════════════════════════════════════════════════════
# 9.  Plotting — unified, configurable, paper-ready
# ═══════════════════════════════════════════════════════

# ── Colour palette for T lines ──
T_COLORS = {
    32:  '#4c72b0',   # blue
    64:  '#dd8452',   # orange
    128: '#55a868',   # green
    256: '#c44e52',   # red
}
T_MARKERS = {
    32:  'o',
    64:  's',
    128: 'D',
    256: '^',
}
DEFAULT_T_PLOT = [32, 64, 128]
DEFAULT_K_MAX  = 6


def _set_paper_style(ax: plt.Axes, style: str = 'minimal') -> None:
    """
    Apply paper-appropriate style to axes.

    style:
      - 'full':    all spines, grid on
      - 'minimal': no top/right spines, light grid (default for standalone figures)
      - 'bare':    no spines, no ticks, no labels — for borderless panels
                   that will be assembled into multi-panel figures externally.
    """
    if style == 'bare':
        ax.set_frame_on(False)
        ax.tick_params(left=False, bottom=False,
                       labelleft=False, labelbottom=False)
        ax.set_xlabel('')
        ax.set_ylabel('')
        return

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, alpha=0.3)


def _prepare_metric_by_T(
    results: List[dict],
    metric: str,
    T_list: List[int],
    K_max: int,
) -> Dict[int, dict]:
    """
    Group per-seed metric arrays by T, truncate/pad to K_max.

    Returns  {T: {'means': array[K_max], 'stds': array[K_max],
                   'n_valid': array[K_max]}}
    or None for T with no data.
    NaN-padded entries are ignored by nanmean/nanstd, so lines
    naturally stop for T's whose runs have K < K_max.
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

        means   = np.nanmean(padded, axis=0)
        stds    = np.nanstd(padded, axis=0)
        n_valid = np.sum(~np.isnan(padded), axis=0)

        out[T] = {'means': means, 'stds': stds, 'n_valid': n_valid}
    return out


# ── Metric metadata (label, log-scale, y-axis label) ──
_METRIC_META = {
    'rel_mean':      ('Mean Rel. Membrane Error',  True),
    'rel_max':       ('Max Rel. Membrane Error',   True),
    'abs_mean':      ('Mean Abs. Membrane Error',  True),
    'abs_max':       ('Max Abs. Membrane Error',   True),
    'mismatch':      ('Spike Mismatch Rate',       False),
    'mismatch_hard': ('Spike Mismatch Rate (vs Hard)', False),
}


def plot_metric_vs_iter(
    results_groups: List[Tuple[List[dict], str, str]],
    metric: str,
    *,
    T_list: List[int] = None,
    K_max: int = DEFAULT_K_MAX,
    log_y: Optional[bool] = None,
    y_label: Optional[str] = None,
    x_label: str = 'Iteration $K$',
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (7, 4.5),
    paper_style: str = 'minimal',
    legend_kwargs: Optional[dict] = None,
    save_path: Optional[str] = None,
    dpi: int = 150,
    fmt: str = 'pdf',
    close_after_save: bool = True,
) -> plt.Figure:
    """
    Single unified plotting function for metric vs iteration.

    Produces a figure with one curve per T (from T_list) for EACH model
    in results_groups.  The same T uses the same colour across models,
    distinguished by line-style (solid / dashed) and marker.

    Parameters
    ----------
    results_groups : list of (results_list, model_label, color)
        Each tuple adds one model's curves to the figure.
        Pass a single tuple for single-model plots, two for comparison.
    metric : str
        Key into result dict, e.g. 'rel_mean', 'mismatch', 'mismatch_hard'.
    T_list : list of int
        Which T values to draw curves for.  Default [32, 64, 128].
    K_max : int
        Truncate x-axis to K = 1 … K_max.
    log_y : bool or None
        Use log₁₀ y-scale.  None → auto-decide from _METRIC_META.
    y_label, x_label, title : str or None
        Axis labels and title.  None → sensible defaults.
    paper_style : 'full', 'minimal', 'bare'
        Spine/tick/label style.
    legend_kwargs : dict or None
        Passed to ax.legend().  Default: frameon=True, fancybox=True.
    save_path, dpi, fmt : path, resolution, format for saving.
    close_after_save : close the figure after saving (avoids memory leak in loops).
    """
    if T_list is None:
        T_list = DEFAULT_T_PLOT

    # ── resolve y-axis scale ──
    if log_y is None:
        _, log_y = _METRIC_META.get(metric, (metric, True))

    # ── resolve y label ──
    if y_label is None:
        y_label_raw, _ = _METRIC_META.get(metric, (metric, True))
        y_label = f'log₁₀ {y_label_raw}' if log_y else y_label_raw

    # ── resolve legend defaults ──
    if legend_kwargs is None:
        legend_kwargs = dict(frameon=True, fancybox=True, fontsize=9)

    # ── build figure ──
    fig, ax = plt.subplots(figsize=figsize)

    # Line-style cycling for multiple models with same T
    line_styles = ['-', '--', '-.', ':']

    for gi, (results, model_label, model_color) in enumerate(results_groups):
        data_by_T = _prepare_metric_by_T(results, metric, T_list, K_max)
        ls = line_styles[gi % len(line_styles)]

        for ti, T in enumerate(T_list):
            d = data_by_T.get(T)
            if d is None:
                continue

            t_color = T_COLORS.get(T, f'C{ti}')
            t_marker = T_MARKERS.get(T, 'o')
            ks = np.arange(1, K_max + 1)

            # ── pre-transform for log scale ──
            means = d['means'].copy()
            stds  = d['stds'].copy()
            if log_y:
                floor = 1e-12
                means = np.maximum(means, floor)
                means = np.log10(means)
                # std in log-space ≈ std(original) / (original * ln(10))
                # for small variations this is fine as approximation;
                # for rigorous treatment we'd compute in log-space per-seed
                stds = stds / (np.maximum(d['means'], floor) * math.log(10))

            # Only plot points with at least 1 valid seed
            valid = d['n_valid'] > 0

            # ── label: include model name only if > 1 model ──
            if len(results_groups) > 1:
                lbl = f'{model_label} T={T}'
            else:
                lbl = f'T={T}'

            ax.plot(ks[valid], means[valid],
                    color=t_color, linestyle=ls,
                    marker=t_marker, markersize=4,
                    linewidth=1.5, label=lbl)
            ax.fill_between(ks[valid],
                            means[valid] - stds[valid],
                            means[valid] + stds[valid],
                            color=t_color, alpha=ALPHA_BAND, linewidth=0)

    # ── axis limits / ticks ──
    ax.set_xlim(0.5, K_max + 0.5)
    if not log_y:
        ax.set_ylim(bottom=-0.02)

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if title is not None:
        ax.set_title(title)

    # ── style ──
    _set_paper_style(ax, style=paper_style)
    if paper_style != 'bare' and len(results_groups) > 1:
        ax.legend(**legend_kwargs)
    elif paper_style != 'bare':
        # For single-model, legend still useful for T labels
        ax.legend(**legend_kwargs)

    fig.tight_layout()

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight', pad_inches=0.05)
        print(f'  Saved → {save_path}')

    if close_after_save:
        plt.close(fig)
    return fig


# ═══════════════════════════════════════════════════════
# Convenience: generate all paper figures (3 plots × 3 views)
# ═══════════════════════════════════════════════════════

def plot_all_paper(
    inpdep_results: List[dict],
    fpt_results: List[dict],
    *,
    save_dir: str = DEFAULT_SAVE_DIR,
    tag: str = '',
    fmt: str = 'pdf',
    T_list: List[int] = None,
    K_max: int = DEFAULT_K_MAX,
    paper_style: str = 'minimal',
    label_inpdep: str = 'InpdepFastLIF',
    label_fpt: str = 'FPT',
) -> dict:
    """
    Produce all paper figures: 3 plot types × 3 views = 9 figures.

    Plot types:
      1. membrane error vs K   (rel_mean, log scale)
      2. spike mismatch vs K   (soft serial baseline)
      3. spike mismatch vs K   (hard serial baseline)

    Views for each:
      A. InpdepFastLIF only
      B. FPT only
      C. Both on same figure

    Saves to {save_dir}/{tag}/figures/...
    """
    if T_list is None:
        T_list = DEFAULT_T_PLOT

    out_dir = os.path.join(save_dir, tag, 'figures')
    os.makedirs(out_dir, exist_ok=True)

    specs = [
        # (metric,       log_y,  y_label_override,               slug)
        ('rel_mean',      True,   None,                          'membrane_error'),
        ('mismatch',      False,  'Spike Mismatch Rate',         'spike_mismatch_soft'),
        ('mismatch_hard', False,  'Spike Mismatch Rate (vs Hard)', 'spike_mismatch_hard'),
    ]

    views = [
        # (results_groups,                                              suffix)
        ([(inpdep_results, label_inpdep, COLOR_INPDEP)],               '_inpdep'),
        ([(fpt_results,     label_fpt,     COLOR_FPT)],                 '_fpt'),
        ([(inpdep_results, label_inpdep, COLOR_INPDEP),
          (fpt_results,     label_fpt,     COLOR_FPT)],                 '_both'),
    ]

    saved = {}
    for metric, log_y, y_label_override, slug in specs:
        for groups, v_suffix in views:
            fname = f'{slug}{v_suffix}.{fmt}'
            sp = os.path.join(out_dir, fname)
            plot_metric_vs_iter(
                groups, metric,
                T_list=T_list, K_max=K_max,
                log_y=log_y, y_label=y_label_override,
                paper_style=paper_style,
                save_path=sp, fmt=fmt,
            )
            saved[f'{slug}{v_suffix}'] = sp

    print(f'All paper figures saved → {out_dir}')
    return saved


# ═══════════════════════════════════════════════════════
# Representative membrane potential trajectory plot
# ═══════════════════════════════════════════════════════

# ── Colour / label config (override via function args) ──
_TRAJ_COLORS = {
    'serial_soft':  '#333333',   # dark grey – ground truth
    'serial_hard':  '#999999',   # light grey – hard serial
    'parallel_k1':  '#d73027',   # red – ScanLIF K=1
    'parallel_k3':  '#2166ac',   # blue – ScanLIF K=3
    'threshold':    '#555555',
}
_TRAJ_LABELS = {
    'serial_soft':  'Serial (soft)',
    'serial_hard':  'Serial (hard)',
    'parallel_k1':  'ScanLIF K=1',
    'parallel_k3':  'ScanLIF K=3',
}
_TRAJ_LINEWIDTHS = {
    'serial_soft':  1.8,
    'serial_hard':  1.2,
    'parallel_k1':  1.8,
    'parallel_k3':  2.2,
}
_TRAJ_ALPHAS = {
    'serial_soft':  1.0,
    'serial_hard':  0.7,
    'parallel_k1':  1.0,
    'parallel_k3':  1.0,
}


def _select_representative_neuron(
    spk_serial: torch.Tensor,    # [B, T, D]  hard spikes
    *,
    target_rate: float = 0.15,
    rate_min: float = 0.03,
    rate_max: float = 0.50,
) -> Tuple[int, int]:
    """
    Select a (batch_idx, neuron_idx) whose serial spike rate is closest to
    ``target_rate`` within [rate_min, rate_max].  Falls back to the overall
    closest neuron if no neuron falls in the range.
    """
    rates = spk_serial.float().mean(dim=1)   # [B, D]
    B, D = rates.shape

    mask = (rates > rate_min) & (rates < rate_max)
    diff = (rates - target_rate).abs()

    if mask.any():
        diff[~mask] = float('inf')

    flat_idx = int(diff.argmin().item())
    return flat_idx // D, flat_idx % D


def generate_trajectory_figure(
    *,
    T: int = 32,
    D: int = 32,
    B: int = 8,                    # more batches → easier to find a good neuron
    seed: int = 0,
    device: str = 'cuda',
    dtype: torch.dtype = torch.float32,
    decay: float = 0.5,
    temperature: float = 5.0,
    amp: float = 1.0,
    tol: float = 1e-3,
    max_iter: int = 50,
    target_rate: float = 0.15,
    rate_min: float = 0.03,
    rate_max: float = 0.50,
    max_search_tries: int = 20,
    baseline: str = 'soft',       # 'soft' (sigmoid serial) or 'hard' (true LIF)
    # ── visual config ──
    colors: Optional[Dict[str, str]] = None,
    labels: Optional[Dict[str, str]] = None,
    linewidths: Optional[Dict[str, float]] = None,
    alphas: Optional[Dict[str, float]] = None,
    paper_style: str = 'minimal',
    figsize: Tuple[float, float] = (9, 4.5),
    h_ratio: float = 0.35,        # height fraction for raster panel
    dpi: int = 150,
    fmt: str = 'pdf',
    save_path: Optional[str] = None,
    title: Optional[str] = None,
    close_after_save: bool = True,
) -> plt.Figure:
    """
    Representative membrane-potential trajectory + spike raster.

    Searches across up to ``max_search_tries`` random seeds for a neuron
    whose serial spike rate falls in [rate_min, rate_max], then produces a
    two-panel figure:

    * **Top panel**: membrane potential vs time step.
      Lines: baseline (dashed), parallel K=1 (solid), parallel K=3 (solid).
      Threshold dashed.
    * **Bottom panel**: spike raster (same three rows).

    Parameters
    ----------
    T, D, B : model and input dimensions.
    seed : starting random seed (incremented until a good neuron is found).
    decay, temperature, amp, tol, max_iter : physics hyper-parameters.
    target_rate, rate_min, rate_max : desired serial spike rate range.
    max_search_tries : max random seeds to try before giving up.
    baseline : 'soft' — compare against sigmoid serial baseline;
               'hard' — compare against true hard-reset LIF serial.
    colors, labels, linewidths, alphas : override default style dicts.
    h_ratio : height fraction for the raster panel (0 < h_ratio < 1).
    """
    if colors is None:
        colors = _TRAJ_COLORS
    if labels is None:
        labels = _TRAJ_LABELS
    if linewidths is None:
        linewidths = _TRAJ_LINEWIDTHS
    if alphas is None:
        alphas = _TRAJ_ALPHAS

    # ── 1) Search for a good neuron ──
    found = False
    for attempt in range(max_search_tries):
        s = seed + attempt

        # Create adapters (recording + serial) — shared params
        adapter_rec, adapter_serial = make_inpdep_models(
            D=D, device=device, dtype=dtype,
            max_iter=max_iter, tol=tol, decay=decay,
            temperature=temperature, seed=s,
        )

        # Generate input
        _, x_inp = generate_inputs(
            B, T, D, seed=s, amp=amp, device=device, dtype=dtype,
        )

        # Serial hard baseline (for rate check)
        _, spk_hard = inpdep_hard_serial_baseline(adapter_serial, x_inp)
        rates = spk_hard.float().mean(dim=1)  # [B, D]

        # Check if any neuron is in range
        mask = (rates > rate_min) & (rates < rate_max)
        if mask.any():
            b_idx, d_idx = _select_representative_neuron(
                spk_hard, target_rate=target_rate,
                rate_min=rate_min, rate_max=rate_max,
            )
            actual_rate = float(rates[b_idx, d_idx])
            found = True
            print(f'  Trajectory: seed={s}, neuron (b={b_idx}, d={d_idx}), '
                  f'rate={actual_rate:.3f}')
            break
        else:
            rate_min_actual = float(rates.min())
            rate_max_actual = float(rates.max())
            print(f'  Trajectory search attempt {attempt+1}: seed={s}, '
                  f'rate range [{rate_min_actual:.3f}, {rate_max_actual:.3f}] '
                  f'— no neuron in [{rate_min}, {rate_max}]')

    if not found:
        # Fallback: use last attempt, pick closest to target_rate
        b_idx, d_idx = _select_representative_neuron(
            spk_hard, target_rate=target_rate,
            rate_min=0.0, rate_max=1.0,  # accept any
        )
        actual_rate = float(rates[b_idx, d_idx])
        print(f'  Trajectory fallback: seed={s}, neuron (b={b_idx}, d={d_idx}), '
              f'rate={actual_rate:.3f}')

    # ── 2) Full recording pass ──
    with torch.no_grad():
        x4 = x_inp.unsqueeze(-1)  # [B, T, D, 1]

        # Serial soft
        v_soft, spk_soft = inpdep_serial_baseline(adapter_serial, x_inp)
        # Serial hard (true causal LIF)
        v_hard, spk_hard = inpdep_hard_serial_baseline(adapter_serial, x_inp)
        # Parallel recording
        _, v_history, K_actual = adapter_rec(x4)
        # v_history: [K, B, T, D]

        v_th = float(adapter_rec.core.v_th[d_idx])

        # ── choose baseline ──
        if baseline == 'hard':
            v_baseline = v_hard
            spk_baseline = spk_hard
        else:
            v_baseline = v_soft
            spk_baseline = spk_soft

        # ── extract chosen neuron ──
        v_base_n = v_baseline[b_idx, :, d_idx].cpu().numpy()       # [T]
        v_k1     = v_history[0, b_idx, :, d_idx].cpu().numpy()     # K=1
        k3_idx = min(2, K_actual - 1)
        v_k3     = v_history[k3_idx, b_idx, :, d_idx].cpu().numpy()

        spk_base_n = spk_baseline[b_idx, :, d_idx].cpu().numpy()
        spk_k1_raw = (v_history[0, b_idx, :, d_idx] >= v_th).float().cpu().numpy()
        spk_k3_raw = (v_history[k3_idx, b_idx, :, d_idx] >= v_th).float().cpu().numpy()

    T_actual = v_base_n.shape[0]
    t = np.arange(T_actual)

    # ── 3) Build figure ──
    fig_height = figsize[1]
    raster_height = fig_height * h_ratio
    mem_height = fig_height - raster_height

    fig = plt.figure(figsize=(figsize[0], fig_height))
    gs = fig.add_gridspec(2, 1, height_ratios=[mem_height, raster_height],
                          hspace=0.08)

    ax_mem = fig.add_subplot(gs[0])
    ax_rast = fig.add_subplot(gs[1], sharex=ax_mem)

    # ── resolve baseline label ──
    base_label = labels['serial_soft'] if baseline == 'soft' else 'Real LIF (hard)'
    base_color = colors['serial_soft'] if baseline == 'soft' else colors['serial_hard']
    base_lw = linewidths['serial_soft']
    base_alpha = alphas['serial_soft']

    # ── 3a) Membrane panel ──
    # Draw order: K=1 → K=3 → baseline (dashed, on top so visible through gaps)
    ax_mem.plot(t, v_k1, color=colors['parallel_k1'],
                linewidth=linewidths['parallel_k1'],
                alpha=alphas['parallel_k1'],
                linestyle='-', zorder=3,
                label=labels['parallel_k1'])
    ax_mem.plot(t, v_k3, color=colors['parallel_k3'],
                linewidth=linewidths['parallel_k3'],
                alpha=alphas['parallel_k3'],
                linestyle='-', zorder=4,
                label=labels['parallel_k3'])
    ax_mem.plot(t, v_base_n, color=base_color,
                linewidth=base_lw + 0.6,
                alpha=base_alpha,
                linestyle='--', zorder=5,
                label=base_label)

    ax_mem.axhline(y=v_th, color=colors['threshold'], linestyle=':',
                   linewidth=1.2, alpha=0.7, zorder=2,
                   label=f'Threshold ({v_th:.1f})')

    ax_mem.set_ylabel('Membrane potential')
    if title is not None:
        ax_mem.set_title(title)

    # ── 3b) Raster panel (K=1, K=3, baseline) ──
    if baseline == 'hard':
        raster_labels_list = [f'Parallel\nK=1', f'Parallel\nK=3', 'Real LIF\n(hard)']
        spike_data = [spk_k1_raw, spk_k3_raw, spk_base_n]
        raster_colors_list = [colors['parallel_k1'], colors['parallel_k3'], base_color]
    else:
        raster_labels_list = [f'Parallel\nK=1', f'Parallel\nK=3', 'Serial\n(soft)']
        spike_data = [spk_k1_raw, spk_k3_raw, spk_base_n]
        raster_colors_list = [colors['parallel_k1'], colors['parallel_k3'], base_color]

    for row, (spikes, rlabel, rcolor) in enumerate(
        zip(spike_data, raster_labels_list, raster_colors_list)
    ):
        spike_times = np.where(spikes > 0.5)[0]
        ax_rast.eventplot(
            spike_times, lineoffsets=row + 0.5,
            colors=rcolor, linewidths=1.5,
        )

    ax_rast.set_yticks([0.5, 1.5, 2.5])
    ax_rast.set_yticklabels(raster_labels_list, fontsize=8)
    ax_rast.set_ylim(0, 3)
    ax_rast.set_xlabel('Time step')
    ax_rast.set_ylabel('')

    # ── 3c) Style ──
    _set_paper_style(ax_mem, style=paper_style)
    _set_paper_style(ax_rast, style=paper_style)

    # Restore y-axis elements that _set_paper_style may have hidden (for bare)
    if paper_style == 'bare':
        for ax_obj in (ax_mem, ax_rast):
            ax_obj.tick_params(left=True, labelleft=True)
            ax_obj.set_frame_on(True)
            for sp in ['top', 'right']:
                ax_obj.spines[sp].set_visible(False)

    # Legend: place outside plot area to avoid overlapping data
    ax_mem.legend(frameon=True, fancybox=True, fontsize=8,
                  loc='upper left', bbox_to_anchor=(1.01, 1.0),
                  borderaxespad=0)
    # Hide x-label on mem panel, keep on raster
    ax_mem.set_xlabel('')
    plt.setp(ax_mem.get_xticklabels(), visible=False)

    # ── 4) Save ──
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight', pad_inches=0.05)
        print(f'  Saved → {save_path}')

    if close_after_save:
        plt.close(fig)
    return fig


# ═══════════════════════════════════════════════════════
# Backward-compatible wrapper (replaces old plot_all)
# ═══════════════════════════════════════════════════════

def plot_all(
    inpdep_results, fpt_results, *,
    save_dir=DEFAULT_SAVE_DIR, tag='', fmt='pdf',
    k_fixed=3,  # kept for API compat, unused in new plots
) -> dict:
    """Backward-compatible entry point — delegates to plot_all_paper."""
    return plot_all_paper(
        inpdep_results, fpt_results,
        save_dir=save_dir, tag=tag, fmt=fmt,
    )

def save_results(inpdep_results, fpt_results, save_dir=DEFAULT_SAVE_DIR, tag=""):
    """
    Save raw results in multiple formats for paper submission:
      - results.json:  per-run metadata + per-iteration metrics (human-readable)
      - results.csv:   flat table, one row per (model, T, seed) with metrics
      - *.npy:         per-run per-iteration arrays for custom analysis
    """
    raw_dir = os.path.join(save_dir, tag, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    # ── 1. JSON (full dicts, no tensors) ──
    for name, results in [("inpdep", inpdep_results), ("fpt", fpt_results)]:
        clean = [{k: v for k, v in r.items() if not isinstance(v, torch.Tensor)}
                 for r in results]
        with open(os.path.join(raw_dir, f"{name}_results.json"), "w") as f:
            json.dump(clean, f, indent=2, default=str)

    # ── 2. CSV (flat table, one row per run) ──
    _save_csv(inpdep_results, fpt_results, raw_dir)

    # ── 3. NPY (per-run per-iteration arrays) ──
    _save_npy(inpdep_results, fpt_results, raw_dir)

    print(f"Saved results → {raw_dir}")
    return raw_dir


def _save_csv(inpdep_results, fpt_results, raw_dir):
    """Save a flat CSV with per-iteration metrics as semicolon-separated strings."""
    import csv

    for name, results in [("inpdep", inpdep_results), ("fpt", fpt_results)]:
        if not results:
            continue
        csv_path = os.path.join(raw_dir, f"{name}_results.csv")
        metric_keys = ["rel_mean", "rel_max", "abs_mean", "abs_max",
                       "mismatch", "spike_rate_par"]
        hard_keys   = ["rel_mean_hard", "rel_max_hard", "abs_mean_hard",
                       "abs_max_hard", "mismatch_hard"]
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["T", "seed", "K", "spike_rate_serial", "spike_rate_serial_hard"]
                + [f"{k}_per_iter" for k in metric_keys]
                + [f"{k}_per_iter" for k in hard_keys]
            )
            for r in results:
                row = [r["T"], r["seed"], r["K"],
                       r.get("spike_rate_serial", ""),
                       r.get("spike_rate_serial_hard", "")]
                for k in metric_keys:
                    vals = r.get(k, [])
                    row.append(";".join(f"{v:.8e}" for v in vals) if vals else "")
                for k in hard_keys:
                    vals = r.get(k, [])
                    row.append(";".join(f"{v:.8e}" for v in vals) if vals else "")
                writer.writerow(row)
        print(f"  CSV → {csv_path}")


def _save_npy(inpdep_results, fpt_results, raw_dir):
    """Save per-run per-iteration arrays as .npy for programmatic analysis."""
    npy_dir = os.path.join(raw_dir, "npy")
    os.makedirs(npy_dir, exist_ok=True)

    for name, results in [("inpdep", inpdep_results), ("fpt", fpt_results)]:
        for i, r in enumerate(results):
            T, seed = r["T"], r["seed"]
            prefix = f"{name}_T{T}_seed{seed}"
            metric_keys = ["rel_mean", "rel_max", "abs_mean", "abs_max",
                           "mismatch", "spike_rate_par",
                           "rel_mean_hard", "rel_max_hard", "abs_mean_hard",
                           "abs_max_hard", "mismatch_hard"]
            for k in metric_keys:
                vals = r.get(k, [])
                if vals:
                    np.save(os.path.join(npy_dir, f"{prefix}_{k}.npy"),
                            np.array(vals, dtype=np.float64))
        print(f"  NPY ({len(results)} runs) → {npy_dir}")


# ═══════════════════════════════════════════════════════
# 10.  Main
# ═══════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--B", type=int, default=1)
    parser.add_argument("--D", type=int, default=32)
    parser.add_argument("--T_min", type=int, default=32)
    parser.add_argument("--T_max", type=int, default=128)
    parser.add_argument("--T_step", type=int, default=1)
    parser.add_argument("--n_seeds", type=int, default=5)
    parser.add_argument("--max_iter", type=int, default=50)
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--decay", type=float, default=0.5, help="Decay factor lambda")
    parser.add_argument("--inpdep_temperature", type=float, default=5.0,
                        help="Inpdep sigmoid sharpness k in sigma(k*(v-v_th))")
    parser.add_argument("--fpt_temperature", type=float, default=5.0,
                        help="FPT sigmoid sharpness (alpha*3) in sigma(alpha*3 * h)")
    parser.add_argument("--amp", type=float, default=1.0, help="Input amplitude")
    parser.add_argument("--structured", action="store_true")
    parser.add_argument("--skip_inpdep", action="store_true")
    parser.add_argument("--skip_fpt", action="store_true")
    parser.add_argument("--save_dir", type=str, default=DEFAULT_SAVE_DIR)
    parser.add_argument("--tag", type=str, default="test")
    parser.add_argument("--fmt", type=str, default="pdf")
    parser.add_argument("--dtype", type=str, default="float32")
    parser.add_argument("--K_max", type=int, default=6,
                        help="Truncate x-axis to K=1..K_max")
    parser.add_argument("--paper_style", type=str, default="minimal",
                        choices=["full", "minimal", "bare"],
                        help="Figure style: full, minimal (default), bare (borderless)")
    parser.add_argument("--skip_trajectory", action="store_true",
                        help="Skip representative membrane-trajectory plot")
    parser.add_argument("--traj_target_rate", type=float, default=0.15,
                        help="Target spike rate for trajectory neuron selection")
    args = parser.parse_args()

    dtype = torch.float32 if args.dtype == "float32" else torch.float64

    T_list = []
    t = args.T_min
    while t <= args.T_max:
        T_list.append(t)
        t = t * 2 if args.T_step <= 1 else t * args.T_step
    if not T_list or T_list[-1] != args.T_max:
        T_list.append(args.T_max)
    T_list = sorted(set(T_list))

    seeds = list(range(args.n_seeds))

    print(f"Configuration: B={args.B}, D={args.D}, T={T_list}, seeds={seeds}")
    print(f"max_iter={args.max_iter}, tol={args.tol}, decay={args.decay}")
    print(f"inpdep_temp={args.inpdep_temperature}, fpt_temp={args.fpt_temperature}")

    inpdep_results, fpt_results = sweep(
        T_list=T_list, D=args.D, B=args.B, seeds=seeds,
        max_iter=args.max_iter, tol=args.tol,
        decay=args.decay,
        inpdep_temperature=args.inpdep_temperature,
        fpt_temperature=args.fpt_temperature,
        structured=args.structured, amp=args.amp,
        device="cuda", dtype=dtype,
        run_inpdep_flag=not args.skip_inpdep,
        run_fpt_flag=not args.skip_fpt,
    )

    save_results(inpdep_results, fpt_results,
                 save_dir=args.save_dir, tag=args.tag)

    plot_all_paper(inpdep_results, fpt_results,
                   save_dir=args.save_dir, tag=args.tag, fmt=args.fmt,
                   K_max=args.K_max, paper_style=args.paper_style)

    if not args.skip_trajectory:
        print("\nGenerating representative membrane trajectory...")
        traj_dir = os.path.join(args.save_dir, args.tag, 'figures')
        os.makedirs(traj_dir, exist_ok=True)

        # ── Soft baseline: K=1, K=3 vs sigmoid serial (dashed) ──
        traj_soft_path = os.path.join(traj_dir, f'membrane_trajectory_soft.{args.fmt}')
        generate_trajectory_figure(
            T=32,
            D=args.D,
            B=8,
            decay=args.decay,
            temperature=args.inpdep_temperature,
            amp=args.amp,
            tol=args.tol,
            max_iter=args.max_iter,
            target_rate=args.traj_target_rate,
            baseline='soft',
            paper_style=args.paper_style,
            save_path=traj_soft_path,
            fmt=args.fmt,
        )

        # ── Hard baseline: K=1, K=3 vs real hard-reset LIF (dashed) ──
        traj_hard_path = os.path.join(traj_dir, f'membrane_trajectory_hard.{args.fmt}')
        generate_trajectory_figure(
            T=32,
            D=args.D,
            B=8,
            decay=args.decay,
            temperature=args.inpdep_temperature,
            amp=args.amp,
            tol=args.tol,
            max_iter=args.max_iter,
            target_rate=args.traj_target_rate,
            baseline='hard',
            paper_style=args.paper_style,
            save_path=traj_hard_path,
            fmt=args.fmt,
        )

    print("\nDone.")
