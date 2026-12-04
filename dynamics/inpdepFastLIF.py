"""InpdepFastLIF: FastLIF with input-dependent tau and R [B,T,D]."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from typing import Tuple, Optional, Dict

import sys
sys.path.append("/gemini/code/")
sys.path.append("/gemini/code/AAAI27")
from FidLIF.dynamics.base import BaseParallelNeuron
from FidLIF.utils.surrogate import spike_heaviside_with_sigmoid_grad

dtype = torch.float32


# Triton kernels: input-dependent tau, R from [B,T,D] buffers

@triton.jit
def _inpdep_lif_fused_A_b_kernel(
    v_prev_ptr, I_in_ptr,
    A_out_ptr, b_out_ptr,
    ext_tau_ptr,          # [B,T,D]  input-dependent tau
    ext_R_ptr,            # [B,T,D]  input-dependent R
    dt_ptr,               # [D]      static dt = exp(log_dt)
    v_rest_ptr, v_th_ptr, # [D]      static
    k, quasi_newton_ratio,
    USE_SURROGATE: tl.constexpr,
    stride_b, stride_t,
    B, T, D,
    BLOCK_BT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """
    Forward fixed-point iteration: A = dv_t/dv_{t-1}, b = v_t - A * v_{t-1}.

    Key difference from FastLIF: tau and R are per-(b,t,d), loaded via offs_2d
    (same addressing as v and I).
    """
    pid_bt = tl.program_id(0)
    pid_d  = tl.program_id(1)

    bt_start = pid_bt * BLOCK_BT
    bt_offs  = bt_start + tl.arange(0, BLOCK_BT)
    bt_mask  = bt_offs < B * T

    d_start  = pid_d * BLOCK_D
    d_offs   = d_start + tl.arange(0, BLOCK_D)
    d_mask   = d_offs < D

    b_idx = tl.minimum(bt_offs // T, B - 1)
    t_idx = tl.minimum(bt_offs % T, T - 1)

    # ── 2D mask (shared by v, I, tau, R) ──
    base_per_row = b_idx * stride_b + t_idx * stride_t
    offs_2d = base_per_row[:, None] + d_offs[None, :]
    mask_2d = bt_mask[:, None] & d_mask[None, :]

    # ── static params [D] ──
    dt     = tl.load(dt_ptr     + d_offs, mask=d_mask, other=1.0)
    v_rest = tl.load(v_rest_ptr + d_offs, mask=d_mask, other=0.0)
    v_th   = tl.load(v_th_ptr   + d_offs, mask=d_mask, other=0.0)

    # ── external params [B,T,D] — SAME addressing as v, I (simplified!) ──
    tau = tl.load(ext_tau_ptr + offs_2d, mask=mask_2d, other=1.0)
    R   = tl.load(ext_R_ptr   + offs_2d, mask=mask_2d, other=0.0)

    # rho = exp(-dt / tau)  [BLOCK_BT, BLOCK_D]
    rho = tl.exp(-dt[None, :] / tau)

    # ── load v and I ──
    v = tl.load(v_prev_ptr + offs_2d, mask=mask_2d, other=0.0)
    I = tl.load(I_in_ptr   + offs_2d, mask=mask_2d, other=0.0)

    # ── spike surrogate ──
    x    = v - v_th[None, :]
    soft = tl.sigmoid(k * x)
    ds   = k * soft * (1.0 - soft) * quasi_newton_ratio

    if USE_SURROGATE:
        s_val = soft
    else:
        s_val = tl.where(v >= v_th[None, :], 1.0, 0.0)

    # ── dynamics: v_next = rho * v_reset + (1 - rho) * v_inf ──
    v_reset = (1.0 - s_val) * v + s_val * v_rest[None, :]
    v_inf   = v_rest[None, :] + R * I                 # R is per-element!
    v_next  = v_reset * rho + v_inf * (1.0 - rho)

    # A = rho * (1 - s_val + (v_rest - v) * ds)
    # Clamp |A| < 1: the quasi-Newton term (v_rest-v)*ds can push |A|>1
    # when v_rest drifts negative and v is near threshold with ds large.
    # b = v_next - A*v_prev uses clamped A, so the linearisation is still
    # exact (the fixed point is unchanged), only the scan step-size changes.
    A_val = rho * (1.0 - s_val + (v_rest[None, :] - v) * ds)
    A_val = tl.clamp(A_val, -0.999, 0.999)
    tl.store(A_out_ptr + offs_2d, A_val, mask=mask_2d)

    # b = v_next - A * v_prev
    b_val = v_next - A_val * v
    tl.store(b_out_ptr + offs_2d, b_val, mask=mask_2d)


@triton.jit
def _inpdep_lif_fused_A_dI_kernel(
    v_prev_ptr,
    I_in_ptr,
    A_out_ptr,
    dI_out_ptr,
    ext_tau_ptr,
    ext_R_ptr,
    dt_ptr,
    v_rest_ptr,
    v_th_ptr,
    k,
    grad_scale_ratio,
    USE_SURROGATE: tl.constexpr,
    stride_b,
    stride_t,
    B, T, D,
    BLOCK_BT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """
    Compute A = dv_t / dv_{t-1}  and  dI = dv_t / dI_t.
    Both [B,T,D].  Used in backward pass to solve the adjoint.

    tau and R are per-element [B,T,D], loaded via offs_2d.
    """
    pid_bt = tl.program_id(0)
    pid_d  = tl.program_id(1)

    bt_start = pid_bt * BLOCK_BT
    bt_offs  = bt_start + tl.arange(0, BLOCK_BT)
    bt_mask  = bt_offs < B * T

    d_start  = pid_d * BLOCK_D
    d_offs   = d_start + tl.arange(0, BLOCK_D)
    d_mask   = d_offs < D

    b_idx = tl.minimum(bt_offs // T, B - 1)
    t_idx = tl.minimum(bt_offs % T, T - 1)

    base_per_row = b_idx * stride_b + t_idx * stride_t
    offs_2d = base_per_row[:, None] + d_offs[None, :]
    mask_2d = bt_mask[:, None] & d_mask[None, :]

    # ── static params [D] ──
    dt     = tl.load(dt_ptr     + d_offs, mask=d_mask, other=1.0)
    v_rest = tl.load(v_rest_ptr + d_offs, mask=d_mask, other=0.0)
    v_th   = tl.load(v_th_ptr   + d_offs, mask=d_mask, other=0.0)

    # ── external params [B,T,D] ──
    tau = tl.load(ext_tau_ptr + offs_2d, mask=mask_2d, other=1.0)
    R   = tl.load(ext_R_ptr   + offs_2d, mask=mask_2d, other=0.0)

    rho = tl.exp(-dt[None, :] / tau)   # [BLOCK_BT, BLOCK_D]

    # ── load v and I ──
    v = tl.load(v_prev_ptr + offs_2d, mask=mask_2d, other=0.0)
    I = tl.load(I_in_ptr   + offs_2d, mask=mask_2d, other=0.0)

    # ── spike surrogate ──
    x    = v - v_th[None, :]
    soft = tl.sigmoid(k * x)
    ds   = k * soft * (1.0 - soft) * grad_scale_ratio

    if USE_SURROGATE:
        s_val = soft
    else:
        s_val = tl.where(v >= v_th[None, :], 1.0, 0.0)

    # ── A = rho * (1 - s_val + (v_rest - v) * ds) ──
    # Clamp |A| < 1: matching forward kernel for consistent adjoint solve.
    A_val = rho * (1.0 - s_val + (v_rest[None, :] - v) * ds)
    A_val = tl.clamp(A_val, -0.999, 0.999)
    tl.store(A_out_ptr + offs_2d, A_val, mask=mask_2d)

    # ── dI = (1 - rho) * R  (R is per-element) ──
    dI_val = (1.0 - rho) * R
    tl.store(dI_out_ptr + offs_2d, dI_val, mask=mask_2d)


@triton.jit
def _inpdep_lif_fused_backward_kernel(
    # ── inputs [B,T,D] ──
    v_prev_ptr,
    I_in_ptr,
    y_ptr,                         # adjoint state from reverse scan

    # ── outputs ──
    # External param grads [B,T,D] — per-element, passed to autograd (NO sum)
    y_dtau_ptr,
    y_dR_ptr,
    # Static param partials [B,T,D] — to be summed to [D] after kernel
    y_dlog_dt_ptr,
    y_dv_rest_ptr,
    y_dv_th_ptr,

    # ── external params [B,T,D] ──
    ext_tau_ptr,
    ext_R_ptr,

    # ── static params [D] ──
    dt_ptr,
    v_rest_ptr,
    v_th_ptr,

    # ── scalars ──
    k,
    grad_scale_ratio,
    USE_SURROGATE: tl.constexpr,

    # ── strides ──
    stride_b,
    stride_t,

    # ── dims ──
    B, T, D,

    # ── tile ──
    BLOCK_BT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """
    Writes 5 partial-derivative × y outputs:
      y_dtau      [B,T,D]  → external, to autograd (per-element, not summed)
      y_dR        [B,T,D]  → external, to autograd (per-element, not summed)
      y_dlog_dt   [B,T,D]  → static, sum to [D]
      y_dv_rest   [B,T,D]  → static, sum to [D]
      y_dv_th     [B,T,D]  → static, sum to [D]

    All partial formulas are identical to FastLIF, just tau/R are per-element.
    """
    pid_bt = tl.program_id(0)
    pid_d  = tl.program_id(1)

    bt_start = pid_bt * BLOCK_BT
    bt_offs  = bt_start + tl.arange(0, BLOCK_BT)
    bt_mask  = bt_offs < B * T

    d_start  = pid_d * BLOCK_D
    d_offs   = d_start + tl.arange(0, BLOCK_D)
    d_mask   = d_offs < D

    b_idx = tl.minimum(bt_offs // T, B - 1)
    t_idx = tl.minimum(bt_offs % T, T - 1)

    base_per_row = b_idx * stride_b + t_idx * stride_t
    offs_2d = base_per_row[:, None] + d_offs[None, :]
    mask_2d = bt_mask[:, None] & d_mask[None, :]

    # ── static params [D] ──
    dt     = tl.load(dt_ptr     + d_offs, mask=d_mask, other=1.0)
    v_rest = tl.load(v_rest_ptr + d_offs, mask=d_mask, other=0.0)
    v_th   = tl.load(v_th_ptr   + d_offs, mask=d_mask, other=0.0)

    # ── external params [B,T,D] ──
    tau = tl.load(ext_tau_ptr + offs_2d, mask=mask_2d, other=1.0)
    R   = tl.load(ext_R_ptr   + offs_2d, mask=mask_2d, other=0.0)

    rho = tl.exp(-dt[None, :] / tau)   # [BLOCK_BT, BLOCK_D]

    # ── load data ──
    v = tl.load(v_prev_ptr + offs_2d, mask=mask_2d, other=0.0)
    I = tl.load(I_in_ptr   + offs_2d, mask=mask_2d, other=0.0)
    y = tl.load(y_ptr      + offs_2d, mask=mask_2d, other=0.0)

    # ── spike surrogate ──
    x    = v - v_th[None, :]
    soft = tl.sigmoid(k * x)
    ds   = k * soft * (1.0 - soft) * grad_scale_ratio

    if USE_SURROGATE:
        s_val = soft
    else:
        s_val = tl.where(v >= v_th[None, :], 1.0, 0.0)

    # ── intermediate quantities ──
    v_reset = (1.0 - s_val) * v + s_val * v_rest[None, :]
    v_inf   = v_rest[None, :] + R * I
    dv_drho = v_reset - v_inf                           # dv_next / drho

    # ── 5 partials × y ──

    # 1) dtau:  dv_drho * drho_dtau,  drho_dtau = rho * dt / tau²
    drho_dtau = rho * (dt[None, :] / (tau * tau))
    tl.store(y_dtau_ptr + offs_2d,
             y * dv_drho * drho_dtau, mask=mask_2d)

    # 2) dR:  (1 - rho) * I
    tl.store(y_dR_ptr + offs_2d,
             y * (1.0 - rho) * I, mask=mask_2d)

    # 3) dlog_dt:  dv_drho * drho_dlogdt,  drho_dlogdt = -rho * dt / tau
    drho_dlogdt = -rho * (dt[None, :] / tau)
    tl.store(y_dlog_dt_ptr + offs_2d,
             y * dv_drho * drho_dlogdt, mask=mask_2d)

    # 4) dv_rest:  rho * s_val + (1 - rho)
    tl.store(y_dv_rest_ptr + offs_2d,
             y * (rho * s_val + (1.0 - rho)), mask=mask_2d)

    # 5) dv_th:  rho * (v_rest - v) * (-ds)
    tl.store(y_dv_th_ptr + offs_2d,
             y * rho * (v_rest[None, :] - v) * (-ds), mask=mask_2d)


class FastConvParamGenerator(nn.Module):
    """
    Mamba-style fast parameter generator using depthwise conv1d + MLP.

    Input:  I [B, T, D]
    Output: delta_tau [B, T, D], delta_R [B, T, D]  (raw, before softplus)

    Two ordering modes (same layers, same parameter count):
      - Default  (mamba_order=False):  Conv1d(D) → Linear(D→d_inner)+SiLU → out
      - Mamba    (mamba_order=True):   Linear(D→d_inner) → Conv1d(d_inner) → SiLU → out
      The Mamba order matches Mamba/xLSTM/RWKV practice of channel-mixing first,
      then temporal smoothing on semantically meaningful mixed features.

    The output is initialized near zero, so the model starts as a standard
    FastLIF and gradually learns input-dependent modulation.

    Parameters
    ----------
    dim : int
        Input/output dimension D.
    d_inner : int, optional
        Hidden dimension of the MLP. Default 2*D.
    kernel_size : int, optional
        Conv1d kernel size. Default 4.
    zero_init : bool
        If True, initialize output projections to near-zero for stable training.
    normalize_by_fan_in : bool, optional
        If True, scale the zero-init std by 1/sqrt(d_inner) so that the output
        projection variance is independent of the hidden dimension.  Default
        False preserves the original behaviour (std=0.01 regardless of dim).
    mamba_order : bool, optional
        If True, use Mamba-style ordering (Linear → Conv → SiLU).  Default False
        preserves the original behaviour (Conv → Linear+SiLU).
    """

    def __init__(
        self,
        dim: int,
        d_inner: int = None,
        kernel_size: int = 4,
        zero_init: bool = True,
        normalize_by_fan_in: bool = False,
        mamba_order: bool = False,
        grad_scale: float = 1.0,
        use_ln: bool = False,
        output_mode: str = 'both',
    ):
        """
        Parameters
        ----------
        output_mode : str
            'both' (default): produce delta_tau and delta_R, return (tau, R).
            'tau' : produce only delta_tau, return a single tensor.
            'R'   : produce only delta_R, return a single tensor.
        """
        super().__init__()
        d_inner = d_inner or dim * 2
        self.mamba_order = mamba_order
        self.d_inner = d_inner
        self.output_mode = output_mode
        print(f"FastConvParamGenerator: dim={dim}, d_inner={d_inner}, kernel_size={kernel_size}, "
              f"zero_init={zero_init}, normalize_by_fan_in={normalize_by_fan_in}, "
              f"mamba_order={mamba_order}, use_ln={use_ln}, output_mode={output_mode}")

        # ── Conv1d: channel dim depends on ordering ──
        # Original: conv operates on raw input channels (dim)
        # Mamba:    conv operates on mixed features (d_inner)
        conv_channels = d_inner if mamba_order else dim
        self.conv = nn.Conv1d(
            conv_channels, conv_channels, kernel_size,
            padding=kernel_size - 1,   # causal: right-pad only
            groups=conv_channels,       # depthwise
            bias=False,
        )

        self.in_proj = nn.Linear(dim, d_inner)

        if output_mode in ('both', 'tau'):
            self.out_tau = nn.Linear(d_inner, dim)
        else:
            self.out_tau = None

        if output_mode in ('both', 'R'):
            self.out_R = nn.Linear(d_inner, dim)
        else:
            self.out_R = None

        self.use_ln = use_ln
        if use_ln:
            self.norm = nn.LayerNorm(dim)

        if zero_init:
            # When normalize_by_fan_in is True, scale std by 1/sqrt(d_inner)
            # so that output variance ≈ (base_std)^2 independent of hidden dim.
            # Without it, output variance ≈ d_inner * (base_std)^2, which grows
            # with dim and can push sigmoid(tau)/sigmoid(R) into saturation.
            base_std = 0.01
            if normalize_by_fan_in:
                base_std = base_std / math.sqrt(d_inner)

            if self.out_tau is not None:
                nn.init.normal_(self.out_tau.weight, mean=0.0, std=base_std)
                nn.init.zeros_(self.out_tau.bias)
            if self.out_R is not None:
                nn.init.normal_(self.out_R.weight, mean=0.0, std=base_std)
                nn.init.zeros_(self.out_R.bias)

        # Auto-scale generator gradients (no manual optimizer groups needed)
        if grad_scale != 1.0:
            for p in self.parameters():
                p.register_hook(lambda g, s=grad_scale: g.mul_(s))

        self.kernel_size = kernel_size
        # Cache for single-step (autoregressive) inference
        self._conv_cache: Optional[torch.Tensor] = None

    def reset_cache(self, batch_size: int, device: torch.device):
        """Reset conv cache for a new autoregressive sequence."""
        self._conv_cache = torch.zeros(
            batch_size, self.conv.in_channels, self.kernel_size - 1,
            device=device, dtype=self.conv.weight.dtype,
        )

    def forward(self, I: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Full-sequence mode (training / chunked inference).

        Args:
            I: [B, T, D] input current
        Returns:
        delta_tau: [B, T, D]
        delta_R:   [B, T, D]
        """
        B, T, D = I.shape

        if self.use_ln:
            I = self.norm(I)

        if self.mamba_order:
            # ── Mamba order: Linear → Conv → SiLU → out ──
            # 1. Channel mixing first: project to d_inner
            x = self.in_proj(I)                     # [B, T, d_inner]
            # 2. Depthwise conv on mixed features
            x = x.transpose(1, 2)                   # [B, d_inner, T]
            x = self.conv(x)                         # [B, d_inner, T+K-1]
            x = x[:, :, :T]                          # causal
            x = x.transpose(1, 2).contiguous()       # [B, T, d_inner]
            # 3. SiLU activation (no extra Linear needed)
            x = F.silu(x)                            # [B, T, d_inner]
        else:
            # ── Original order: Conv → Linear+SiLU → out ──
            # 1. Depthwise conv along time dimension
            x = I.transpose(1, 2)                   # [B, D, T]
            x = self.conv(x)                         # [B, D, T+K-1]
            x = x[:, :, :T]                          # causal: keep only first T
            x = x.transpose(1, 2).contiguous()       # [B, T, D]
            # 2. MLP with SiLU
            x = F.silu(self.in_proj(x))              # [B, T, d_inner]

        # 3/4. Output projections
        if self.output_mode == 'both':
            delta_tau = self.out_tau(x)        # [B, T, D]
            delta_R   = self.out_R(x)          # [B, T, D]
            return delta_tau, delta_R
        elif self.output_mode == 'tau':
            return self.out_tau(x)              # [B, T, D]
        else:  # 'R'
            return self.out_R(x)                # [B, T, D]

    def step(
        self, I_t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Single-step mode (autoregressive inference).

        Uses cached conv state to maintain causality across steps.
        Call reset_cache() before starting a new sequence.

        Args:
            I_t: [B, D] input current at single timestep
        Returns:
            delta_tau: [B, D]
            delta_R:   [B, D]
        """
        assert self._conv_cache is not None, \
            "call reset_cache(batch_size, device) before step()"
        B, D = I_t.shape

        if self.use_ln:
            I_t = self.norm(I_t)

        if self.mamba_order:
            # ── Mamba order: Linear → Conv → SiLU → out ──
            # 1. Channel mixing (per-timestep)
            x_proj = self.in_proj(I_t)              # [B, d_inner]

            # 2. Conv with causal cache on mixed features
            x_cat = torch.cat([
                self._conv_cache,                    # [B, d_inner, K-1]
                x_proj.unsqueeze(-1),                # [B, d_inner, 1]
            ], dim=-1)                                # [B, d_inner, K]
            out = self.conv(x_cat)                    # [B, d_inner, K]
            x_t = out[:, :, self.kernel_size - 1]     # [B, d_inner]

            # Update cache with projected values
            self._conv_cache = torch.cat([
                self._conv_cache[:, :, 1:],
                x_proj.unsqueeze(-1),
            ], dim=-1)

            # 3. SiLU activation
            x = F.silu(x_t)                           # [B, d_inner]
        else:
            # ── Original order: Conv → Linear+SiLU → out ──
            # Concatenate cache + new input, run conv, update cache
            x_cat = torch.cat([
                self._conv_cache,                    # [B, D, K-1]
                I_t.unsqueeze(-1),                    # [B, D, 1]
            ], dim=-1)                                # [B, D, K]

            # Apply conv to the concatenated sequence
            out = self.conv(x_cat)                    # [B, D, K]
            x_t = out[:, :, self.kernel_size - 1]     # [B, D]

            # Update cache: shift left, add new input
            self._conv_cache = torch.cat([
                self._conv_cache[:, :, 1:],
                I_t.unsqueeze(-1),
            ], dim=-1)

            # MLP
            x = F.silu(self.in_proj(x_t))             # [B, d_inner]

        delta_tau = self.out_tau(x) if self.out_tau is not None else None
        delta_R   = self.out_R(x)   if self.out_R   is not None else None

        if self.output_mode == 'both':
            return delta_tau, delta_R
        elif self.output_mode == 'tau':
            return delta_tau
        else:  # 'R'
            return delta_R


class InpdepFastLIFDynamics(BaseParallelNeuron):
    """
    FastLIF dynamics where tau and R are input-dependent [B,T,D].

    The dynamics class handles the "physics" only — it does NOT learn tau or R.
    Instead, tau and R are provided externally (from a parameter generator).

    Static (learnable) parameters:
      - log_dt       [D]  : log of base timestep
      - base_tau [D]  : base tau (softplus-inverse, baseline for input-dep tau)
      - base_R   [D]  : base R   (softplus-inverse, baseline for input-dep R)
      - v_rest       [D]  : resting potential
      - v_th         [D]  : threshold

    External (input-dependent) parameters:
      - tau          [B,T,D] : computed as softplus(base_tau + delta_tau)
      - R            [B,T,D] : computed as softplus(base_R   + delta_R)

    The actual tau/R are computed OUTSIDE this class (in the forward pass of the
    full model) and passed to the solver.  This class provides the Triton kernels
    and PyTorch fallback methods that operate on the already-computed tau/R.

    Parameters
    ----------
    dim : int
        Neuron dimension D.
    dt_init : float
        Initial dt value.
    tau_init : float
        Initial tau baseline (actual tau ≈ this at initialization).
    R_init : float
        Initial R baseline.
    solver_config : dict, optional
        Solver configuration.
    grad_scale_ratio : float
        Scaling factor for surrogate gradient sharpness.
    quasi_newton_ratio : float
        Scaling factor for ds in quasi-Newton Jacobian.
    tau_max : float
        Maximum allowed tau (prevents rho→1, ensures solver convergence).
    R_max : float
        Maximum allowed input gain.
    R_min : float
        Minimum allowed input gain (default 1.0).
    """

    def __init__(
        self,
        dim: int,
        dt_init: float = 0.1,
        tau_init: float = 2.0,
        v_th_init: float = 1.0,
        tau_min: float = 0.1,
        tau_max: float = 10.0,
        R_init: float = 1.0,
        R_min: float = 1.0,
        R_max: float = 5.0,
        solver_config: dict = None,
        grad_scale_ratio: float = 1.0,
        quasi_newton_ratio: float = 1.0,
        trainable_vth: bool = True,
    ):
        super().__init__(dim=dim, dt_init=dt_init, solver_config=solver_config)
        self.state_size = 1
        self.tau_min = tau_min
        self.tau_max = tau_max
        self.R_min   = R_min
        self.R_max   = R_max

        # ── static params [D] ──
        self.log_dt = nn.Parameter(torch.ones(dim, dtype=dtype) * math.log(dt_init))

        # Helper: inv_sigmoid with safety — y = sigmoid(x) → x = log(y/(1-y))
        def _safe_inv_sigmoid(init_val, lo, hi):
            """inv_sigmoid((init-lo)/(hi-lo)) with eps guard against log(0)."""
            eps = 1e-6
            y = (init_val - lo) / max(hi - lo, 1e-12)
            y = min(max(y, eps), 1.0 - eps)
            return math.log(y / (1.0 - y))

        # tau = tau_min + (tau_max - tau_min) * sigmoid(base_tau + delta)
        self.base_tau = nn.Parameter(torch.ones(dim, dtype=dtype) * float(
            _safe_inv_sigmoid(tau_init, tau_min, tau_max)))

        # R = R_min + (R_max - R_min) * sigmoid(base_R + delta)
        self.base_R = nn.Parameter(torch.ones(dim, dtype=dtype) * float(
            _safe_inv_sigmoid(R_init, R_min, R_max)))

        self.v_rest = nn.Parameter(torch.zeros(dim, dtype=dtype))
        self.v_th = nn.Parameter(torch.ones(dim, dtype=dtype) * v_th_init,
                                 requires_grad=trainable_vth)

        self.temperature = 5.0
        self.gumbel_temperature = 1.0
        self.grad_scale_ratio = grad_scale_ratio
        self.quasi_newton_ratio = quasi_newton_ratio

        self.register_buffer("state_lower_bound", torch.tensor([-15.0], dtype=dtype))
        self.register_buffer("state_upper_bound", torch.tensor([ 15.0], dtype=dtype))

    # ── properties ──
    @property
    def dt(self) -> torch.Tensor:
        """dt = exp(log_dt), shape [D]."""
        return torch.exp(self.log_dt)

    # ── compute tau, R from baseline + delta (SINGLE SOURCE OF TRUTH) ──
    def compute_params(
        self,
        delta_tau: torch.Tensor,   # [B, D] or [B, T, D]
        delta_R: torch.Tensor,     # [B, D] or [B, T, D]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Combine static baselines with input-dependent deltas.
        Handles both 2D [B,D] (per-timestep) and 3D [B,T,D] (full sequence).

        tau = clamp(softplus(base_tau + delta), max=tau_max)   → ∈ (0, tau_max]
        R   = R_min + (R_max - R_min) * sigmoid(base_R + delta) → ∈ [R_min, R_max]

        tau uses softplus + clamp: soft gradient below tau_max, 0 above.
        R uses sigmoid: naturally bounded, smooth gradients.
        """
        ndim = delta_tau.dim()
        if ndim == 3:  # [B, T, D]
            b_tau = self.base_tau.view(1, 1, -1)
            b_R   = self.base_R.view(1, 1, -1)
        else:           # [B, D]
            b_tau = self.base_tau.view(1, -1)
            b_R   = self.base_R.view(1, -1)

        #tau = torch.clamp(F.softplus(b_tau + delta_tau),
        #                  min=self.tau_min, max=self.tau_max)
        # 改为 : sigmoid + linear mapping, 避免梯度消失
        tau = self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(b_tau + delta_tau)
        
        R   = self.R_min + (self.R_max - self.R_min) * torch.sigmoid(b_R + delta_R)
        return tau, R

    # ── state init ──
    @torch.no_grad()
    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """v_{-1} = v_rest, shape [B, D, 1]."""
        v = self.v_rest.detach().view(1, self.dim, 1).expand(batch_size, -1, -1).to(device)
        return v

    # ── serial BPTT baseline (ground truth for gradient verification) ──
    def forward_inpdep_serial_bptt(
        self,
        inputs: torch.Tensor,        # [B, T, D, 1]
        ext_tau: torch.Tensor,       # [B, T, D]
        ext_R: torch.Tensor,         # [B, T, D]
        use_surrogate: bool = True,
    ) -> torch.Tensor:
        """
        Serial BPTT baseline for gradient verification.

        Uses Python for-loop + PyTorch autograd.  This is the "ground truth"
        that the implicit solver must match.

        Args:
            inputs:        [B, T, D, 1] input current
            ext_tau:       [B, T, D]    input-dependent tau
            ext_R:         [B, T, D]    input-dependent R
            use_surrogate: must be True for gradient verification
        Returns:
            v: [B, T, D, 1] membrane potential trajectory
        """
        B, T = inputs.shape[0], inputs.shape[1]
        device = inputs.device

        x_curr = self.init_state(B, device)
        x_history = []

        for t in range(T):
            inputs_t = inputs[:, t]           # [B, D, 1]
            ext_tau_t = ext_tau[:, t, :]      # [B, D]
            ext_R_t = ext_R[:, t, :]          # [B, D]

            x_next = self.forward_physics_step(
                x_curr, inputs_t,
                use_surrogate=use_surrogate,
                t=t,
                ext_tau_t=ext_tau_t,
                ext_R_t=ext_R_t,
            )

            x_history.append(x_next)
            x_curr = x_next

        return torch.stack(x_history, dim=1)  # [B, T, D, 1]

    # ── single-step physics (sequential / BPTT path) ──
    def forward_physics_step(
        self,
        x_prev: torch.Tensor,
        inputs_t: torch.Tensor,
        use_surrogate: bool = False,
        t: int = 0,
        ext_tau_t: torch.Tensor = None,   # [B, D]
        ext_R_t: torch.Tensor = None,     # [B, D]
    ) -> torch.Tensor:
        """
        Single-step LIF with input-dependent tau and R at timestep t.

        Args:
            x_prev:   [B, D, 1]  membrane potential at t-1
            inputs_t: [B, D, 1]  input current at t
            use_surrogate: soft spike for gradient
            t:        timestep index
            ext_tau_t: [B, D] external tau at timestep t
            ext_R_t:   [B, D] external R at timestep t
        """
        v_prev = x_prev[..., 0]       # [B, D]
        I_in   = inputs_t.squeeze(-1) # [B, D]

        tau_t = ext_tau_t if ext_tau_t is not None else self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(self.base_tau)
        R_t   = ext_R_t   if ext_R_t   is not None else self.R_min + (self.R_max - self.R_min) * torch.sigmoid(self.base_R)

        dt_val = self.dt              # [D]
        rho_t = torch.exp(-dt_val / tau_t)  # [B, D]

        s = spike_heaviside_with_sigmoid_grad(
            v=v_prev,
            v_th=self.v_th,
            scale=float(self.temperature),
            use_surrogate=use_surrogate,
            grad_scale_ratio=self.grad_scale_ratio,
        )

        v_reset = (1.0 - s) * v_prev + s * self.v_rest
        v_inf   = self.v_rest + R_t * I_in
        v_next  = v_reset * rho_t + v_inf * (1.0 - rho_t)

        return v_next.unsqueeze(-1)  # [B, D, 1]

    # ── PyTorch fallback: linear terms ──
    def get_linear_terms_fast_ste(
        self,
        v_prev: torch.Tensor,       # [B, T, D]
        I_in: torch.Tensor,         # [B, T, D]
        ext_tau: torch.Tensor,      # [B, T, D]
        ext_R: torch.Tensor,        # [B, T, D]
        use_surrogate: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute A = dv_t/dv_{t-1} and b = v_t - A * v_{t-1}.

        tau and R are input-dependent [B,T,D] (or broadcastable).
        """
        assert v_prev.dim() == 3 and I_in.dim() == 3
        B, T_in, D_in = v_prev.shape
        assert I_in.shape == (B, T_in, D_in)
        assert D_in == self.dim

        dt = self.dt.view(1, 1, -1)            # [1, 1, D]
        rho = torch.exp(-dt / ext_tau)          # [B, T, D]

        v_rest = self.v_rest.view(1, 1, -1)     # [1, 1, D]
        v_th   = self.v_th.view(1, 1, -1)       # [1, 1, D]

        k = float(self.temperature)

        soft = torch.sigmoid(k * (v_prev - v_th))
        s_val = soft if use_surrogate else (v_prev >= v_th).to(v_prev.dtype)
        ds = k * soft * (1.0 - soft) * float(self.quasi_newton_ratio)

        v_reset = (1.0 - s_val) * v_prev + s_val * v_rest
        v_inf   = v_rest + ext_R * I_in           # ext_R is [B,T,D]
        v_next  = v_reset * rho + v_inf * (1.0 - rho)

        A = rho * (1.0 - s_val + (v_rest - v_prev) * ds)   # [B, T, D]
        b = v_next - A * v_prev                              # [B, T, D]
        return A, b

    def get_linear_terms(
        self,
        x_curr: torch.Tensor,
        inputs: torch.Tensor,
        use_surrogate: bool = False,
        ext_tau: torch.Tensor = None,
        ext_R: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Old API: [B,T,D,1] → unsqueeze to [B,T,D] → compute → re-unsqueeze."""
        assert x_curr.dim() == 4 and x_curr.shape[-1] == 1
        assert inputs.dim() == 4 and inputs.shape[-1] == 1

        v_prev = x_curr[..., 0]
        I_in   = inputs[..., 0]

        A, b = self.get_linear_terms_fast_ste(v_prev, I_in, ext_tau, ext_R,
                                               use_surrogate=use_surrogate)
        return A.unsqueeze(-1), b.unsqueeze(-1)

    # ── PyTorch fallback: local partials ──
    def get_local_terms_and_partials(
        self,
        v_prev3: torch.Tensor,       # [B, T, D]
        I_in3: torch.Tensor,         # [B, T, D]
        ext_tau3: torch.Tensor,      # [B, T, D]
        ext_R3: torch.Tensor,        # [B, T, D]
        *,
        use_surrogate: bool = False,
        temperature_override: float | None = None,
    ) -> Dict[str, torch.Tensor]:
        """
        All local terms/partials as [B, T, D].

        dtau and dR are per-element [B,T,D] (not summed).
        dlog_dt, dv_rest, dv_th are [B,T,D] (to be summed to [D]).
        """
        assert v_prev3.dim() == 3 and I_in3.dim() == 3
        assert v_prev3.shape == I_in3.shape == ext_tau3.shape == ext_R3.shape
        B, T_in, D = v_prev3.shape
        assert D == self.dim

        dt  = self.dt.view(1, 1, -1)             # [1, 1, D]
        rho = torch.exp(-dt / ext_tau3)          # [B, T, D]

        v_rest = self.v_rest.view(1, 1, -1)      # [1, 1, D]
        v_th   = self.v_th.view(1, 1, -1)        # [1, 1, D]

        k = float(self.temperature if temperature_override is None else temperature_override)

        x = v_prev3 - v_th
        soft = torch.sigmoid(k * x)
        ds   = k * soft * (1.0 - soft) * self.grad_scale_ratio

        if use_surrogate:
            s_val = soft
        else:
            s_val = (v_prev3 >= v_th).to(v_prev3.dtype)

        v_reset = (1.0 - s_val) * v_prev3 + s_val * v_rest
        v_inf   = v_rest + ext_R3 * I_in3
        v_next  = v_reset * rho + v_inf * (1.0 - rho)

        # A = dv_next / dv_prev
        A = rho * (1.0 - s_val + (v_rest - v_prev3) * ds)

        # dI = (1 - rho) * R
        dI = (1.0 - rho) * ext_R3

        # dv_drho = v_reset - v_inf
        dv_drho = v_reset - v_inf

        # dtau: dv_drho * drho_dtau,  drho_dtau = rho * dt / tau²
        drho_dtau = rho * (dt / (ext_tau3 * ext_tau3))
        dtau_val = dv_drho * drho_dtau                    # [B,T,D] — per-element

        # dR: (1 - rho) * I
        dR_val = (1.0 - rho) * I_in3                     # [B,T,D] — per-element

        # dlog_dt: dv_drho * drho_dlogdt,  drho_dlogdt = -rho * dt / tau
        drho_dlogdt = -rho * (dt / ext_tau3)
        dlog_dt = dv_drho * drho_dlogdt                  # [B,T,D]

        # dv_rest = rho * s_val + (1 - rho)
        dv_rest_val = rho * s_val + (1.0 - rho)

        # dv_th = rho * (v_rest - v) * (-ds)
        dv_th_val = rho * (v_rest - v_prev3) * (-ds)

        return {
            "A": A,
            "dI": dI,
            "dtau": dtau_val,
            "dR": dR_val,
            "dlog_dt": dlog_dt,
            "dv_rest": dv_rest_val,
            "dv_th": dv_th_val,
        }

    # ── param → partial key mapping ──
    def _param_name_to_partial_key(self) -> Dict[str, str]:
        """Maps static nn.Parameter names → partial derivative keys."""
        return {
            "log_dt":  "dlog_dt",
            "v_rest":  "dv_rest",
            "v_th":    "dv_th",
            # base_tau and base_R are NOT here — their gradients
            # come from autograd through ext_tau/ext_R, not from the solver.
        }

    def _triton_kernel_params(
        self,
        v_prev3: torch.Tensor,
        ext_tau: torch.Tensor,
        ext_R: torch.Tensor,
        temperature_override: float | None = None,
    ) -> dict:
        """Pre-compute shared kernel parameters."""
        B, T_in, D = v_prev3.shape
        return {
            "B": B, "T": T_in, "D": D,
            "ext_tau": ext_tau,                       # [B,T,D]
            "ext_R":   ext_R,                         # [B,T,D]
            "dt":      self.dt.data,                  # [D]
            "v_rest":  self.v_rest.data,              # [D]
            "v_th":    self.v_th.data,                # [D]
            "k":       float(self.temperature if temperature_override is None
                             else temperature_override),
            "gsr":     float(self.grad_scale_ratio),
            "stride_b": T_in * D,
            "stride_t": D,
            "grid":     (triton.cdiv(B * T_in, 128), triton.cdiv(D, 64)),
            "BLOCK_BT": 128,
            "BLOCK_D":  64,
        }

    def triton_compute_A_b(
        self,
        v_prev3: torch.Tensor,    # [B, T, D]
        I_in3: torch.Tensor,      # [B, T, D]
        ext_tau: torch.Tensor,    # [B, T, D]
        ext_R: torch.Tensor,      # [B, T, D]
        *,
        use_surrogate: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Triton-fused A, b computation for forward fixed-point iteration."""
        p = self._triton_kernel_params(v_prev3, ext_tau, ext_R, None)
        device = v_prev3.device

        A_out = torch.empty(p["B"], p["T"], p["D"], device=device, dtype=v_prev3.dtype)
        b_out = torch.empty_like(A_out)

        _inpdep_lif_fused_A_b_kernel[p["grid"]](
            v_prev3,
            I_in3 if I_in3.is_contiguous() else I_in3.contiguous(),
            A_out, b_out,
            p["ext_tau"], p["ext_R"], p["dt"], p["v_rest"], p["v_th"],
            p["k"], float(self.quasi_newton_ratio),
            USE_SURROGATE=use_surrogate,
            stride_b=p["stride_b"], stride_t=p["stride_t"],
            B=p["B"], T=p["T"], D=p["D"],
            BLOCK_BT=p["BLOCK_BT"], BLOCK_D=p["BLOCK_D"],
        )
        return A_out.contiguous(), b_out.contiguous()

    def triton_compute_A_dI(
        self,
        v_prev3: torch.Tensor,
        I_in3: torch.Tensor,
        ext_tau: torch.Tensor,
        ext_R: torch.Tensor,
        *,
        use_surrogate: bool = False,
        temperature_override: float | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Triton-fused A, dI computation for backward adjoint."""
        p = self._triton_kernel_params(v_prev3, ext_tau, ext_R, temperature_override)
        device = v_prev3.device

        A_out  = torch.empty(p["B"], p["T"], p["D"], device=device, dtype=v_prev3.dtype)
        dI_out = torch.empty_like(A_out)

        _inpdep_lif_fused_A_dI_kernel[p["grid"]](
            v_prev3,
            I_in3 if I_in3.is_contiguous() else I_in3.contiguous(),
            A_out, dI_out,
            p["ext_tau"], p["ext_R"], p["dt"], p["v_rest"], p["v_th"],
            p["k"], p["gsr"],
            USE_SURROGATE=use_surrogate,
            stride_b=p["stride_b"], stride_t=p["stride_t"],
            B=p["B"], T=p["T"], D=p["D"],
            BLOCK_BT=p["BLOCK_BT"], BLOCK_D=p["BLOCK_D"],
        )
        return A_out.contiguous(), dI_out.contiguous()

    def triton_backward_partials(
        self,
        v_prev3: torch.Tensor,
        I_in3: torch.Tensor,
        y3: torch.Tensor,
        ext_tau: torch.Tensor,
        ext_R: torch.Tensor,
        *,
        use_surrogate: bool = False,
        temperature_override: float | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Run the fused backward kernel, returning all 5 partial × y outputs.

        Returns
        -------
        y_dtau    : [B,T,D]  per-element, for autograd (external)
        y_dR      : [B,T,D]  per-element, for autograd (external)
        y_dlog_dt : [B,T,D]  to be summed to [D] (static)
        y_dv_rest : [B,T,D]  to be summed to [D] (static)
        y_dv_th   : [B,T,D]  to be summed to [D] (static)
        """
        p = self._triton_kernel_params(v_prev3, ext_tau, ext_R, temperature_override)
        B, T, D = p["B"], p["T"], p["D"]
        device = v_prev3.device

        y_dtau    = torch.empty(B, T, D, device=device, dtype=torch.float32)
        y_dR      = torch.empty(B, T, D, device=device, dtype=torch.float32)
        y_dlog_dt = torch.empty(B, T, D, device=device, dtype=torch.float32)
        y_dv_rest = torch.empty(B, T, D, device=device, dtype=torch.float32)
        y_dv_th   = torch.empty(B, T, D, device=device, dtype=torch.float32)

        _inpdep_lif_fused_backward_kernel[p["grid"]](
            v_prev3,
            I_in3 if I_in3.is_contiguous() else I_in3.contiguous(),
            y3 if y3.is_contiguous() else y3.contiguous(),
            y_dtau, y_dR, y_dlog_dt, y_dv_rest, y_dv_th,
            p["ext_tau"], p["ext_R"], p["dt"], p["v_rest"], p["v_th"],
            p["k"], p["gsr"],
            USE_SURROGATE=use_surrogate,
            stride_b=p["stride_b"], stride_t=p["stride_t"],
            B=B, T=T, D=D,
            BLOCK_BT=p["BLOCK_BT"], BLOCK_D=p["BLOCK_D"],
        )

        return y_dtau, y_dR, y_dlog_dt, y_dv_rest, y_dv_th

    def triton_accumulate_static_grads(
        self,
        y_dlog_dt: torch.Tensor,   # [B,T,D]
        y_dv_rest: torch.Tensor,   # [B,T,D]
        y_dv_th: torch.Tensor,     # [B,T,D]
    ) -> Dict[str, torch.Tensor]:
        """
        Sum partials over (B,T) to get [D] gradients for static nn.Parameters.
        """
        return {
            "log_dt":  y_dlog_dt.sum(dim=(0, 1)),   # [D]
            "v_rest":  y_dv_rest.sum(dim=(0, 1)),   # [D]
            "v_th":    y_dv_th.sum(dim=(0, 1)),      # [D]
        }
