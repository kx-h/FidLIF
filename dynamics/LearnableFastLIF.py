"""LearnableFastLIF: per-timestep tau_m [T, D] with Triton-accelerated implicit solver."""

import math
import torch
import torch.nn as nn
import triton
import triton.language as tl
from typing import Tuple, Optional, Dict

import sys
sys.path.append("/gemini/code/")
sys.path.append("/gemini/code/AAAI27")
from FidLIF.dynamics.base import BaseParallelNeuron
from FidLIF.utils.surrogate import spike_heaviside_with_sigmoid_grad

dtype = torch.float32


# Triton kernels for per-timestep tau_m [T, D]

@triton.jit
def _learnable_lif_fused_A_b_kernel(
    v_prev_ptr, I_in_ptr,
    A_out_ptr, b_out_ptr,
    dt_ptr, tau_ptr, R_ptr, v_rest_ptr, v_th_ptr,
    k, quasi_newton_ratio,
    USE_SURROGATE: tl.constexpr,
    stride_b, stride_t,
    stride_tau_t,          # stride for tau[T,D] along T dim (= D for row-major)
    B, T, D,
    BLOCK_BT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """
    Forward fixed-point iteration:  A = dv_t / dv_{t-1},  b = v_t - A * v_{t-1}.

    Differences from FastLIF version:
      - tau is loaded as 2D [BLOCK_BT, BLOCK_D] (per-timestep), not 1D [BLOCK_D].
      - rho is [BLOCK_BT, BLOCK_D] rather than [BLOCK_D] broadcast.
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

    # ── 2D mask (used for both data and tau loads) ──
    base_per_row = b_idx * stride_b + t_idx * stride_t
    offs_2d = base_per_row[:, None] + d_offs[None, :]
    mask_2d = bt_mask[:, None] & d_mask[None, :]

    # ── scalar params [D] ──
    dt     = tl.load(dt_ptr     + d_offs, mask=d_mask, other=1.0)
    R      = tl.load(R_ptr      + d_offs, mask=d_mask, other=0.0)
    v_rest = tl.load(v_rest_ptr + d_offs, mask=d_mask, other=0.0)
    v_th   = tl.load(v_th_ptr   + d_offs, mask=d_mask, other=0.0)

    # ── tau [T, D] → load per (t, d) ──
    tau_offs = t_idx[:, None] * stride_tau_t + d_offs[None, :]
    tau = tl.load(tau_ptr + tau_offs, mask=mask_2d, other=1.0)   # [BLOCK_BT, BLOCK_D]

    # rho = exp(-dt / tau)  → [BLOCK_BT, BLOCK_D] (dt broadcasts [1, BLOCK_D])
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

    # ── dynamics ──
    v_reset = (1.0 - s_val) * v + s_val * v_rest[None, :]
    v_inf   = v_rest[None, :] + R[None, :] * I
    v_next  = v_reset * rho + v_inf * (1.0 - rho)

    # A = rho * (1 - s_val + (v_rest - v) * ds)
    A_val = rho * (1.0 - s_val + (v_rest[None, :] - v) * ds)
    tl.store(A_out_ptr + offs_2d, A_val, mask=mask_2d)

    # b = v_next - A * v_prev
    b_val = v_next - A_val * v
    tl.store(b_out_ptr + offs_2d, b_val, mask=mask_2d)


@triton.jit
def _learnable_lif_fused_A_dI_kernel(
    v_prev_ptr,
    I_in_ptr,
    A_out_ptr,
    dI_out_ptr,
    dt_ptr,
    tau_ptr,
    R_ptr,
    v_rest_ptr,
    v_th_ptr,
    k,
    grad_scale_ratio,
    USE_SURROGATE: tl.constexpr,
    stride_b,
    stride_t,
    stride_tau_t,          # stride for tau[T,D] along T dim
    B, T, D,
    BLOCK_BT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """
    Compute A = dv_t / dv_{t-1}  and  dI = dv_t / dI_t.
    Both [B,T,D].  Used in backward pass to solve the adjoint.

    Differences from FastLIF version:
      - tau is per-timestep [T,D], loaded as 2D tile.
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

    # ── 2D mask ──
    base_per_row = b_idx * stride_b + t_idx * stride_t
    offs_2d = base_per_row[:, None] + d_offs[None, :]
    mask_2d = bt_mask[:, None] & d_mask[None, :]

    # ── scalar params [D] ──
    dt     = tl.load(dt_ptr     + d_offs, mask=d_mask, other=1.0)
    R      = tl.load(R_ptr      + d_offs, mask=d_mask, other=0.0)
    v_rest = tl.load(v_rest_ptr + d_offs, mask=d_mask, other=0.0)
    v_th   = tl.load(v_th_ptr   + d_offs, mask=d_mask, other=0.0)

    # ── tau [T, D] → 2D load ──
    tau_offs = t_idx[:, None] * stride_tau_t + d_offs[None, :]
    tau = tl.load(tau_ptr + tau_offs, mask=mask_2d, other=1.0)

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
    A_val = rho * (1.0 - s_val + (v_rest[None, :] - v) * ds)
    tl.store(A_out_ptr + offs_2d, A_val, mask=mask_2d)

    # ── dI = (1 - rho) * R ──
    dI_val = (1.0 - rho) * R[None, :]
    tl.store(dI_out_ptr + offs_2d, dI_val, mask=mask_2d)


@triton.jit
def _learnable_lif_fused_backward_kernel(
    # ── inputs [B,T,D] ──
    v_prev_ptr,
    I_in_ptr,
    y_ptr,                         # adjoint state from reverse scan
    # ── outputs [B,T,D] (partial derivatives × y) ──
    y_dlog_dt_ptr,
    y_dtau_m_ptr,
    y_dR_ptr,
    y_dv_rest_ptr,
    y_dv_th_ptr,
    # ── neuron params ──
    dt_ptr,
    tau_ptr,
    R_ptr,
    v_rest_ptr,
    v_th_ptr,
    # ── scalars ──
    k,
    grad_scale_ratio,
    USE_SURROGATE: tl.constexpr,
    # ── strides ──
    stride_b,
    stride_t,
    stride_tau_t,
    # ── dims ──
    B, T, D,
    # ── tile ──
    BLOCK_BT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """
    Writes 5 partial-derivative × y outputs, each [B,T,D].

    For LearnableFastLIF:
      - y_dtau_m is summed over B only → [T,D] gradient
      - all others are summed over B,T → [D] gradients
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

    # ── 2D mask ──
    base_per_row = b_idx * stride_b + t_idx * stride_t
    offs_2d = base_per_row[:, None] + d_offs[None, :]
    mask_2d = bt_mask[:, None] & d_mask[None, :]

    # ── params ──
    dt     = tl.load(dt_ptr     + d_offs, mask=d_mask, other=1.0)
    R      = tl.load(R_ptr      + d_offs, mask=d_mask, other=0.0)
    v_rest = tl.load(v_rest_ptr + d_offs, mask=d_mask, other=0.0)
    v_th   = tl.load(v_th_ptr   + d_offs, mask=d_mask, other=0.0)

    # ── tau [T,D] → 2D per (t,d) ──
    tau_offs = t_idx[:, None] * stride_tau_t + d_offs[None, :]
    tau = tl.load(tau_ptr + tau_offs, mask=mask_2d, other=1.0)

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
    v_inf   = v_rest[None, :] + R[None, :] * I
    dv_drho = v_reset - v_inf                           # dv_next / drho

    # ── 5 partials × y ──
    # 1) dlog_dt:  dv_drho * drho_dlogdt,  drho_dlogdt = -rho * dt/tau
    drho_dlogdt = -rho * (dt[None, :] / tau)
    tl.store(y_dlog_dt_ptr + offs_2d, y * dv_drho * drho_dlogdt, mask=mask_2d)

    # 2) dtau_m:   dv_drho * drho_dtau,   drho_dtau   =  rho * dt / tau^2
    drho_dtau = rho * (dt[None, :] / (tau * tau))
    tl.store(y_dtau_m_ptr  + offs_2d, y * dv_drho * drho_dtau,   mask=mask_2d)

    # 3) dR:       (1 - rho) * I
    tl.store(y_dR_ptr      + offs_2d, y * (1.0 - rho) * I,       mask=mask_2d)

    # 4) dv_rest:  rho * s_val + (1 - rho)
    tl.store(y_dv_rest_ptr + offs_2d,
             y * (rho * s_val + (1.0 - rho)),                     mask=mask_2d)

    # 5) dv_th:    rho * (v_rest - v) * (-ds)
    tl.store(y_dv_th_ptr   + offs_2d,
             y * rho * (v_rest[None, :] - v) * (-ds),             mask=mask_2d)


class LearnableFastLIFDynamics(BaseParallelNeuron):
    """
    FastLIF with per-timestep learnable tau_m of shape [T, D].

    This gives the model T*D degrees of freedom to shape temporal dynamics
    (comparable to FPT's T×T learnable decay matrix), while retaining the
    O(T) parallel-scan structure and avoiding O(T²) matrix multiplications.

    Parameters
    ----------
    dim : int
        Neuron dimension D.
    T : int
        Sequence length (number of timesteps).  Must be known at construction.
    dt_init : float
        Initial dt (exp-transformed).
    tau_init : float
        Initial value for all tau_m entries.
    solver_config : dict, optional
        Solver configuration (tol, max_iter, beta, strategy, etc.).
    grad_scale_ratio : float
        Scaling factor for surrogate gradient sharpness.  Default 1.0.
    quasi_newton_ratio : float
        Scaling factor for ds in the quasi-Newton Jacobian.  Default 1.0.
    """

    def __init__(
        self,
        dim: int,
        T: int,
        dt_init: float,
        tau_init: float = 2.0,
        solver_config: dict = None,
        grad_scale_ratio: float = 1.0,
        quasi_newton_ratio: float = 1.0,
    ):
        super().__init__(dim=dim, dt_init=dt_init, solver_config=solver_config)
        self.state_size = 1
        self.T = T  # sequence length, needed for parameter shape

        # ── scalar params [D] ──
        self.log_dt = nn.Parameter(torch.ones(dim, dtype=dtype) * math.log(dt_init))
        self.R      = nn.Parameter(torch.ones(dim, dtype=dtype) * 1.0)
        self.v_rest = nn.Parameter(torch.zeros(dim, dtype=dtype))
        self.v_th   = nn.Parameter(torch.ones(dim, dtype=dtype) * 1.0)

        # ── per-timestep tau_m [T, D] ──  ← KEY CHANGE
        self.tau_m  = nn.Parameter(torch.ones(T, dim, dtype=dtype) * tau_init)
        # 加噪声打破时间维度的对称性，让不同 timestep 有不同的初始衰减
        with torch.no_grad():
            self.tau_m.add_(torch.randn(T, dim, dtype=dtype) * tau_init * 0.2)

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

    # ── state init ──
    @torch.no_grad()
    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """v_{-1} = v_rest, shape [B, D, 1]."""
        v = self.v_rest.detach().view(1, self.dim, 1).expand(batch_size, -1, -1).to(device)
        return v

    # ── single-step physics (sequential / BPTT path) ──
    def forward_physics_step(
        self,
        x_prev: torch.Tensor,
        inputs_t: torch.Tensor,
        use_surrogate: bool = False,
        t: int = 0,
    ) -> torch.Tensor:
        """
        Single-step LIF with per-timestep tau_m[t].

        Args:
            x_prev:   [B, D, 1]  membrane potential at t-1
            inputs_t: [B, D, 1]  input current at t
            use_surrogate: soft spike for gradient
            t:        timestep index (0 ≤ t < T) to select tau_m[t]
        """
        v_prev = x_prev[..., 0]       # [B, D]
        I_in   = inputs_t.squeeze(-1) # [B, D]

        # select tau_m for this timestep
        tau_t = self.tau_m[t]         # [D]

        dt_val = self.dt              # [D]
        rho_t = torch.exp(-dt_val / tau_t)  # [D]

        s = spike_heaviside_with_sigmoid_grad(
            v=v_prev,
            v_th=self.v_th,
            scale=float(self.temperature),
            use_surrogate=use_surrogate,
            grad_scale_ratio=self.grad_scale_ratio,
        )

        v_reset = (1.0 - s) * v_prev + s * self.v_rest
        v_inf   = self.v_rest + self.R * I_in
        v_next  = v_reset * rho_t + v_inf * (1.0 - rho_t)

        return v_next.unsqueeze(-1)  # [B, D, 1]

    # ── linear terms (PyTorch fallback) ──
    def get_linear_terms_fast_ste(
        self,
        v_prev: torch.Tensor,     # [B, T, D]
        I_in: torch.Tensor,       # [B, T, D]
        use_surrogate: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute A = dv_t/dv_{t-1} and b = v_t - A * v_{t-1}  for all (b,t,d).

        rho is now time-dependent: shape [1, T, D] computed from tau_m [T, D].
        """
        assert v_prev.dim() == 3 and I_in.dim() == 3
        B, T_in, D = v_prev.shape
        assert I_in.shape == (B, T_in, D)
        assert T_in == self.T, f"T mismatch: input T={T_in}, self.T={self.T}"

        # broadcast params
        dt    = self.dt.view(1, 1, -1)            # [1, 1, D]
        tau_m = self.tau_m.view(1, self.T, -1)    # [1, T, D]
        rho   = torch.exp(-dt / tau_m)            # [1, T, D]  time-dependent!

        v_rest = self.v_rest.view(1, 1, -1)       # [1, 1, D]
        v_th   = self.v_th.view(1, 1, -1)         # [1, 1, D]
        R      = self.R.view(1, 1, -1)            # [1, 1, D]

        k = float(self.temperature)

        soft = torch.sigmoid(k * (v_prev - v_th))
        s_val = soft if use_surrogate else (v_prev >= v_th).to(v_prev.dtype)

        ds = k * soft * (1.0 - soft) * float(self.quasi_newton_ratio)

        v_reset = (1.0 - s_val) * v_prev + s_val * v_rest
        v_inf   = v_rest + R * I_in
        v_next  = v_reset * rho + v_inf * (1.0 - rho)

        A = rho * (1.0 - s_val + (v_rest - v_prev) * ds)   # [B, T, D]
        b = v_next - A * v_prev                              # [B, T, D]
        return A, b

    def get_linear_terms(
        self,
        x_curr: torch.Tensor,
        inputs: torch.Tensor,
        use_surrogate: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Old API: [B,T,D,1] → unsqueeze to [B,T,D] → compute → re-unsqueeze."""
        assert x_curr.dim() == 4 and x_curr.shape[-1] == 1
        assert inputs.dim() == 4 and inputs.shape[-1] == 1

        v_prev = x_curr[..., 0]
        I_in   = inputs[..., 0]

        A, b = self.get_linear_terms_fast_ste(v_prev, I_in, use_surrogate=use_surrogate)
        return A.unsqueeze(-1), b.unsqueeze(-1)

    # ── local partials (PyTorch fallback) ──
    def get_local_terms_and_partials(
        self,
        v_prev3: torch.Tensor,       # [B, T, D]
        I_in3: torch.Tensor,         # [B, T, D]
        *,
        use_surrogate: bool = False,
        temperature_override: float | None = None,
    ) -> Dict[str, torch.Tensor]:
        """
        All local terms/partials as [B, T, D].

        tau_m is [T, D] → rho is [1, T, D] (time-varying).
        dtau_m partial is per-(t,d) → not summed over T.
        """
        assert v_prev3.dim() == 3 and I_in3.dim() == 3
        assert v_prev3.shape == I_in3.shape
        B, T_in, D = v_prev3.shape
        assert D == self.dim
        assert T_in == self.T, f"T mismatch: input T={T_in}, self.T={self.T}"

        dt  = self.dt.view(1, 1, -1)             # [1, 1, D]
        tau = self.tau_m.view(1, self.T, -1)     # [1, T, D]
        rho = torch.exp(-dt / tau)               # [1, T, D]

        v_rest = self.v_rest.view(1, 1, -1)      # [1, 1, D]
        v_th   = self.v_th.view(1, 1, -1)        # [1, 1, D]
        R      = self.R.view(1, 1, -1)           # [1, 1, D]

        k = float(self.temperature if temperature_override is None else temperature_override)

        x = v_prev3 - v_th
        soft = torch.sigmoid(k * x)
        ds   = k * soft * (1.0 - soft) * self.grad_scale_ratio

        if use_surrogate:
            s_val = soft
        else:
            s_val = (v_prev3 >= v_th).to(v_prev3.dtype)

        v_reset = (1.0 - s_val) * v_prev3 + s_val * v_rest
        v_inf   = v_rest + R * I_in3
        v_next  = v_reset * rho + v_inf * (1.0 - rho)

        # A = dv_next / dv_prev
        A = rho * (1.0 - s_val + (v_rest - v_prev3) * ds)

        # dI = (1 - rho) * R
        dI = (1.0 - rho) * R
        dI = dI.expand(B, self.T, D)

        # dR = (1 - rho) * I
        dR_val = (1.0 - rho) * I_in3

        # dv_rest = rho * s_val + (1 - rho)
        dv_rest_val = rho * s_val + (1.0 - rho)

        # dv_th = rho * (v_rest - v) * (-ds)
        dv_th_val = rho * (v_rest - v_prev3) * (-ds)

        # dv_drho = v_reset - v_inf
        dv_drho = v_reset - v_inf

        # dlog_dt: dv_drho * drho_dlogdt,  drho_dlogdt = -rho * dt/tau
        drho_dlogdt = -rho * (dt / tau)
        dlog_dt = dv_drho * drho_dlogdt

        # dtau_m: dv_drho * drho_dtau,  drho_dtau = rho * dt / tau^2
        drho_dtau = rho * (dt / (tau * tau))
        dtau_m = dv_drho * drho_dtau

        return {
            "A": A,
            "dI": dI,
            "dlog_dt": dlog_dt,
            "dtau_m": dtau_m,
            "dR": dR_val,
            "dv_rest": dv_rest_val,
            "dv_th": dv_th_val,
        }

    # ── param → partial key mapping ──
    def _param_name_to_partial_key(self) -> Dict[str, str]:
        return {
            "log_dt":  "dlog_dt",
            "tau_m":   "dtau_m",
            "R":       "dR",
            "v_rest":  "dv_rest",
            "v_th":    "dv_th",
        }

    def _triton_kernel_params(self, v_prev3: torch.Tensor,
                              temperature_override: float | None = None) -> dict:
        """Pre-compute shared kernel parameters (avoids repeated self.dt, etc.)."""
        B, T_in, D = v_prev3.shape
        return {
            "B": B, "T": T_in, "D": D,
            "dt":     self.dt.data,                     # [D]
            "tau":    self.tau_m.data,                  # [T, D]  ← CHANGED
            "R":      self.R.data,                      # [D]
            "v_rest": self.v_rest.data,                 # [D]
            "v_th":   self.v_th.data,                   # [D]
            "k":      float(self.temperature if temperature_override is None
                            else temperature_override),
            "gsr":    float(self.grad_scale_ratio),
            "stride_b": T_in * D,
            "stride_t": D,
            "stride_tau_t": D,                          # tau is [T,D] row-major
            "grid":   (triton.cdiv(B * T_in, 128), triton.cdiv(D, 64)),
            "BLOCK_BT": 128,
            "BLOCK_D":  64,
        }

    def triton_compute_A_b(
        self,
        v_prev3: torch.Tensor,    # [B, T, D]
        I_in3: torch.Tensor,      # [B, T, D]
        *,
        use_surrogate: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Triton-fused A, b computation for forward fixed-point iteration.
        """
        p = self._triton_kernel_params(v_prev3, None)
        device = v_prev3.device

        A_out = torch.empty(p["B"], p["T"], p["D"], device=device, dtype=v_prev3.dtype)
        b_out = torch.empty_like(A_out)

        _learnable_lif_fused_A_b_kernel[p["grid"]](
            v_prev3,
            I_in3 if I_in3.is_contiguous() else I_in3.contiguous(),
            A_out, b_out,
            p["dt"], p["tau"], p["R"], p["v_rest"], p["v_th"],
            p["k"], float(self.quasi_newton_ratio),
            USE_SURROGATE=use_surrogate,
            stride_b=p["stride_b"], stride_t=p["stride_t"],
            stride_tau_t=p["stride_tau_t"],
            B=p["B"], T=p["T"], D=p["D"],
            BLOCK_BT=p["BLOCK_BT"], BLOCK_D=p["BLOCK_D"],
        )
        return A_out.contiguous(), b_out.contiguous()

    def triton_compute_A_dI(
        self,
        v_prev3: torch.Tensor,
        I_in3: torch.Tensor,
        *,
        use_surrogate: bool = False,
        temperature_override: float | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Triton-fused A, dI computation for backward adjoint.
        """
        p = self._triton_kernel_params(v_prev3, temperature_override)
        device = v_prev3.device

        A_out  = torch.empty(p["B"], p["T"], p["D"], device=device, dtype=v_prev3.dtype)
        dI_out = torch.empty_like(A_out)

        _learnable_lif_fused_A_dI_kernel[p["grid"]](
            v_prev3,
            I_in3 if I_in3.is_contiguous() else I_in3.contiguous(),
            A_out, dI_out,
            p["dt"], p["tau"], p["R"], p["v_rest"], p["v_th"],
            p["k"], p["gsr"],
            USE_SURROGATE=use_surrogate,
            stride_b=p["stride_b"], stride_t=p["stride_t"],
            stride_tau_t=p["stride_tau_t"],
            B=p["B"], T=p["T"], D=p["D"],
            BLOCK_BT=p["BLOCK_BT"], BLOCK_D=p["BLOCK_D"],
        )
        return A_out.contiguous(), dI_out.contiguous()

    def triton_accumulate_param_grads(
        self,
        v_prev3: torch.Tensor,
        I_in3: torch.Tensor,
        y3: torch.Tensor,
        *,
        use_surrogate: bool = False,
        temperature_override: float | None = None,
        param_names: list,
    ) -> list:
        """
        Compute parameter gradients by writing [B,T,D] partials via a single
        Triton kernel, then summing over appropriate dimensions:

          - tau_m   [T, D] → sum over B only  (keep T dim)
          - others  [D]    → sum over B and T

        Returns a list of gradient tensors with shapes matching each parameter.
        """
        p = self._triton_kernel_params(v_prev3, temperature_override)
        B, T, D = p["B"], p["T"], p["D"]
        device = v_prev3.device

        # ── allocate 5 output buffers [B, T, D] ──
        y_dlog_dt = torch.empty(B, T, D, device=device, dtype=torch.float32)
        y_dtau_m  = torch.empty(B, T, D, device=device, dtype=torch.float32)
        y_dR      = torch.empty(B, T, D, device=device, dtype=torch.float32)
        y_dv_rest = torch.empty(B, T, D, device=device, dtype=torch.float32)
        y_dv_th   = torch.empty(B, T, D, device=device, dtype=torch.float32)

        _learnable_lif_fused_backward_kernel[p["grid"]](
            v_prev3,
            I_in3 if I_in3.is_contiguous() else I_in3.contiguous(),
            y3 if y3.is_contiguous() else y3.contiguous(),
            y_dlog_dt, y_dtau_m, y_dR, y_dv_rest, y_dv_th,
            p["dt"], p["tau"], p["R"], p["v_rest"], p["v_th"],
            p["k"], p["gsr"],
            USE_SURROGATE=use_surrogate,
            stride_b=p["stride_b"], stride_t=p["stride_t"],
            stride_tau_t=p["stride_tau_t"],
            B=B, T=T, D=D,
            BLOCK_BT=p["BLOCK_BT"], BLOCK_D=p["BLOCK_D"],
        )

        # ── map key → raw [B,T,D] partial ──
        key_to_partial = {
            "dlog_dt":  y_dlog_dt,
            "dtau_m":   y_dtau_m,
            "dR":       y_dR,
            "dv_rest":  y_dv_rest,
            "dv_th":    y_dv_th,
        }
        name_to_key = self._param_name_to_partial_key()

        grads = []
        for name in param_names:
            key = name_to_key.get(name)
            if key is None or key not in key_to_partial:
                grads.append(None)
                continue

            partial_3d = key_to_partial[key]            # [B, T, D]

            # Determine the parameter's shape to decide reduction dims
            param = getattr(self, name, None)
            if param is not None and param.ndim == 2:
                # [T, D] parameter → sum over batch only
                grad = partial_3d.sum(dim=0)            # [T, D]
            else:
                # [D] parameter → sum over batch and time
                grad = partial_3d.sum(dim=(0, 1))       # [D]

            grads.append(grad)

        return grads
