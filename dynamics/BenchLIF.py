import time, math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import sys
sys.path.append("/gemini/code/")
sys.path.append("/gemini/code/AAAI27")
from typing import Tuple, Optional, Dict

from FidLIF.dynamics.base import BaseParallelNeuron
from FidLIF.dynamics.HodgkinHuxley import get_linear_terms_robust
from FidLIF.utils.surrogate import spike_heaviside_with_sigmoid_grad
dtype = torch.float32

class SurrogateSampling(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return torch.bernoulli(input)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output

class BenchLIFDynamics(BaseParallelNeuron):
    def __init__(self, dim: int, dt_init: float, tau: float, solver_config: dict = None, grad_scale_ratio: float = 1.0, quasi_newton_ratio: float = 1.0):
        super().__init__(dim=dim, dt_init=dt_init, solver_config=solver_config)
        self.state_size = 1

        self.log_dt = nn.Parameter(torch.ones(dim, dtype=dtype) * math.log(dt_init))

        self.tau_m  = nn.Parameter(torch.ones(dim, dtype=dtype) * tau)
        self.R      = nn.Parameter(torch.ones(dim, dtype=dtype) * 1.0)
        self.v_rest = nn.Parameter(torch.zeros(dim, dtype=dtype))

        self.v_th = nn.Parameter(torch.ones(dim, dtype=dtype) * 1.0)

        self.temperature = 5.0  # scale <= 5
        self.gumbel_temperature = 1.0
        self.grad_scale_ratio = grad_scale_ratio
        self.quasi_newton_ratio = quasi_newton_ratio
        self.register_buffer("state_lower_bound", torch.tensor([-15.0], dtype=dtype))
        self.register_buffer("state_upper_bound", torch.tensor([ 15.0], dtype=dtype))

    @property
    def dt(self):
        return torch.exp(self.log_dt)

    @torch.no_grad()
    def init_state(self, batch_size: int, device: torch.device):
        v = self.v_rest.detach().view(1, self.dim, 1).expand(batch_size, -1, -1).to(device)
        return v

    def forward_physics_step(self, x_prev: torch.Tensor, inputs_t: torch.Tensor, use_surrogate: bool = False):
        v_prev = x_prev[..., 0]       # [B,D]
        I_in   = inputs_t.squeeze(-1) # [B,D]
        dt = self.dt

        s = spike_heaviside_with_sigmoid_grad(
            v=v_prev,
            v_th=self.v_th,
            scale=float(self.temperature),
            use_surrogate=use_surrogate,  # False: STE-hard value, True: soft value
            grad_scale_ratio=self.grad_scale_ratio
        )

        v_reset = (1.0 - s) * v_prev + s * self.v_rest

        decay = torch.exp(-dt / self.tau_m)
        v_inf = self.v_rest + self.R * I_in
        v_next = v_reset * decay + v_inf * (1.0 - decay)
        return v_next.unsqueeze(-1)

    def get_linear_terms(self, x_curr: torch.Tensor, inputs: torch.Tensor, use_surrogate: bool = False):
        """
        Switchable linear terms for LIF.
        - mode="ste_newton": use jacrev-based get_linear_terms_robust (your current behavior)
        - mode="active_set": hard spike mode; ignore ds/dv; A=decay*(1-s)
        """
        mode = self.solver_config.get("linear_terms_mode", "ste_newton")

        if mode == "ste_newton":
            return get_linear_terms_robust(self, "forward_physics_step", x_curr, inputs, use_surrogate)
        if mode == "analytic_ste":
            v_prev = x_curr[..., 0]      # [B,T,D]  (这是 x_{t-1})
            I_in   = inputs.squeeze(-1)  # [B,T,D]

            dt    = self.dt.view(1,1,-1)
            tau_m = self.tau_m.view(1,1,-1)
            rho   = torch.exp(-dt / tau_m)

            v_rest = self.v_rest.view(1,1,-1)
            v_th   = self.v_th.view(1,1,-1)
            R      = self.R.view(1,1,-1)

            k = float(self.temperature)
            soft = torch.sigmoid(k * (v_prev - v_th))          # (0,1)
            s_val = soft if use_surrogate else (v_prev >= v_th).to(v_prev.dtype)
            ds = k * soft * (1.0 - soft) * self.quasi_newton_ratio  # surrogate derivative

            v_reset = (1.0 - s_val) * v_prev + s_val * v_rest
            v_inf   = v_rest + R * I_in
            v_next  = v_reset * rho + v_inf * (1.0 - rho)

            A = rho * (1.0 - s_val + (v_rest - v_prev) * ds)   # [B,T,D]
            b = v_next - A * v_prev                             # [B,T,D]

            return A.unsqueeze(-1), b.unsqueeze(-1)
        
        # --- active-set / freeze-spike ---
        B, T, D, S = x_curr.shape
        assert S == 1, f"Expected state_size=1, got S={S}"

        v_prev = x_curr[..., 0]      # [B,T,D]   this is x_{t-1} aligned with inputs[:,t]
        I_in   = inputs.squeeze(-1)  # [B,T,D]

        # broadcast params to [1,1,D]
        dt    = self.dt.view(1, 1, -1)
        tau_m = self.tau_m.view(1, 1, -1)
        decay = torch.exp(-dt / tau_m)  # rho, [1,1,D]

        v_rest = self.v_rest.view(1, 1, -1)
        v_th   = self.v_th.view(1, 1, -1)
        R      = self.R.view(1, 1, -1)

        # hard spike decision (freeze it for this linear solve)
        if not use_surrogate:
            s = (v_prev >= v_th).to(v_prev.dtype)  # [B,T,D]
        else:
            # optional: use surrogate gradient value for a "soft" active set, which can help with stability
            spike_scale = float(self.temperature)
            logits = spike_scale * (v_prev - v_th)
            s = torch.sigmoid(logits)  # [B,T,D], in (0,1)
        # linear coefficient ignoring ds/dv
        A = decay * (1.0 - s)  # [B,T,D]

        # build the consistent b from the SAME frozen s
        v_reset = (1.0 - s) * v_prev + s * v_rest
        v_inf   = v_rest + R * I_in
        v_next  = v_reset * decay + v_inf * (1.0 - decay)

        b = v_next - A * v_prev
        return A.unsqueeze(-1), b.unsqueeze(-1)
    
    def forward_physics_step_gumbel_soft(
        self,
        x_prev: torch.Tensor,
        inputs_t: torch.Tensor,
        use_surrogate: bool = True,  # 这里保留接口但实际上总是 soft
    ):
        """
        inputs_t: [..., 2]
        inputs_t[..., 0] = I_in
        inputs_t[..., 1] = g (fixed logistic noise)
        """
        v_prev = x_prev[..., 0]          # [B,D]
        I_in   = inputs_t[..., 0]        # [B,D]
        g      = inputs_t[..., 1]        # [B,D]  固定噪声(外部传入)

        dt = self.dt

        spike_scale = float(self.temperature)  # 你原来用作 sigmoid 陡峭度的 scale<=5
        temperature = float(getattr(self, "gumbel_temperature", 1.0))

        logits = spike_scale * (v_prev - self.v_th)

        s = torch.sigmoid((logits + g) / temperature)

        v_reset = (1.0 - s) * v_prev + s * self.v_rest

        decay = torch.exp(-dt / self.tau_m)
        v_inf = self.v_rest + self.R * I_in
        v_next = v_reset * decay + v_inf * (1.0 - decay)
        return v_next.unsqueeze(-1)
    
    def get_linear_terms_gumbel(self, x_curr: torch.Tensor, inputs: torch.Tensor, use_surrogate: bool = True):
        # inputs 的最后一维现在是2： [I_in, g_noise]
        return get_linear_terms_robust(self, "forward_physics_step_gumbel_soft", x_curr, inputs, use_surrogate=True)

'''    def forward(
            self,
            inputs: torch.Tensor,
            params: Optional[dict] = None,
            use_surrogate: bool = False,
            *,
            noise: Optional[torch.Tensor] = None,
            temperature: Optional[float] = None,
        ) -> torch.Tensor:
        
        x_curr = super().forward(inputs, params, use_surrogate, noise=noise, temperature=temperature)  # for consistency checks
        
        if self.solver_config.get('is_sample', False):
            return SurrogateSampling.apply(x_curr)'''
            