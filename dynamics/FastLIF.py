'''使用Triton的实现'''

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

import triton
import triton.language as tl

class SurrogateSampling(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return torch.bernoulli(input)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


@triton.jit
def _fast_lif_fused_A_b_kernel(
    v_prev_ptr, I_in_ptr,
    A_out_ptr, b_out_ptr,
    dt_ptr, tau_ptr, R_ptr, v_rest_ptr, v_th_ptr,
    k, quasi_newton_ratio,
    USE_SURROGATE: tl.constexpr,
    stride_b, stride_t,
    B, T, D,
    BLOCK_BT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """
    为 forward 固定点迭代优化。
    一次 tile 读取 → 寄存器内计算 → 写出 A, b。
    相比 PyTorch 版节省 ~10 个 [B,T,D] 中间张量的读写。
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

    # 参数
    dt     = tl.load(dt_ptr     + d_offs, mask=d_mask, other=1.0)
    tau    = tl.load(tau_ptr    + d_offs, mask=d_mask, other=1.0)
    R      = tl.load(R_ptr      + d_offs, mask=d_mask, other=0.0)
    v_rest = tl.load(v_rest_ptr + d_offs, mask=d_mask, other=0.0)
    v_th   = tl.load(v_th_ptr   + d_offs, mask=d_mask, other=0.0)

    rho = tl.exp(-dt / tau)

    # 2D tile
    base_per_row = b_idx * stride_b + t_idx * stride_t
    offs_2d = base_per_row[:, None] + d_offs[None, :]
    mask_2d = bt_mask[:, None] & d_mask[None, :]

    v = tl.load(v_prev_ptr + offs_2d, mask=mask_2d, other=0.0)
    I = tl.load(I_in_ptr   + offs_2d, mask=mask_2d, other=0.0)

    # spike surrogate
    x    = v - v_th[None, :]
    soft = tl.sigmoid(k * x)
    ds   = k * soft * (1.0 - soft) * quasi_newton_ratio

    if USE_SURROGATE:
        s_val = soft
    else:
        s_val = tl.where(v >= v_th[None, :], 1.0, 0.0)

    # 动力学
    v_reset = (1.0 - s_val) * v + s_val * v_rest[None, :]
    v_inf   = v_rest[None, :] + R[None, :] * I
    v_next  = v_reset * rho[None, :] + v_inf * (1.0 - rho[None, :])

    # A = rho * (1 - s_val + (v_rest - v) * ds)
    A_val = rho[None, :] * (1.0 - s_val + (v_rest[None, :] - v) * ds)
    tl.store(A_out_ptr + offs_2d, A_val, mask=mask_2d)

    # b = v_next - A * v_prev
    b_val = v_next - A_val * v
    tl.store(b_out_ptr + offs_2d, b_val, mask=mask_2d)

@triton.jit
def _fast_lif_fused_A_dI_kernel(
    # ── 输入 [B,T,D] ──
    v_prev_ptr,
    I_in_ptr,
    # ── 输出 [B,T,D] ──
    A_out_ptr,
    dI_out_ptr,
    # ── 神经元参数 [D] ──
    dt_ptr,          # dt = exp(log_dt)
    tau_ptr,
    R_ptr,
    v_rest_ptr,
    v_th_ptr,
    # ── 标量 ──
    k,                           # temperature (sigmoid 锐度)
    grad_scale_ratio,            # ds 缩放系数
    USE_SURROGATE: tl.constexpr, # 编译时分支，运行时零开销
    # ── strides ──
    stride_b,                    # = T * D
    stride_t,                    # = D       (stride_d = 1, contiguous)
    # ── 维度 ──
    B, T, D,
    # ── tile 大小 ──
    BLOCK_BT: tl.constexpr,      # 每个 program 处理的 (b,t) 对数
    BLOCK_D: tl.constexpr,       # 每个 program 处理的 d 维度
):
    """
    Grid: (cdiv(B*T, BLOCK_BT), cdiv(D, BLOCK_D))
    每个 program 处理一个 [BLOCK_BT, BLOCK_D] 的 tile.
    """
    pid_bt = tl.program_id(0)
    pid_d  = tl.program_id(1)

    bt_start = pid_bt * BLOCK_BT
    bt_offs  = bt_start + tl.arange(0, BLOCK_BT)   # [BLOCK_BT]
    bt_mask  = bt_offs < B * T

    d_start  = pid_d * BLOCK_D
    d_offs   = d_start + tl.arange(0, BLOCK_D)      # [BLOCK_D]
    d_mask   = d_offs < D

    # map (bt, d) to 2D offsets
    b_idx = (bt_offs // T)
    t_idx = (bt_offs % T)
    b_idx_safe = tl.minimum(b_idx, B - 1)
    t_idx_safe = tl.minimum(t_idx, T - 1)

    # load parameters
    dt     = tl.load(dt_ptr     + d_offs, mask=d_mask, other=1.0)
    tau    = tl.load(tau_ptr    + d_offs, mask=d_mask, other=1.0)
    R      = tl.load(R_ptr      + d_offs, mask=d_mask, other=0.0)
    v_rest = tl.load(v_rest_ptr + d_offs, mask=d_mask, other=0.0)
    v_th   = tl.load(v_th_ptr   + d_offs, mask=d_mask, other=0.0)

    rho = tl.exp(-dt / tau)  # [BLOCK_D]

    # build 2D offsets
    base_per_row = b_idx_safe * stride_b + t_idx_safe * stride_t  # [BLOCK_BT]
    offs_2d = base_per_row[:, None] + d_offs[None, :]              # [BLOCK_BT, BLOCK_D]
    mask_2d = bt_mask[:, None] & d_mask[None, :]

    # load tile
    v = tl.load(v_prev_ptr + offs_2d, mask=mask_2d, other=0.0)
    I = tl.load(I_in_ptr   + offs_2d, mask=mask_2d, other=0.0)

    # compute spike surrogate
    x    = v - v_th[None, :]
    soft = tl.sigmoid(k * x)                               # sigmoid
    ds   = k * soft * (1.0 - soft) * grad_scale_ratio     # sigmoid 导数

    if USE_SURROGATE:
        s_val = soft
    else:
        s_val = tl.where(v >= v_th[None, :], 1.0, 0.0)    # 硬脉冲 (STE)

    # ── 7. 计算 A = dv_{t} / dv_{t-1} ──
    #    A = rho * (1 - s_val + (v_rest - v) * ds)
    A_val = rho[None, :] * (1.0 - s_val + (v_rest[None, :] - v) * ds)
    tl.store(A_out_ptr + offs_2d, A_val, mask=mask_2d)

    # ── 8. 计算 dI = dv_t / dI_t ──
    #    dI = (1 - rho) * R
    dI_val = (1.0 - rho[None, :]) * R[None, :]
    tl.store(dI_out_ptr + offs_2d, dI_val, mask=mask_2d)


# Triton kernel for gradient accumulation

@triton.jit
def _fast_lif_fused_grad_accum_kernel(
    # ── 输入 [B,T,D] ──
    v_prev_ptr,
    I_in_ptr,
    y_ptr,                    # 伴随状态（由逆向 scan 得到）
    # ── 输出梯度累加器 [D]（需预先清零，atomic_add 写入） ──
    grad_log_dt_ptr,
    grad_tau_m_ptr,
    grad_R_ptr,
    grad_v_rest_ptr,
    grad_v_th_ptr,
    # ── 神经元参数 [D] ──
    dt_ptr,
    tau_ptr,
    R_ptr,
    v_rest_ptr,
    v_th_ptr,
    # ── 标量 ──
    k,
    grad_scale_ratio,
    USE_SURROGATE: tl.constexpr,
    # ── strides ──
    stride_b,
    stride_t,
    # ── 维度 ──
    B, T, D,
    # ── tile 大小 ──
    BLOCK_BT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """
    与 _fused_A_dI_kernel 完全相同的 tile 策略，但：
    - 多加载 y_ptr
    - 不写 A/dI → 代替做 atomic_add
    - 偏导数只存在于寄存器，不写全局内存
    """
    pid_bt = tl.program_id(0)
    pid_d  = tl.program_id(1)

    bt_start = pid_bt * BLOCK_BT
    bt_offs  = bt_start + tl.arange(0, BLOCK_BT)
    bt_mask  = bt_offs < B * T

    d_start  = pid_d * BLOCK_D
    d_offs   = d_start + tl.arange(0, BLOCK_D)
    d_mask   = d_offs < D

    b_idx = bt_offs // T
    t_idx = bt_offs % T
    b_idx_safe = tl.minimum(b_idx, B - 1)
    t_idx_safe = tl.minimum(t_idx, T - 1)

    # ── 参数 ──
    dt     = tl.load(dt_ptr     + d_offs, mask=d_mask, other=1.0)
    tau    = tl.load(tau_ptr    + d_offs, mask=d_mask, other=1.0)
    R      = tl.load(R_ptr      + d_offs, mask=d_mask, other=0.0)
    v_rest = tl.load(v_rest_ptr + d_offs, mask=d_mask, other=0.0)
    v_th   = tl.load(v_th_ptr   + d_offs, mask=d_mask, other=0.0)

    rho = tl.exp(-dt / tau)

    # ── 2D tile ──
    base_per_row = b_idx_safe * stride_b + t_idx_safe * stride_t
    offs_2d = base_per_row[:, None] + d_offs[None, :]
    mask_2d = bt_mask[:, None] & d_mask[None, :]

    v = tl.load(v_prev_ptr + offs_2d, mask=mask_2d, other=0.0)
    I = tl.load(I_in_ptr   + offs_2d, mask=mask_2d, other=0.0)
    y = tl.load(y_ptr      + offs_2d, mask=mask_2d, other=0.0)

    # ── 重算 spike surrogate（与 kernel 1 完全一样） ──
    x    = v - v_th[None, :]
    soft = tl.sigmoid(k * x)
    ds   = k * soft * (1.0 - soft) * grad_scale_ratio

    if USE_SURROGATE:
        s_val = soft
    else:
        s_val = tl.where(v >= v_th[None, :], 1.0, 0.0)

    # ── 重算中间量（只在寄存器内） ──
    v_reset = (1.0 - s_val) * v + s_val * v_rest[None, :]
    v_inf   = v_rest[None, :] + R[None, :] * I
    dv_drho = v_reset - v_inf                           # dv_next / drho

    # ── 5 个偏导数 × y ──
    # 1) dlog_dt
    drho_dlogdt = -rho[None, :] * (dt[None, :] / tau[None, :])
    dlog_dt_val = dv_drho * drho_dlogdt

    # 2) dtau_m
    drho_dtau = rho[None, :] * (dt[None, :] / (tau[None, :] * tau[None, :]))
    dtau_m_val = dv_drho * drho_dtau

    # 3) dR
    dR_val = (1.0 - rho[None, :]) * I

    # 4) dv_rest
    dv_rest_val = rho[None, :] * s_val + (1.0 - rho[None, :])

    # 5) dv_th
    dv_th_val = rho[None, :] * (v_rest[None, :] - v) * (-ds)

    # ── 沿 bt 维度求和 → [BLOCK_D] 部分和 ──
    grad_log_dt_block = tl.sum(y * dlog_dt_val,   axis=0)
    grad_tau_m_block  = tl.sum(y * dtau_m_val,    axis=0)
    grad_R_block      = tl.sum(y * dR_val,        axis=0)
    grad_v_rest_block = tl.sum(y * dv_rest_val,   axis=0)
    grad_v_th_block   = tl.sum(y * dv_th_val,     axis=0)

    # ── atomic_add 到全局累加器（多个 block 并发写入，原子加保证正确） ──
    tl.atomic_add(grad_log_dt_ptr + d_offs, grad_log_dt_block, mask=d_mask)
    tl.atomic_add(grad_tau_m_ptr  + d_offs, grad_tau_m_block,  mask=d_mask)
    tl.atomic_add(grad_R_ptr      + d_offs, grad_R_block,      mask=d_mask)
    tl.atomic_add(grad_v_rest_ptr + d_offs, grad_v_rest_block, mask=d_mask)
    tl.atomic_add(grad_v_th_ptr   + d_offs, grad_v_th_block,   mask=d_mask)


# ========== 替换 FastLIF.py 中原有的 _fast_lif_fused_grad_accum_kernel ==========

@triton.jit
def _fast_lif_fused_backward_kernel(
    # ── 输入 [B,T,D] ──
    v_prev_ptr,
    I_in_ptr,
    y_ptr,                         # 伴随状态（来自逆向 scan）
    # ── 输出 [B,T,D]（5 个偏导数 × y 的结果，之后由 PyTorch sum） ──
    y_dlog_dt_ptr,
    y_dtau_m_ptr,
    y_dR_ptr,
    y_dv_rest_ptr,
    y_dv_th_ptr,
    # ── 神经元参数 [D] ──
    dt_ptr,
    tau_ptr,
    R_ptr,
    v_rest_ptr,
    v_th_ptr,
    # ── 标量 ──
    k,
    grad_scale_ratio,
    USE_SURROGATE: tl.constexpr,
    # ── strides ──
    stride_b,
    stride_t,
    # ── 维度 ──
    B, T, D,
    # ── tile ──
    BLOCK_BT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """
    替代原来的 _fast_lif_fused_grad_accum_kernel。
    不累加到 [D]，而是输出完整 [B,T,D] 张量。
    一次读取 (v_prev, I_in, y)，寄存器内计算 5 个偏导数 × y，各写一个输出。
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

    # ── 加载参数 ──
    dt     = tl.load(dt_ptr     + d_offs, mask=d_mask, other=1.0)
    tau    = tl.load(tau_ptr    + d_offs, mask=d_mask, other=1.0)
    R      = tl.load(R_ptr      + d_offs, mask=d_mask, other=0.0)
    v_rest = tl.load(v_rest_ptr + d_offs, mask=d_mask, other=0.0)
    v_th   = tl.load(v_th_ptr   + d_offs, mask=d_mask, other=0.0)

    rho = tl.exp(-dt / tau)

    # ── 2D tile 加载 ──
    base_per_row = b_idx * stride_b + t_idx * stride_t
    offs_2d = base_per_row[:, None] + d_offs[None, :]
    mask_2d = bt_mask[:, None] & d_mask[None, :]

    v = tl.load(v_prev_ptr + offs_2d, mask=mask_2d, other=0.0)
    I = tl.load(I_in_ptr   + offs_2d, mask=mask_2d, other=0.0)
    y = tl.load(y_ptr      + offs_2d, mask=mask_2d, other=0.0)

    # ── spike surrogate ──
    x    = v - v_th[None, :]
    soft = tl.sigmoid(k * x)
    ds   = k * soft * (1.0 - soft) * grad_scale_ratio
    s_val = soft if USE_SURROGATE else tl.where(v >= v_th[None, :], 1.0, 0.0)

    # ── 中间量 ──
    v_reset = (1.0 - s_val) * v + s_val * v_rest[None, :]
    v_inf   = v_rest[None, :] + R[None, :] * I
    dv_drho = v_reset - v_inf

    # ── 5 个偏导数 × y，直接写出（零原子操作） ──
    drho_dlogdt = -rho[None, :] * (dt[None, :] / tau[None, :])
    tl.store(y_dlog_dt_ptr + offs_2d, y * dv_drho * drho_dlogdt, mask=mask_2d)

    drho_dtau = rho[None, :] * (dt[None, :] / (tau[None, :] * tau[None, :]))
    tl.store(y_dtau_m_ptr  + offs_2d, y * dv_drho * drho_dtau,   mask=mask_2d)

    tl.store(y_dR_ptr      + offs_2d, y * (1.0 - rho[None, :]) * I, mask=mask_2d)

    tl.store(y_dv_rest_ptr + offs_2d,
             y * (rho[None, :] * s_val + (1.0 - rho[None, :])), mask=mask_2d)

    tl.store(y_dv_th_ptr   + offs_2d,
             y * rho[None, :] * (v_rest[None, :] - v) * (-ds), mask=mask_2d)


class FastLIFDynamics(BaseParallelNeuron):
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
        return v # B, D, 1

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
    
    def get_linear_terms_fast_ste(
        self,
        v_prev: torch.Tensor,   # [B,T,D]  表示 v_{t-1}
        I_in: torch.Tensor,     # [B,T,D]  表示 I_t
        use_surrogate: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor]:
        '''
        改动 : 
        1. 将输入改为 v_prev 和 I_in, 以便直接计算线性项
        2. 输出形状B,T,D, 不再unsqueeze(-1), 从而减少切片操作 (*)
            (*) 原本之所以增加额外维度, 是为了兼容具有多个状态的神经元
        
        '''
        assert v_prev.dim() == 3 and I_in.dim() == 3
        B, T, D = v_prev.shape
        assert I_in.shape == (B, T, D)

        # broadcast params to [1,1,D]
        dt    = self.dt.view(1, 1, -1)
        tau_m = self.tau_m.view(1, 1, -1)
        rho   = torch.exp(-dt / tau_m)

        v_rest = self.v_rest.view(1, 1, -1)
        v_th   = self.v_th.view(1, 1, -1)
        R      = self.R.view(1, 1, -1)

        # spike value + surrogate derivative
        k = float(self.temperature)

        soft = torch.sigmoid(k * (v_prev - v_th))  # (0,1)
        s_val = soft if use_surrogate else (v_prev >= v_th).to(v_prev.dtype)

        # ds/dv used for Jacobian (STE-ish)
        ds = k * soft * (1.0 - soft) * float(self.quasi_newton_ratio)

        v_reset = (1.0 - s_val) * v_prev + s_val * v_rest
        v_inf   = v_rest + R * I_in
        v_next  = v_reset * rho + v_inf * (1.0 - rho)

        A = rho * (1.0 - s_val + (v_rest - v_prev) * ds)  # [B,T,D]
        b = v_next - A * v_prev                             # [B,T,D]
        return A, b # [B,T,D]
    
    def get_linear_terms(self, x_curr: torch.Tensor, inputs: torch.Tensor, use_surrogate: bool = False):
        '''
        old api
        '''
        
        # x_curr: [B,T,D,1]  inputs: [B,T,D,1]
        assert x_curr.dim() == 4 and x_curr.shape[-1] == 1
        assert inputs.dim() == 4 and inputs.shape[-1] == 1

        v_prev = x_curr[..., 0]     # [B,T,D]
        I_in   = inputs[..., 0]     # [B,T,D]

        A, b = self.get_linear_terms_fast_ste(v_prev, I_in, use_surrogate=use_surrogate)
        return A.unsqueeze(-1), b.unsqueeze(-1)  # -> [B,T,D,1]
    
    def get_local_terms_and_partials(
        self,
        v_prev3: torch.Tensor,      # [B,T,D]  == v_{t-1} (aligned)
        I_in3: torch.Tensor,        # [B,T,D]  == I_t
        *,
        use_surrogate: bool = False,
        temperature_override: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Returns a dict of local terms/partials, all shaped [B,T,D]:
        - A: dv_t / dv_{t-1}
        - dI: dv_t / dI_t
        - dlog_dt: dv_t / d(log_dt)
        - dtau_m: dv_t / d(tau_m)
        - dR: dv_t / dR
        - dv_rest: dv_t / d(v_rest)
        - dv_th: dv_t / d(v_th)

        Notes:
        - Uses STE-style: value uses hard/soft controlled by use_surrogate,
            but derivative uses sigmoid'(k*(v_prev-v_th)) where k = temperature.
        - No grad_scale_ratio, no quasi_newton_ratio.
        """
        assert v_prev3.dim() == 3 and I_in3.dim() == 3
        assert v_prev3.shape == I_in3.shape
        B, T, D = v_prev3.shape
        assert D == self.dim, f"D mismatch: v_prev3 D={D}, self.dim={self.dim}"

        # broadcast params to [1,1,D]
        dt = self.dt.view(1, 1, -1)           # dt = exp(log_dt), [1,1,D]
        tau = self.tau_m.view(1, 1, -1)       # [1,1,D]
        rho = torch.exp(-dt / tau)            # [1,1,D]

        v_rest = self.v_rest.view(1, 1, -1)   # [1,1,D]
        v_th   = self.v_th.view(1, 1, -1)     # [1,1,D]
        R      = self.R.view(1, 1, -1)        # [1,1,D]

        k = float(self.temperature if temperature_override is None else temperature_override)

        # soft for derivative; value uses hard unless use_surrogate=True
        x = v_prev3 - v_th
        soft = torch.sigmoid(k * x)                               # [B,T,D]
        ds = k * soft * (1.0 - soft) * self.grad_scale_ratio                              # [B,T,D]  (surrogate derivative)

        if use_surrogate:
            s_val = soft                                          # [B,T,D]
        else:
            s_val = (v_prev3 >= v_th).to(v_prev3.dtype)           # [B,T,D]

        # dynamics
        v_reset = (1.0 - s_val) * v_prev3 + s_val * v_rest        # [B,T,D]
        v_inf   = v_rest + R * I_in3                              # [B,T,D]
        v_next  = v_reset * rho + v_inf * (1.0 - rho)             # [B,T,D]

        # A = dv_next/dv_prev
        A = rho * (1.0 - s_val + (v_rest - v_prev3) * ds)         # [B,T,D]

        # ---- local partials ----
        # d(v_next)/dI = (1-rho)*R
        dI = (1.0 - rho) * R                                      # [1,1,D] broadcasts to [B,T,D]
        dI = dI.expand(B, T, D)

        # d(v_next)/dR = (1-rho)*I
        dR = (1.0 - rho) * I_in3                                  # [B,T,D]

        # d(v_next)/d(v_rest) = rho*s_val + (1-rho)
        dv_rest = rho * s_val + (1.0 - rho)                       # [B,T,D]

        # d(v_next)/d(v_th) : only through s, and ds/dv_th = -ds
        # v_next = rho*v_prev + ... + rho*(v_rest - v_prev)*s_val + ...
        # => dv/dv_th = rho*(v_rest - v_prev)*(-ds)
        dv_th = rho * (v_rest - v_prev3) * (-ds)                  # [B,T,D]

        # For log_dt and tau_m, use: v_next = v_inf + rho*(v_reset - v_inf)
        dv_drho = (v_reset - v_inf)                               # [B,T,D]

        # drho/dlog_dt = drho/ddt * ddt/dlog_dt
        # rho = exp(-dt/tau) -> drho/ddt = -rho/tau ; ddt/dlog_dt = dt
        drho_dlogdt = -rho * (dt / tau)                           # [1,1,D]
        dlog_dt = dv_drho * drho_dlogdt                            # [B,T,D]

        # drho/dtau = rho * dt / tau^2
        drho_dtau = rho * (dt / (tau * tau))                      # [1,1,D]
        dtau_m = dv_drho * drho_dtau                               # [B,T,D]

        return {
            "A": A,
            "dI": dI,
            "dlog_dt": dlog_dt,
            "dtau_m": dtau_m,
            "dR": dR,
            "dv_rest": dv_rest,
            "dv_th": dv_th,
            # (可选调试) "v_next": v_next, "soft": soft, "ds": ds, "s_val": s_val, "rho": rho.expand(B,T,D)
        }
        

    def _param_name_to_partial_key(self) -> dict[str, str]:
        """FastLIF 的参数 → 偏导数 key 映射"""
        return {
            "log_dt":  "dlog_dt",
            "tau_m":   "dtau_m",
            "R":       "dR",
            "v_rest":  "dv_rest",
            "v_th":    "dv_th",
        }

    # ── 内部 helper：一次提取所有 kernel 共享参数 ──
    def _triton_kernel_params(self, v_prev3, temperature_override):
        """返回 dict，避免两个 Triton 方法重复计算 self.dt / grid 等"""
        B, T, D = v_prev3.shape
        return {
            "B": B, "T": T, "D": D,
            "dt":     self.dt.data,             # torch.exp(log_dt)，只算一次
            "tau":    self.tau_m.data,
            "R":      self.R.data,
            "v_rest": self.v_rest.data,
            "v_th":   self.v_th.data,
            "k":      float(self.temperature if temperature_override is None
                            else temperature_override),
            "gsr":    float(self.grad_scale_ratio),
            "stride_b": T * D,
            "stride_t": D,
            "grid":     (triton.cdiv(B * T, 128), triton.cdiv(D, 64)),
            "BLOCK_BT": 128,
            "BLOCK_D":  64,
        }

    def triton_compute_A_dI(
        self,
        v_prev3: torch.Tensor,
        I_in3: torch.Tensor,
        *,
        use_surrogate: bool = False,
        temperature_override: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Triton 融合版：一次 kernel 调用算出 A 和 dI"""
        p = self._triton_kernel_params(v_prev3, temperature_override)
        device = v_prev3.device

        A_out  = torch.empty(p["B"], p["T"], p["D"],
                             device=device, dtype=v_prev3.dtype)
        dI_out = torch.empty_like(A_out)

        _fast_lif_fused_A_dI_kernel[p["grid"]](
            v_prev3,
            I_in3 if I_in3.is_contiguous() else I_in3.contiguous(),
            A_out, dI_out,
            p["dt"], p["tau"], p["R"], p["v_rest"], p["v_th"],
            p["k"], p["gsr"],
            USE_SURROGATE=use_surrogate,
            stride_b=p["stride_b"], stride_t=p["stride_t"],
            B=p["B"], T=p["T"], D=p["D"],
            BLOCK_BT=p["BLOCK_BT"], BLOCK_D=p["BLOCK_D"],
        )
        return A_out, dI_out


    def triton_accumulate_param_grads(
        self,
        v_prev3: torch.Tensor,
        I_in3: torch.Tensor,
        y3: torch.Tensor,
        *,
        use_surrogate: bool = False,
        temperature_override: float | None = None,
        param_names: list[str],
    ) -> list[torch.Tensor | None]:
        """
        atomic_add 版本：直接累加到 [D]，零 [B,T,D] 输出张量。
        """
        p = self._triton_kernel_params(v_prev3, temperature_override)
        D = p["D"]
        device = v_prev3.device

        # 5 个 [D] 向量 → 5×128×4 = 2.5KB，不是 5×64MB！
        g_log_dt = torch.zeros(D, device=device, dtype=torch.float32)
        g_tau_m  = torch.zeros(D, device=device, dtype=torch.float32)
        g_R      = torch.zeros(D, device=device, dtype=torch.float32)
        g_v_rest = torch.zeros(D, device=device, dtype=torch.float32)
        g_v_th   = torch.zeros(D, device=device, dtype=torch.float32)

        _fast_lif_fused_grad_accum_kernel[p["grid"]](
            v_prev3,
            I_in3 if I_in3.is_contiguous() else I_in3.contiguous(),
            y3 if y3.is_contiguous() else y3.contiguous(),
            g_log_dt, g_tau_m, g_R, g_v_rest, g_v_th,
            p["dt"], p["tau"], p["R"], p["v_rest"], p["v_th"],
            p["k"], p["gsr"],
            USE_SURROGATE=use_surrogate,
            stride_b=p["stride_b"], stride_t=p["stride_t"],
            B=p["B"], T=p["T"], D=p["D"],
            BLOCK_BT=p["BLOCK_BT"], BLOCK_D=p["BLOCK_D"],
        )

        key_to_tensor = {
            "dlog_dt": g_log_dt, "dtau_m": g_tau_m,
            "dR": g_R, "dv_rest": g_v_rest, "dv_th": g_v_th,
        }
        name_to_key = self._param_name_to_partial_key()
        return [key_to_tensor.get(name_to_key.get(n)) for n in param_names]
    
    
    def triton_compute_A_b(
        self,
        v_prev3: torch.Tensor,    # [B,T,D]
        I_in3: torch.Tensor,      # [B,T,D]
        *,
        use_surrogate: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        
        """
        Triton 融合版 get_linear_terms_fast_ste.
        Forward 固定点迭代中调用，每轮节省 ~10 个中间张量。
        """
        
        p = self._triton_kernel_params(v_prev3, None)  # forward 不需要 temperature_override
        device = v_prev3.device

        A_out = torch.empty(p["B"], p["T"], p["D"], device=device, dtype=v_prev3.dtype)
        b_out = torch.empty_like(A_out)

        _fast_lif_fused_A_b_kernel[p["grid"]](
            v_prev3,
            I_in3 if I_in3.is_contiguous() else I_in3.contiguous(),
            A_out, b_out,
            p["dt"], p["tau"], p["R"], p["v_rest"], p["v_th"],
            p["k"], float(self.quasi_newton_ratio),
            USE_SURROGATE=use_surrogate,
            stride_b=p["stride_b"], stride_t=p["stride_t"],
            B=p["B"], T=p["T"], D=p["D"],
            BLOCK_BT=p["BLOCK_BT"], BLOCK_D=p["BLOCK_D"],
        )
        return A_out, b_out