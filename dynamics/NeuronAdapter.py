from csv import writer
import csv
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import random
import torch._dynamo
torch._dynamo.config.suppress_errors = True  

import torchvision
from torchvision import transforms
from spikingjelly.activation_based import neuron, functional, surrogate, layer
from torch.utils.tensorboard import SummaryWriter
import os
import time
import argparse
from torch.cuda import amp
import sys
import datetime
from torch.utils.data.dataloader import default_collate
from torchvision.transforms import autoaugment, transforms
from torchvision.transforms.functional import InterpolationMode
from torch import Tensor
from typing import Tuple
import sys
sys.path.append("/gemini/code/AAAI27")
from FidLIF.dynamics.BenchLIF import BenchLIFDynamics
from FidLIF.utils.surrogate import spike_heaviside_with_sigmoid_grad
from FidLIF.dynamics.inpdepFastLIF import InpdepFastLIFDynamics, FastConvParamGenerator
from FidLIF.solvers.inpdep_fast_implicit import InpdepFastImplicitSolver
class SurrogateSigmoid_learnable_alpha(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, alpha):
        ctx.save_for_backward(input)
        ctx.alpha = alpha
        sgax = (input * ctx.alpha).sigmoid_()
        return sgax

    @staticmethod
    def backward(ctx, grad_output):
        sgax = (ctx.saved_tensors[0] * ctx.alpha / 3).sigmoid_()
        tmp = grad_output * (1.0 - sgax) * sgax
        grad_x = tmp * ctx.alpha / 3
        grad_alpha = tmp * ctx.saved_tensors[0]
        return grad_x, grad_alpha


class SurrogateSampling(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return torch.bernoulli(input)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output

class SurrogateSigmoid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, alpha):
        ctx.save_for_backward(input)
        ctx.alpha = alpha
        sgax = (input * ctx.alpha).sigmoid_()
        return sgax

    @staticmethod
    def backward(ctx, grad_output):
        alpha_back = torch.max(torch.tensor([1, ctx.alpha / 3]))
        sgax = (ctx.saved_tensors[0] * alpha_back).sigmoid_()
        tmp = grad_output * (1.0 - sgax) * sgax
        grad_x = tmp * alpha_back
        return grad_x, None

class BenchLIFSoftImplicitAdapter(nn.Module):
    """
    训练/推理：并行 implicit solver + soft implicit (use_surrogate=True in dynamics)
    step_test：真实 serial physics_step + hard spike (heaviside)
    输入:  [B,T,D] 或 [B,T,D,*S]
    输出:  spike 同形状
    """
    def __init__(self, dim: int, dt_init: float = 1.0,
                 temperature: float = 12.0, tau=1.444, 
                 temp_sche=False, iter_method='analytic_ste', 
                 is_sample=False, output_spike_hard=True, step_out_spike_hard=False,
                 schedule_method='enlarge',
                 max_iter=3,
                 tol=1e-3,
                 quasi_newton_ratio=1.0,
                 grad_scale_ratio=1.0):
        super().__init__()

        solver_config = {
            "mode": "implicit",
            "max_iter": max_iter,
            "tol": tol,
            "beta": 1.0,
            "linear_terms_mode": iter_method,

            "record_history": False,
            "monitor_spikes": False,
            "store_state_history": False,
            "record_linear_terms_norm": False,
            "store_spikes_last_n": 0,
            'method': 'picard'
        }

        self.core = BenchLIFDynamics(dim=dim, dt_init=dt_init, tau=tau, solver_config=solver_config,
                                     grad_scale_ratio=grad_scale_ratio, quasi_newton_ratio=quasi_newton_ratio)
        self.core.temperature = float(temperature)
        if temp_sche:
            self.core.temperature_schedule = [1,1,3] if schedule_method=='enlarge' else [6,6,6]
            self.final_temperature = temperature

        self.force_step_hard = False
        self.is_sample = is_sample
        self.output_spike_hard = output_spike_hard
        self.step_out_spike_hard = step_out_spike_hard
        self.temp_sche = temp_sche
        self.grad_scale_ratio = grad_scale_ratio
        self.quasi_newton_ratio = quasi_newton_ratio
        
    def _pack(self, x: torch.Tensor):
        # x: [B,T,D] or [B,T,D,*S]  -> packed: [B*,T,D,1]
        if x.dim() == 3:
            B, T, D = x.shape
            packed = x.unsqueeze(-1)   # [B,T,D,1]
            meta = (B, T, D, None)
            return packed, meta

        B, T, D = x.shape[0], x.shape[1], x.shape[2]
        spatial = x.shape[3:]
        P = math.prod(spatial)

        x4 = x.reshape(B, T, D, P)                  # [B,T,D,P]
        packed = x4.permute(0, 3, 1, 2).reshape(B * P, T, D, 1)  # [B*P,T,D,1]
        meta = (B, T, D, spatial)
        return packed, meta

    def _unpack(self, y: torch.Tensor, meta):
        # y: [B*,T,D] -> [B,T,D] or [B,T,D,*S]
        B, T, D, spatial = meta
        if spatial is None:
            return y  # [B,T,D]
        P = math.prod(spatial)
        y4 = y.reshape(B, P, T, D).permute(0, 2, 3, 1)  # [B,T,D,P]
        return y4.reshape(B, T, D, *spatial)

    def _forward_step_hard(self, packed_inputs: torch.Tensor, use_surrogate=False):
        # packed_inputs: [B*,T,D,1]
        B2, T, D, _ = packed_inputs.shape
        v = self.core.init_state(B2, packed_inputs.device)  # [B*,D,1]
        spikes = []

        for t in range(T):
            # s = (v[..., 0] >= self.core.v_th).to(v.dtype)   # hard heaviside
            # spikes.append(s)
            v = self.core.forward_physics_step(v, packed_inputs[:, t], use_surrogate=use_surrogate)
            s = (v[..., 0] >= self.core.v_th).to(v.dtype)   # hard heaviside
            s_with_grad = SurrogateSigmoid.apply(v[..., 0] - self.core.v_th, float(self.core.temperature))
            # ste
            s = s_with_grad + (s - s_with_grad).detach()  # 反向传播用 sigmoid 的梯度，值是硬的
            spikes.append(s)
        return torch.stack(spikes, dim=1)  # [B*,T,D]

    def forward(self, x: torch.Tensor):
        packed, meta = self._pack(x)

        if getattr(self, "force_step_hard", False):
            spk = self._forward_step_hard(packed, use_surrogate= not self.step_out_spike_hard)  # hard serial
            return self._unpack(spk, meta)

        # 并行 implicit + “soft implicit”：dynamics 内部用 soft spike 值参与 reset
        states = self.core(packed, use_surrogate=True)   # [B*,T,D,1]
        v = states[..., 0]                               # [B*,T,D]

        # 输出 spike 用 hard heaviside（值是硬的；梯度走 sigmoid）
        
        #0409 修改, 不再用我们的 -> 0506修改，用回我们的
        spk = spike_heaviside_with_sigmoid_grad(
            v=v,
            v_th=self.core.v_th,
            scale=float(self.core.temperature) if not self.temp_sche else float(self.final_temperature),  # 如果有 schedule 就用最终 temperature 来计算 spike 梯度，否则用当前 temperature
            use_surrogate=not self.output_spike_hard,  # 如果 output_spike_hard 是 True 就不使用 surrogate，直接输出硬 spike；如果是 False 就用 surrogate 输出软 spike
            grad_scale_ratio=self.grad_scale_ratio
        )
        
        if self.is_sample:
            spk = SurrogateSampling.apply(spk)
        return self._unpack(spk, meta)



from FidLIF.dynamics.FastLIF import FastLIFDynamics
from FidLIF.dynamics.LearnableFastLIF import LearnableFastLIFDynamics
from FidLIF.dynamics.SimplifiedLearnableFastLIF import SimplifiedLearnableFastLIFDynamics
class LearnableFastLIFAdapter(nn.Module):
    """
    训练/推理：并行 FastImplicitSolver (Triton加速) + per-timestep learnable tau_m [T,D]
    step_test：真实 serial physics_step + hard spike (heaviside)
    输入:  [B,T,D] 或 [B,T,D,*S]
    输出:  spike 同形状

    相比 FastLIFAdapter，tau_m 是 [T,D] 而非 [D]，每个 timestep 有独立的 decay。
    """
    def __init__(self, dim: int, T: int, dt_init: float = 1.0,
                 temperature: float = 12.0, tau=1.444,
                 temp_sche=False, iter_method='analytic_ste',
                 is_sample=False, output_spike_hard=True, step_out_spike_hard=False,
                 schedule_method='enlarge',
                 max_iter=3,
                 tol=1e-3,
                 quasi_newton_ratio=1.0,
                 grad_scale_ratio=1.0, mem_output=False):
        super().__init__()
        self.mem_output = mem_output
        solver_config = {
            "mode": "fast",                 # ★ 使用 Triton 加速的 FastImplicitSolver
            "max_iter": max_iter,
            "tol": tol,
            "beta": 1.0,
            "linear_terms_mode": iter_method,
            "record_history": False,
            "monitor_spikes": False,
            "store_state_history": False,
            "record_linear_terms_norm": False,
            "store_spikes_last_n": 0,
            'method': 'picard'
        }

        self.core = LearnableFastLIFDynamics(
            dim=dim, T=T, dt_init=dt_init, tau_init=tau,
            solver_config=solver_config,
            grad_scale_ratio=grad_scale_ratio,
            quasi_newton_ratio=quasi_newton_ratio,
        )
        self.core.temperature = float(temperature)
        if temp_sche:
            self.core.temperature_schedule = [1,1,3] if schedule_method=='enlarge' else [6,6,6]
            self.final_temperature = temperature

        self.force_step_hard = False
        self.is_sample = is_sample
        self.output_spike_hard = output_spike_hard
        self.step_out_spike_hard = step_out_spike_hard
        self.temp_sche = temp_sche
        self.grad_scale_ratio = grad_scale_ratio
        self.quasi_newton_ratio = quasi_newton_ratio

    def _pack(self, x: torch.Tensor):
        if x.dim() == 3:
            B, T, D = x.shape
            packed = x.unsqueeze(-1)
            meta = (B, T, D, None)
            return packed, meta

        B, T, D = x.shape[0], x.shape[1], x.shape[2]
        spatial = x.shape[3:]
        P = math.prod(spatial)

        x4 = x.reshape(B, T, D, P)
        packed = x4.permute(0, 3, 1, 2).reshape(B * P, T, D, 1)
        meta = (B, T, D, spatial)
        return packed, meta

    def _unpack(self, y: torch.Tensor, meta):
        B, T, D, spatial = meta
        if spatial is None:
            return y
        P = math.prod(spatial)
        y4 = y.reshape(B, P, T, D).permute(0, 2, 3, 1)
        return y4.reshape(B, T, D, *spatial)

    def _forward_step_hard(self, packed_inputs: torch.Tensor, use_surrogate=False):
        B2, T, D, _ = packed_inputs.shape
        v = self.core.init_state(B2, packed_inputs.device)
        spikes = []

        for t in range(T):
            # ★ 传入 t 以使用当前 timestep 的 tau_m[t]
            v = self.core.forward_physics_step(v, packed_inputs[:, t], use_surrogate=use_surrogate, t=t)
            s = (v[..., 0] >= self.core.v_th).to(v.dtype)
            s_with_grad = SurrogateSigmoid.apply(v[..., 0] - self.core.v_th, float(self.core.temperature))
            s = s_with_grad + (s - s_with_grad).detach()
            spikes.append(s)
        return torch.stack(spikes, dim=1)

    def forward(self, x: torch.Tensor):
        packed, meta = self._pack(x)

        if getattr(self, "force_step_hard", False):
            spk = self._forward_step_hard(packed, use_surrogate=not self.step_out_spike_hard)
            return self._unpack(spk, meta)

        # 并行 FastImplicitSolver + soft implicit
        states = self.core(packed, use_surrogate=True)
        v = states[..., 0]

        spk = spike_heaviside_with_sigmoid_grad(
            v=v,
            v_th=self.core.v_th,
            scale=float(self.core.temperature) if not self.temp_sche else float(self.final_temperature),
            use_surrogate=not self.output_spike_hard,
            grad_scale_ratio=self.grad_scale_ratio
        )

        if self.is_sample:
            spk = SurrogateSampling.apply(spk)
        return self._unpack(spk, meta)


class SimplifiedLearnableFastLIFAdapter(nn.Module):
    """
    训练/推理：并行 FastImplicitSolver (Triton加速) + direct per-timestep decay logit_rho [T,D]
    step_test：真实 serial physics_step + hard spike (heaviside)
    输入:  [B,T,D] 或 [B,T,D,*S]
    输出:  spike 同形状

    相比 LearnableFastLIFAdapter，使用 sigmoid(logit_rho) 直接参数化衰减，
    而非 exp(-dt/tau_m)。梯度流动更通畅。
    """
    def __init__(self, dim: int, T: int, dt_init: float = 1.0,
                 temperature: float = 12.0, tau=1.444,
                 temp_sche=False, iter_method='analytic_ste',
                 is_sample=False, output_spike_hard=True, step_out_spike_hard=False,
                 schedule_method='enlarge',
                 max_iter=3,
                 tol=1e-3,
                 quasi_newton_ratio=1.0,
                 grad_scale_ratio=1.0):
        super().__init__()

        solver_config = {
            "mode": "fast",
            "max_iter": max_iter,
            "tol": tol,
            "beta": 1.0,
            "linear_terms_mode": iter_method,
            "record_history": False,
            "monitor_spikes": False,
            "store_state_history": False,
            "record_linear_terms_norm": False,
            "store_spikes_last_n": 0,
            'method': 'picard'
        }

        # Map tau → rho_init for backward-compatible initialization
        rho_init = math.exp(-1.0 / tau)

        self.core = SimplifiedLearnableFastLIFDynamics(
            dim=dim, T=T, dt_init=dt_init, rho_init=rho_init,
            solver_config=solver_config,
            grad_scale_ratio=grad_scale_ratio,
            quasi_newton_ratio=quasi_newton_ratio,
        )
        self.core.temperature = float(temperature)
        if temp_sche:
            self.core.temperature_schedule = [1,1,3] if schedule_method=='enlarge' else [6,6,6]
            self.final_temperature = temperature

        self.force_step_hard = False
        self.is_sample = is_sample
        self.output_spike_hard = output_spike_hard
        self.step_out_spike_hard = step_out_spike_hard
        self.temp_sche = temp_sche
        self.grad_scale_ratio = grad_scale_ratio
        self.quasi_newton_ratio = quasi_newton_ratio

    def _pack(self, x: torch.Tensor):
        if x.dim() == 3:
            B, T, D = x.shape
            packed = x.unsqueeze(-1)
            meta = (B, T, D, None)
            return packed, meta

        B, T, D = x.shape[0], x.shape[1], x.shape[2]
        spatial = x.shape[3:]
        P = math.prod(spatial)

        x4 = x.reshape(B, T, D, P)
        packed = x4.permute(0, 3, 1, 2).reshape(B * P, T, D, 1)
        meta = (B, T, D, spatial)
        return packed, meta

    def _unpack(self, y: torch.Tensor, meta):
        B, T, D, spatial = meta
        if spatial is None:
            return y
        P = math.prod(spatial)
        y4 = y.reshape(B, P, T, D).permute(0, 2, 3, 1)
        return y4.reshape(B, T, D, *spatial)

    def _forward_step_hard(self, packed_inputs: torch.Tensor, use_surrogate=False):
        B2, T, D, _ = packed_inputs.shape
        v = self.core.init_state(B2, packed_inputs.device)
        spikes = []

        for t in range(T):
            v = self.core.forward_physics_step(v, packed_inputs[:, t], use_surrogate=use_surrogate, t=t)
            s = (v[..., 0] >= self.core.v_th).to(v.dtype)
            s_with_grad = SurrogateSigmoid.apply(v[..., 0] - self.core.v_th, float(self.core.temperature))
            s = s_with_grad + (s - s_with_grad).detach()
            spikes.append(s)
        return torch.stack(spikes, dim=1)

    def forward(self, x: torch.Tensor):
        packed, meta = self._pack(x)

        if getattr(self, "force_step_hard", False):
            spk = self._forward_step_hard(packed, use_surrogate=not self.step_out_spike_hard)
            return self._unpack(spk, meta)

        # 并行 FastImplicitSolver + soft implicit
        states = self.core(packed, use_surrogate=True)
        v = states[..., 0]

        spk = spike_heaviside_with_sigmoid_grad(
            v=v,
            v_th=self.core.v_th,
            scale=float(self.core.temperature) if not self.temp_sche else float(self.final_temperature),
            use_surrogate=not self.output_spike_hard,
            grad_scale_ratio=self.grad_scale_ratio
        )

        if self.is_sample:
            spk = SurrogateSampling.apply(spk)
        return self._unpack(spk, meta)


class FastLIFAdapter(nn.Module):
    """
    训练/推理：并行 FastImplicitSolver (Triton加速) + soft implicit (use_surrogate=True in dynamics)
    step_test：真实 serial physics_step + hard spike (heaviside)
    输入:  [B,T,D] 或 [B,T,D,*S]
    输出:  spike 同形状
    """
    def __init__(self, dim: int, dt_init: float = 1.0,
                 temperature: float = 12.0, tau=1.444, 
                 temp_sche=False, iter_method='analytic_ste', 
                 is_sample=False, output_spike_hard=True, step_out_spike_hard=False,
                 schedule_method='enlarge',
                 max_iter=3,
                 tol=1e-3,
                 quasi_newton_ratio=1.0,
                 grad_scale_ratio=1.0):
        super().__init__()

        solver_config = {
            "mode": "fast",                 # ★ 使用 Triton 加速的 FastImplicitSolver
            "max_iter": max_iter,
            "tol": tol,
            "beta": 1.0,
            "linear_terms_mode": iter_method,
            "record_history": False,
            "monitor_spikes": False,
            "store_state_history": False,
            "record_linear_terms_norm": False,
            "store_spikes_last_n": 0,
            'method': 'picard'
        }

        self.core = FastLIFDynamics(dim=dim, dt_init=dt_init, tau=tau, solver_config=solver_config,
                                     grad_scale_ratio=grad_scale_ratio, quasi_newton_ratio=quasi_newton_ratio)
        self.core.temperature = float(temperature)
        if temp_sche:
            self.core.temperature_schedule = [1,1,3] if schedule_method=='enlarge' else [6,6,6]
            self.final_temperature = temperature

        self.force_step_hard = False
        self.is_sample = is_sample
        self.output_spike_hard = output_spike_hard
        self.step_out_spike_hard = step_out_spike_hard
        self.temp_sche = temp_sche
        self.grad_scale_ratio = grad_scale_ratio
        self.quasi_newton_ratio = quasi_newton_ratio
        
    def _pack(self, x: torch.Tensor):
        if x.dim() == 3:
            B, T, D = x.shape
            packed = x.unsqueeze(-1)
            meta = (B, T, D, None)
            return packed, meta

        B, T, D = x.shape[0], x.shape[1], x.shape[2]
        spatial = x.shape[3:]
        P = math.prod(spatial)

        x4 = x.reshape(B, T, D, P)
        packed = x4.permute(0, 3, 1, 2).reshape(B * P, T, D, 1)
        meta = (B, T, D, spatial)
        return packed, meta

    def _unpack(self, y: torch.Tensor, meta):
        B, T, D, spatial = meta
        if spatial is None:
            return y
        P = math.prod(spatial)
        y4 = y.reshape(B, P, T, D).permute(0, 2, 3, 1)
        return y4.reshape(B, T, D, *spatial)

    def _forward_step_hard(self, packed_inputs: torch.Tensor, use_surrogate=False):
        B2, T, D, _ = packed_inputs.shape
        v = self.core.init_state(B2, packed_inputs.device)
        spikes = []

        for t in range(T):
            v = self.core.forward_physics_step(v, packed_inputs[:, t], use_surrogate=use_surrogate)
            s = (v[..., 0] >= self.core.v_th).to(v.dtype)
            s_with_grad = SurrogateSigmoid.apply(v[..., 0] - self.core.v_th, float(self.core.temperature))
            s = s_with_grad + (s - s_with_grad).detach()
            spikes.append(s)
        return torch.stack(spikes, dim=1)

    def forward(self, x: torch.Tensor):
        packed, meta = self._pack(x)

        if getattr(self, "force_step_hard", False):
            spk = self._forward_step_hard(packed, use_surrogate=not self.step_out_spike_hard)
            return self._unpack(spk, meta)

        # 并行 FastImplicitSolver + soft implicit
        states = self.core(packed, use_surrogate=True)
        v = states[..., 0]

        spk = spike_heaviside_with_sigmoid_grad(
            v=v,
            v_th=self.core.v_th,
            scale=float(self.core.temperature) if not self.temp_sche else float(self.final_temperature),
            use_surrogate=not self.output_spike_hard,
            grad_scale_ratio=self.grad_scale_ratio
        )
        
        if self.is_sample:
            spk = SurrogateSampling.apply(spk)
        return self._unpack(spk, meta)


class InpdepFastLIFAdapter(nn.Module):
    """
    Input-dependent FastLIF: tau and R are generated from input via
    Mamba-style conv+MLP (FastConvParamGenerator).

    Two modes:
      - Parallel:  implicit solver (InpdepFastImplicitSolver) with Triton scan
      - Serial:    step-by-step BPTT (force_step_hard=True) for eval

    Interface compatible with FastLIFAdapter / LearnableFastLIFAdapter.
    """
    def __init__(self, dim: int, dt_init: float = 1.0,
                 temperature: float = 12.0, tau=1.444,
                 temp_sche=False, is_sample=False, output_spike_hard=True,
                 step_out_spike_hard=False, schedule_method='enlarge',
                 max_iter=3, tol=1e-3,
                 quasi_newton_ratio=1.0, grad_scale_ratio=0.33,
                 d_inner=None, d_inner_ratio=None,
                 kernel_size=4,
                 tau_min=0.1, tau_max=6.0, R_min=1.0, R_max=1.2,
                 grad_scale=0.1, v_th_init=1.0, trainable_v_th=True, mem_output=False,
                 spatial_pool=False, use_ln=False, normalize_by_fan_in=False, mamba_order=False,
                 decouple_tau_R=False, detach_I_for_params=False, input_dependent=True):
        """
        spatial_pool: 若为 True，param_gen 前对 H,W 空间维度做 mean pooling，
                      使 tau 和 R 为 [B,T,D]（跨空间共享），而非 [B*H*W,T,D]。
                      默认 False 以对齐原始实现。
        decouple_tau_R: 若为 True，tau 和 R 各自使用独立的 FastConvParamGenerator，
                        不再共享前端网络。默认 False。
        detach_I_for_params: 若为 True，在输入 param_gen 前 detach I，切断 I 通过
                             tau/R 生成的梯度路径，仅保留 I 直接参与神经元动力学的梯度。
                             默认 False。
        input_dependent: 若为 True（默认），使用 FastConvParamGenerator 根据输入生成
                         tau 和 R。若为 False，完全消融 input-dependent 模块，
                         tau/R 仅由 base_tau/base_R 决定，且不创建 param_gen 节省显存。
        """
        super().__init__()

        solver_config = {
            "mode": "fast",
            "max_iter": max_iter,
            "tol": tol,
            "beta": 1.0,
            "linear_terms_mode": "analytic_ste",
            "record_history": False,
            "monitor_spikes": False,
            "store_state_history": False,
            "record_linear_terms_norm": False,
            "store_spikes_last_n": 0,
            'method': 'picard'
        }

        tau_init = tau  # maps directly: baseline time constant
        R_init = 1.0

        self.core = InpdepFastLIFDynamics(
            dim=dim, dt_init=dt_init, tau_init=tau_init, R_init=R_init,
            tau_min=tau_min, tau_max=tau_max, R_min=R_min, R_max=R_max,
            solver_config=solver_config,
            grad_scale_ratio=grad_scale_ratio,
            quasi_newton_ratio=quasi_newton_ratio,
            v_th_init=v_th_init, trainable_vth=trainable_v_th
        )
        self.core.temperature = float(temperature)
        if temp_sche:
            self.core.temperature_schedule = [1, 1, 3] if schedule_method == 'enlarge' else [6, 6, 6]
            self.final_temperature = temperature

        if d_inner is not None:
            pass  # 显式指定, 直接使用
        elif d_inner_ratio is not None:
            d_inner = max(int(dim * d_inner_ratio), 4)  # 至少 4
        else:
            d_inner = dim * 2  # 默认: 倒置瓶颈 (原行为)
        
        self.decouple_tau_R = decouple_tau_R
        self.detach_I_for_params = detach_I_for_params
        self.input_dependent = input_dependent

        if not input_dependent:
            # 消融：不创建任何 param_gen，tau/R 仅由 base_tau/base_R 决定
            self.param_gen = None
            self.param_gen_tau = None
            self.param_gen_R = None
        elif decouple_tau_R:
            # tau 和 R 各自使用独立的参数生成网络（各自只输出一个值）
            self.param_gen_tau = FastConvParamGenerator(
                dim=dim, d_inner=d_inner, kernel_size=kernel_size, zero_init=True,
                grad_scale=grad_scale,
                use_ln=use_ln,
                normalize_by_fan_in=normalize_by_fan_in,
                mamba_order=mamba_order,
                output_mode='tau',
            )
            self.param_gen_R = FastConvParamGenerator(
                dim=dim, d_inner=d_inner, kernel_size=kernel_size, zero_init=True,
                grad_scale=grad_scale,
                use_ln=use_ln,
                normalize_by_fan_in=normalize_by_fan_in,
                mamba_order=mamba_order,
                output_mode='R',
            )
            self.param_gen = None  # 不再使用共享生成器
        else:
            # 原始行为：tau 和 R 共享前端网络，输出 (delta_tau, delta_R)
            self.param_gen = FastConvParamGenerator(
                dim=dim, d_inner=d_inner, kernel_size=kernel_size, zero_init=True,
                grad_scale=grad_scale,
                use_ln=use_ln,
                normalize_by_fan_in=normalize_by_fan_in,
                mamba_order=mamba_order,
                output_mode='both',
            )
            self.param_gen_tau = None
            self.param_gen_R = None

        self.force_step_hard = False
        self.is_sample = is_sample
        self.output_spike_hard = output_spike_hard
        self.step_out_spike_hard = step_out_spike_hard
        self.temp_sche = temp_sche
        self.grad_scale_ratio = grad_scale_ratio
        self.quasi_newton_ratio = quasi_newton_ratio
        self.mem_output = mem_output  # 是否输出 membrane potential 而非 spike
        self.spatial_pool = spatial_pool  # 是否对空间维度做 mean pooling 后再生成参数
        self.use_ln = use_ln
        
    def _pack(self, x: torch.Tensor):
        if x.dim() == 3:
            B, T, D = x.shape
            packed = x.unsqueeze(-1)
            meta = (B, T, D, None)
            return packed, meta

        B, T, D = x.shape[0], x.shape[1], x.shape[2]
        spatial = x.shape[3:]
        P = math.prod(spatial)

        x4 = x.reshape(B, T, D, P)
        packed = x4.permute(0, 3, 1, 2).reshape(B * P, T, D, 1)
        meta = (B, T, D, spatial)
        return packed, meta

    def _unpack(self, y: torch.Tensor, meta):
        B, T, D, spatial = meta
        if spatial is None:
            return y
        P = math.prod(spatial)
        y4 = y.reshape(B, P, T, D).permute(0, 2, 3, 1)
        return y4.reshape(B, T, D, *spatial)

    # ── Spatial pooling helpers ──
    def _spatial_pool_seq(self, I_3d, meta):
        """序列模式：对 [B*P, T, D] 在空间维度做 mean pooling → [B, T, D].
        返回 (pooled_tensor, P) 其中 P = prod(spatial).
        """
        B, T, D, spatial = meta
        if spatial is None:
            return I_3d, 1
        P = math.prod(spatial)
        return I_3d.reshape(B, P, T, D).mean(dim=1), P

    def _spatial_broadcast_seq(self, x, meta, P):
        """序列模式：将 [B, T, D] broadcast 回 [B*P, T, D]."""
        B, T_dim, D, spatial = meta
        if spatial is None:
            return x
        return x.unsqueeze(1).expand(B, P, T_dim, D).reshape(-1, T_dim, D)

    def _spatial_pool_step(self, I_t, meta):
        """单步模式：对 [B*P, D] 在空间维度做 mean pooling → [B, D].
        返回 (pooled_tensor, P).
        """
        B, T_dim, D, spatial = meta
        if spatial is None:
            return I_t, 1
        P = math.prod(spatial)
        return I_t.reshape(B, P, D).mean(dim=1), P

    def _spatial_broadcast_step(self, x, meta, P):
        """单步模式：将 [B, D] broadcast 回 [B*P, D]."""
        B, T_dim, D, spatial = meta
        if spatial is None:
            return x
        return x.unsqueeze(1).expand(B, P, D).reshape(-1, D)

    def _forward_step_hard(self, packed_inputs: torch.Tensor, use_surrogate=False, meta=None):
        """Truly causal serial BPTT using conv cache for param generation."""
        B2, T, D, _ = packed_inputs.shape
        v = self.core.init_state(B2, packed_inputs.device)
        spikes = []

        # Determine cache size: if spatial_pool, cache only B (not B*P)
        do_spatial_pool = self.spatial_pool and meta is not None and meta[3] is not None
        cache_B = meta[0] if do_spatial_pool else B2

        if self.input_dependent:
            if self.decouple_tau_R:
                self.param_gen_tau.reset_cache(cache_B, packed_inputs.device)
                self.param_gen_R.reset_cache(cache_B, packed_inputs.device)
            else:
                self.param_gen.reset_cache(cache_B, packed_inputs.device)

        for t in range(T):
            I_t = packed_inputs[:, t, :, 0]  # [B*, D]

            if not self.input_dependent:
                # 消融：delta 置零
                delta_tau = torch.zeros_like(I_t)
                delta_R   = torch.zeros_like(I_t)
            else:
                # 可选：detach I 对参数生成器的梯度
                I_t_for_params = I_t.detach() if self.detach_I_for_params else I_t

                if do_spatial_pool:
                    I_t_pooled, P = self._spatial_pool_step(I_t_for_params, meta)
                    if self.decouple_tau_R:
                        delta_tau = self.param_gen_tau.step(I_t_pooled)
                        delta_R   = self.param_gen_R.step(I_t_pooled)
                    else:
                        delta_tau, delta_R = self.param_gen.step(I_t_pooled)
                    delta_tau = self._spatial_broadcast_step(delta_tau, meta, P)
                    delta_R   = self._spatial_broadcast_step(delta_R,   meta, P)
                else:
                    if self.decouple_tau_R:
                        delta_tau = self.param_gen_tau.step(I_t_for_params)
                        delta_R   = self.param_gen_R.step(I_t_for_params)
                    else:
                        delta_tau, delta_R = self.param_gen.step(I_t_for_params)

            tau_t, R_t = self.core.compute_params(delta_tau, delta_R)  # [B*, D]

            # Physics step with per-timestep params
            v = self.core.forward_physics_step(
                v, packed_inputs[:, t],
                use_surrogate=use_surrogate, t=t,
                ext_tau_t=tau_t, ext_R_t=R_t,
            )

            if not self.mem_output:
                # Output spike: hard forward + sigmoid backward (same as parallel mode)
                s = spike_heaviside_with_sigmoid_grad(
                    v=v[..., 0], v_th=self.core.v_th,
                    scale=float(self.core.temperature),
                    use_surrogate=False,  # hard forward value, sigmoid gradient
                    grad_scale_ratio=self.grad_scale_ratio,
                )
                spikes.append(s)
            else:
                # Output membrane potential directly
                spikes.append(v[..., 0])  # [B*, D]

        return torch.stack(spikes, dim=1)  # [B*, T, D]

    def forward(self, x: torch.Tensor):
        packed, meta = self._pack(x)
        B2, T, D, _ = packed.shape

        if getattr(self, "force_step_hard", False):
            spk = self._forward_step_hard(
                packed, use_surrogate=not self.step_out_spike_hard, meta=meta)
            return self._unpack(spk, meta)

        # ── Parallel: implicit solver ──
        I_3d = packed[..., 0]  # [B*, T, D]

        # Skin 1: generate input-dependent params (full sequence)
        if not self.input_dependent:
            # 消融：不通过 param_gen，delta 直接置零，tau/R 仅由 base 决定
            delta_tau = torch.zeros_like(I_3d)
            delta_R   = torch.zeros_like(I_3d)
        else:
            # 可选：detach I 对参数生成器的梯度（仅影响参数生成分支，不影响神经元动力学梯度）
            I_3d_for_params = I_3d.detach() if self.detach_I_for_params else I_3d

            # Optionally pool over spatial dims so params are [B,T,D] not [B*P,T,D]
            do_spatial_pool = self.spatial_pool and meta[3] is not None
            if do_spatial_pool:
                I_pooled, P = self._spatial_pool_seq(I_3d_for_params, meta)
                if self.decouple_tau_R:
                    delta_tau = self.param_gen_tau(I_pooled)
                    delta_R   = self.param_gen_R(I_pooled)
                else:
                    delta_tau, delta_R = self.param_gen(I_pooled)
                delta_tau = self._spatial_broadcast_seq(delta_tau, meta, P)
                delta_R   = self._spatial_broadcast_seq(delta_R,   meta, P)
            else:
                if self.decouple_tau_R:
                    delta_tau = self.param_gen_tau(I_3d_for_params)
                    delta_R   = self.param_gen_R(I_3d_for_params)
                else:
                    delta_tau, delta_R = self.param_gen(I_3d_for_params)

        tau, R = self.core.compute_params(delta_tau, delta_R)

        # Skin 2: implicit solver
        bound = (self.core.state_lower_bound, self.core.state_upper_bound)
        states = InpdepFastImplicitSolver.apply(
            packed, self.core, True, None, bound,
            tau, R, self.core.log_dt, self.core.v_rest, self.core.v_th,
        )
        v = states[..., 0]  # [B*, T, D]

        # Output spike with STE
        spk = spike_heaviside_with_sigmoid_grad(
            v=v,
            v_th=self.core.v_th,
            scale=float(self.core.temperature) if not self.temp_sche else float(self.final_temperature),
            use_surrogate=not self.output_spike_hard,
            grad_scale_ratio=self.grad_scale_ratio
        )

        if self.is_sample:
            spk = SurrogateSampling.apply(spk)
        
        if self.mem_output:
            # If mem_output is True, return membrane potential instead of spike
            return self._unpack(v, meta)
        return self._unpack(spk, meta)


def create_neuron(neu: str, **kwargs):
    
    if neu == 'LIF_implicit':
        print("Using BenchLIF with soft implicit solver")
        return BenchLIFSoftImplicitAdapter(
            dim=kwargs['features'],  
            dt_init=1.0,
            temperature=kwargs.get('args', {}).get('temperature', 12.0),
            temp_sche=kwargs.get('temp_sche', False),
            iter_method=kwargs.get('iter_method', 'analytic_ste'),
            is_sample=kwargs.get('is_sample', False),
            output_spike_hard=kwargs.get('args', {}).get('output_spike_hard', False),
            schedule_method=kwargs.get('args', {}).get('schedule_method', 'enlarge'),
            max_iter=kwargs.get('args', {}).get('max_iter', 3),
            tol=kwargs.get('args', {}).get('tol', 1e-3),
            tau=kwargs.get('args', {}).get('tau', 1.444),
            quasi_newton_ratio=kwargs.get('args', {}).get('quasi_newton_ratio', 1.0),
            grad_scale_ratio=kwargs.get('args', {}).get('grad_scale_ratio', 0.33),
            step_out_spike_hard=kwargs.get('args', {}).get('step_out_spike_hard', False)
        )
    
    
    elif neu == 'LIF':
        print("Using standard LIF neuron")
        tau = kwargs.get('args', {}).get('tau', 1.444)
        tau = 1 / (math.exp(-1.0 / tau) - 1e-6)  # 转换为 spikingjelly 的 tau 参数
        return neuron.ParametricLIFNode(init_tau=tau, 
                                        detach_reset=True, 
                                        surrogate_function=surrogate.ATan(), 
                                        step_mode='m')
    
    elif neu == 'FastLIF':
        print("Using FastLIF with Triton-accelerated implicit solver")
        return FastLIFAdapter(
            dim=kwargs['features'],  
            dt_init=1.0,
            temperature=kwargs.get('args', {}).get('temperature', 12.0),
            temp_sche=kwargs.get('temp_sche', False),
            iter_method=kwargs.get('iter_method', 'analytic_ste'),
            is_sample=kwargs.get('is_sample', False),
            output_spike_hard=kwargs.get('args', {}).get('output_spike_hard', False),
            schedule_method=kwargs.get('args', {}).get('schedule_method', 'enlarge'),
            max_iter=kwargs.get('args', {}).get('max_iter', 3),
            tol=kwargs.get('args', {}).get('tol', 1e-3),
            tau=kwargs.get('args', {}).get('tau', 1.444),
            quasi_newton_ratio=kwargs.get('args', {}).get('quasi_newton_ratio', 1.0),
            grad_scale_ratio=kwargs.get('args', {}).get('grad_scale_ratio', 0.33),
            step_out_spike_hard=kwargs.get('args', {}).get('step_out_spike_hard', False)
        )
    elif neu == 'LearnableFastLIF':
        print("Using LearnableFastLIF with per-timestep tau_m [T,D] + Triton-accelerated solver")
        return LearnableFastLIFAdapter(
            dim=kwargs['features'],
            T=kwargs['T'],
            dt_init=1.0,
            temperature=kwargs.get('args', {}).get('temperature', 12.0),
            temp_sche=kwargs.get('temp_sche', False),
            iter_method=kwargs.get('iter_method', 'analytic_ste'),
            is_sample=kwargs.get('is_sample', False),
            output_spike_hard=kwargs.get('args', {}).get('output_spike_hard', False),
            schedule_method=kwargs.get('args', {}).get('schedule_method', 'enlarge'),
            max_iter=kwargs.get('args', {}).get('max_iter', 3),
            tol=kwargs.get('args', {}).get('tol', 1e-3),
            tau=kwargs.get('args', {}).get('tau', 1.444),
            quasi_newton_ratio=kwargs.get('args', {}).get('quasi_newton_ratio', 1.0),
            grad_scale_ratio=kwargs.get('args', {}).get('grad_scale_ratio', 0.33),
            step_out_spike_hard=kwargs.get('args', {}).get('step_out_spike_hard', False)
        )
    elif neu == 'SimplifiedLearnableFastLIF':
        print("Using SimplifiedLearnableFastLIF with direct decay logit_rho [T,D] + Triton-accelerated solver")
        return SimplifiedLearnableFastLIFAdapter(
            dim=kwargs['features'],
            T=kwargs['T'],
            dt_init=1.0,
            temperature=kwargs.get('args', {}).get('temperature', 12.0),
            temp_sche=kwargs.get('temp_sche', False),
            iter_method=kwargs.get('iter_method', 'analytic_ste'),
            is_sample=kwargs.get('is_sample', False),
            output_spike_hard=kwargs.get('args', {}).get('output_spike_hard', False),
            schedule_method=kwargs.get('args', {}).get('schedule_method', 'enlarge'),
            max_iter=kwargs.get('args', {}).get('max_iter', 3),
            tol=kwargs.get('args', {}).get('tol', 1e-3),
            tau=kwargs.get('args', {}).get('tau', 1.444),
            quasi_newton_ratio=kwargs.get('args', {}).get('quasi_newton_ratio', 1.0),
            grad_scale_ratio=kwargs.get('args', {}).get('grad_scale_ratio', 0.33),
            step_out_spike_hard=kwargs.get('args', {}).get('step_out_spike_hard', False)
        )
    elif neu == 'InpdepFastLIF':
        print("Using InpdepFastLIF with input-dependent tau/R + Triton-accelerated solver")
        return InpdepFastLIFAdapter(
            dim=kwargs['features'],
            dt_init=1.0,
            temperature=kwargs.get('args', {}).get('temperature', 3.0),
            temp_sche=kwargs.get('temp_sche', False),
            is_sample=kwargs.get('is_sample', False),
            output_spike_hard=kwargs.get('args', {}).get('output_spike_hard', False),
            schedule_method=kwargs.get('args', {}).get('schedule_method', 'enlarge'),
            max_iter=kwargs.get('args', {}).get('max_iter', 3),
            tol=kwargs.get('args', {}).get('tol', 1e-3),
            tau=kwargs.get('args', {}).get('tau', 1.444),
            quasi_newton_ratio=kwargs.get('args', {}).get('quasi_newton_ratio', 1.0),
            grad_scale_ratio=kwargs.get('args', {}).get('grad_scale_ratio', 0.33),
            step_out_spike_hard=kwargs.get('args', {}).get('step_out_spike_hard', False),
            d_inner=kwargs.get('args', {}).get('d_inner', None),
            d_inner_ratio=kwargs.get('args', {}).get('d_inner_ratio', None),
            kernel_size=kwargs.get('args', {}).get('kernel_size', 4),
            tau_min=kwargs.get('args', {}).get('tau_min', 0.1),
            tau_max=kwargs.get('args', {}).get('tau_max', 5.0),
            R_min=kwargs.get('args', {}).get('R_min', 1.0),
            R_max=kwargs.get('args', {}).get('R_max', 5.0),
            grad_scale=kwargs.get('args', {}).get('grad_scale', 1.0),
            v_th_init=kwargs.get('args', {}).get('v_th_init', 1.0),
            trainable_v_th=kwargs.get('args', {}).get('trainable_v_th', True),
            mem_output=kwargs.get('args', {}).get('mem_output', False),
            spatial_pool=kwargs.get('args', {}).get('spatial_pool', False),
            use_ln=kwargs.get('args', {}).get('use_ln', False),
            normalize_by_fan_in=kwargs.get('args', {}).get('normalize_by_fan_in', False),
            mamba_order=kwargs.get('args', {}).get('mamba_order', False),
            decouple_tau_R=kwargs.get('args', {}).get('decouple_tau_R', False),
            detach_I_for_params=kwargs.get('args', {}).get('detach_I_for_params', False),
            input_dependent=kwargs.get('args', {}).get('input_dependent', True),
        )
    return None

def set_force_step_hard(model: nn.Module, enabled: bool):
    for m in model.modules():
        if hasattr(m, "force_step_hard"):
            m.force_step_hard = enabled
            
def set_step_outspike_hard(model: nn.Module, enabled: bool):
    for m in model.modules():
        if hasattr(m, "step_out_spike_hard"):
            m.step_out_spike_hard = enabled