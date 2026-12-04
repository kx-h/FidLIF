import torch
import torch.nn as nn
import math
import copy
from typing import Optional, Tuple
from FidLIF.dynamics.base import BaseParallelNeuron
from torch.func import jacrev, vmap, functional_call

# Automatic linearization
def get_linear_terms_robust(model: nn.Module, method_name: str, x_curr: torch.Tensor, inputs: torch.Tensor, use_surrogate: bool):
    """Linearize neuron dynamics via jacrev + functional_call."""
    B, T, D, S = x_curr.shape
    x_in = x_curr.reshape(-1, D, S) 
    i_in = inputs.reshape(-1, D, inputs.shape[-1]) 
    
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    
    def compute_step_stateless(params, buffers, x, i):
        model_proxy = copy.copy(model)
        if hasattr(model_proxy, method_name):
             model_proxy.forward = getattr(model_proxy, method_name)
        else:
             raise ValueError(f"Method {method_name} not found in model")
        return functional_call(model_proxy, (params, buffers), (x, i, use_surrogate))

    def single_neuron_step(params_s, buffers_s, x_s, i_s):
        x_dummy = x_s.unsqueeze(0).unsqueeze(0)
        i_dummy = i_s.unsqueeze(0).unsqueeze(0)
        
        y = compute_step_stateless(params_s, buffers_s, x_dummy, i_dummy)
        
        return y[0, 0, :]

    jac_single = jacrev(single_neuron_step, argnums=2)
    
    vmap_inner = vmap(jac_single, in_dims=(0, None, 0, 0))
    vmap_outer = vmap(vmap_inner, in_dims=(None, None, 0, 0))
    
    # A_flat: [N, D, S, S]
    A_flat = vmap_outer(params, buffers, x_in, i_in)
    
    # --- 截距计算 ---
    func_inner = vmap(single_neuron_step, in_dims=(0, None, 0, 0))
    func_outer = vmap(func_inner, in_dims=(None, None, 0, 0))
    
    # y_flat: [N, D, S]
    y_flat = func_outer(params, buffers, x_in, i_in)
    
    Ax = torch.matmul(A_flat, x_in.unsqueeze(-1)).squeeze(-1)
    b_flat = y_flat - Ax
    
    return A_flat.reshape(B, T, D, S, S), b_flat.reshape(B, T, D, S)


class HodgkinHuxleyDynamics(BaseParallelNeuron):
    def __init__(self, dim: int, dt_init: float = 0.01, solver_config: dict = None):
        super().__init__(dim, dt_init, solver_config)
        
        self.state_size = 4 
        # 使用 Parameter 允许 dt 训练
        log_dt_value = math.log(dt_init)
        self.log_dt = nn.Parameter(torch.ones(dim) * log_dt_value)
        
        # HH 参数
        self.C_m = nn.Parameter(torch.ones(dim) * 1.0)
        self.g_Na = nn.Parameter(torch.ones(dim) * 120.0)
        self.g_K  = nn.Parameter(torch.ones(dim) * 36.0)
        self.g_L  = nn.Parameter(torch.ones(dim) * 0.3)
        self.E_Na = nn.Parameter(torch.ones(dim) * 50.0)
        self.E_K  = nn.Parameter(torch.ones(dim) * -77.0)
        self.E_L  = nn.Parameter(torch.ones(dim) * -54.387)
        
        # 边界 
        lower = torch.tensor([-100.0, 0.0, 0.0, 0.0])
        upper = torch.tensor([ 100.0, 1.0, 1.0, 1.0])
        self.register_buffer('state_lower_bound', lower)
        self.register_buffer('state_upper_bound', upper)

    @property
    def dt(self) -> torch.Tensor:
        return torch.exp(self.log_dt)

    # 初始状态, 采用HH的静息态
    # 初始状态的生成使用了可训练参数, 但是这不应该作为梯度计算的一部分
    @torch.no_grad()
    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """
        初始化到静息状态
        使用 @torch.no_grad() 确保这里的计算绝不产生梯度
        """
        V_rest = -65.0
        
        # 计算稳态值 (复制公式是为了不产生梯度依赖)
        def alpha_n(v): return 0.01 * (v + 55) / (1 - torch.exp(-(v + 55) / 10))
        def beta_n(v):  return 0.125 * torch.exp(-(v + 65) / 80)
        def alpha_m(v): return 0.1 * (v + 40) / (1 - torch.exp(-(v + 40) / 10))
        def beta_m(v):  return 4.0 * torch.exp(-(v + 65) / 18)
        def alpha_h(v): return 0.07 * torch.exp(-(v + 65) / 20)
        def beta_h(v):  return 1.0 / (1 + torch.exp(-(v + 35) / 10))
        target_type = self.C_m.dtype # 随便取一个参数的 dtype
        v_tensor = torch.ones(batch_size, self.dim, device=device, dtype=target_type) * V_rest
        
        # 稳态公式 x_inf = alpha / (alpha + beta)
        n = alpha_n(v_tensor) / (alpha_n(v_tensor) + beta_n(v_tensor))
        m = alpha_m(v_tensor) / (alpha_m(v_tensor) + beta_m(v_tensor))
        h = alpha_h(v_tensor) / (alpha_h(v_tensor) + beta_h(v_tensor))
        
        return torch.stack([v_tensor, n, m, h], dim=-1)

    
    # 微分方程, 方便RK4等高阶积分使用
    def _derivatives(self, x: torch.Tensor, I_ext: torch.Tensor) -> torch.Tensor:
        """
        计算状态导数 dx/dt = f(x, I)
        这是纯粹的物理方程描述
        """
        V = x[..., 0]
        n = x[..., 1]
        m = x[..., 2]
        h = x[..., 3]
        
        # 1. 电流
        I_Na = self.g_Na * (m**3) * h * (V - self.E_Na)
        I_K  = self.g_K * (n**4) * (V - self.E_K)
        I_L  = self.g_L * (V - self.E_L)
        
        # 2. dV/dt
        dV_dt = (I_ext - I_Na - I_K - I_L) / self.C_m
        
        # 3. 门控变量导数
        eps = 1e-6
        # n
        numer_n = 0.01 * (V + 55.0)
        denom_n = 1.0 - torch.exp(-(V + 55.0) / 10.0)
        alpha_n = numer_n / (denom_n + eps)
        beta_n  = 0.125 * torch.exp(-(V + 65.0) / 80.0)
        dn_dt = alpha_n * (1.0 - n) - beta_n * n
        
        # m
        numer_m = 0.1 * (V + 40.0)
        denom_m = 1.0 - torch.exp(-(V + 40.0) / 10.0)
        alpha_m = numer_m / (denom_m + eps)
        beta_m  = 4.0 * torch.exp(-(V + 65.0) / 18.0)
        dm_dt = alpha_m * (1.0 - m) - beta_m * m
        
        # h
        alpha_h = 0.07 * torch.exp(-(V + 65.0) / 20.0)
        denom_h = 1.0 + torch.exp(-(V + 35.0) / 10.0)
        beta_h  = 1.0 / denom_h
        dh_dt = alpha_h * (1.0 - h) - beta_h * h
        
        return torch.stack([dV_dt, dn_dt, dm_dt, dh_dt], dim=-1)

    def forward_physics_step(self, x_prev: torch.Tensor, inputs_t: torch.Tensor, use_surrogate: bool = False) -> torch.Tensor:
        """
        物理步进：可选择 Euler 或 RK4
        """
        I_ext = inputs_t.squeeze(-1)
        dt = self.dt
        if dt.ndim > 0:
            dt = dt.view(-1, 1)
       
        # 这里可以选择积分方法：
        method = 'rk4' # 'euler' or 'rk4'
        
        if method == 'euler':
            # 一阶精度
            dx_dt = self._derivatives(x_prev, I_ext)
            x_next = x_prev + dt * dx_dt
            
        elif method == 'rk4':
            k1 = self._derivatives(x_prev, I_ext)
            k2 = self._derivatives(x_prev + 0.5 * dt * k1, I_ext)
            k3 = self._derivatives(x_prev + 0.5 * dt * k2, I_ext)
            k4 = self._derivatives(x_prev + dt * k3, I_ext)
            
            x_next = x_prev + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        
        return x_next

    # =========================================================================
    # 自动线性化 + 串行基准 + 统一接口 (保持不变)
    # =========================================================================
    def get_linear_terms(self, x_curr: torch.Tensor, inputs: torch.Tensor, use_surrogate: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        return get_linear_terms_robust(self, 'forward_physics_step', x_curr, inputs, use_surrogate)
    def forward_serial_bptt(self, inputs: torch.Tensor, use_surrogate: bool = False) -> torch.Tensor:
        B, T = inputs.shape[0], inputs.shape[1]
        device = inputs.device
        x_curr = self.init_state(B, device)
        x_history = []
        for t in range(T):
            inputs_t = inputs[:, t]
            x_next = self.forward_physics_step(x_curr, inputs_t, use_surrogate=use_surrogate)
            x_history.append(x_next)
            x_curr = x_next
        return torch.stack(x_history, dim=1)

    def forward(self, inputs: torch.Tensor, params: Optional[dict] = None, use_surrogate: bool = False) -> torch.Tensor:
        explicit_guess = None 
        bound = (self.state_lower_bound, self.state_upper_bound)
        if params is not None:
            params_list = list(params.values())
        else:
            params_list = list(self.parameters())
        
        solver_mode = self.solver_config.get('mode', 'implicit')
        if solver_mode == 'hybrid':
            from ParaScanFixedPointSNN.solvers.hybrid import HybridFixedPointSolver
            return HybridFixedPointSolver.apply(
                inputs, self, use_surrogate, explicit_guess, bound, *params_list
            )
        else:
            from ParaScanFixedPointSNN.solvers.implicit import ParallelFixedPointSolver
            return ParallelFixedPointSolver.apply(
                inputs, self, use_surrogate, explicit_guess, bound, *params_list
            )