import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Tuple, Optional, Dict

class BaseParallelNeuron(nn.Module, ABC):
    """Abstract base class for parallel SNN neurons."""
    
    def __init__(self, dim: int, dt_init: float, solver_config: Dict = None):
        super().__init__()
        self.dim = dim
        self.dt_init = dt_init
        self.solver_config = solver_config or {
            "tol": 1e-5,
            "max_iter": 50,
            "beta": 0.5
        }
        self.temperature = 1.0

    def temperature_anneal(self, iter, max_iter):
        pass
    
    @abstractmethod
    def get_linear_terms(self, x_guess: torch.Tensor, inputs: torch.Tensor, use_surrogate: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute linearization coefficients A, b."""
        pass

    @abstractmethod
    def forward_physics_step(self, x_prev: torch.Tensor, inputs_t: torch.Tensor, use_surrogate: bool = True) -> torch.Tensor:
        """Single-step dynamics. use_surrogate must be True for gradient flow."""
        pass
    
    @abstractmethod
    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        pass

    def forward(
            self,
            inputs: torch.Tensor,
            params: Optional[dict] = None,
            use_surrogate: bool = False,
            *,
            noise: Optional[torch.Tensor] = None,
            temperature: Optional[float] = None,
        ) -> torch.Tensor:
        explicit_guess = None 
        bound = (self.state_lower_bound, self.state_upper_bound)
        if params is not None:
            params_list = list(params.values())
        else:
            params_list = list(self.parameters())
        
        solver_mode = self.solver_config.get('mode', 'implicit')
        if solver_mode == 'hybrid':
            from FidLIF.solvers.hybrid import HybridFixedPointSolver
            return HybridFixedPointSolver.apply(
                inputs, self, use_surrogate, explicit_guess, bound, *params_list
            )
        elif solver_mode == 'homotopy':
            from FidLIF.solvers.homotopy import HomotopyFixedPointSolver
            return HomotopyFixedPointSolver.apply(
                inputs, self, use_surrogate, explicit_guess, bound, *params_list
            )
        elif solver_mode == 'tau_homotopy':
            from FidLIF.solvers.tau_homotopy import TauHomotopyFixedPointSolver
            return TauHomotopyFixedPointSolver.apply(
                inputs, self, use_surrogate, explicit_guess, bound, *params_list
            )
        elif solver_mode == 'gumbel':
            if noise is None:
                raise ValueError("solver_mode='gumbel' requires noise=Tensor([B,T,D,1])")
            if temperature is None:
                raise ValueError("solver_mode='gumbel' requires temperature=float")

            from FidLIF.solvers.gumbel import GumbelSoftFixedPointSolver
            return GumbelSoftFixedPointSolver.apply(
                inputs, noise, self, temperature, use_surrogate, explicit_guess, bound, *params_list
            )
        
        elif solver_mode == "fast":
            from FidLIF.solvers.fast_implicit import FastImplicitSolver
            return FastImplicitSolver.apply(
                inputs, self, use_surrogate, explicit_guess, bound, *params_list
            )    
        else:
            from FidLIF.solvers.implicit import ParallelFixedPointSolver
            return ParallelFixedPointSolver.apply(
                inputs, self, use_surrogate, explicit_guess, bound, *params_list
            )

    def forward_serial_bptt(self, inputs: torch.Tensor, use_surrogate: bool = True) -> torch.Tensor:
        """
        [BPTT 验证函数]
        使用 Python For 循环 + PyTorch Autograd。
        
        用途:
        用于生成 "Ground Truth Gradient"。
        如果 Implicit Solver 的 VJP 写对了，它的梯度必须和这里的梯度完全一致。
        
        Args:
            use_surrogate: 默认为 True。因为要验证梯度，必须让前向传播可导。
        """
        B, T = inputs.shape[0], inputs.shape[1]
        device = inputs.device
        
        x_curr = self.init_state(B, device)
        x_history = []
        
        for t in range(T):
            inputs_t = inputs[:, t] # [B, D, ...]
            
            # 调用单步方程
            x_next = self.forward_physics_step(x_curr, inputs_t, use_surrogate=use_surrogate)
            
            x_history.append(x_next)
            x_curr = x_next
            
        return torch.stack(x_history, dim=1) # [B, T, D, S] Batch, Time, Dim, State_Size
    
    def forward_pure_autograd_unrolled(self, inputs: torch.Tensor, use_surrogate: bool = True) -> torch.Tensor:
        """
        [对比基准] 纯 Autograd 展开的前向传播 (O(K*T) Memory)
        用途：用于梯度检查。
        逻辑：完全复刻 Solver 的迭代逻辑，但是不使用 torch.no_grad()，
              而是让 PyTorch 记录下完整的 K 次迭代计算图。

        """

        config = self.solver_config
        tol = config.get('tol', 1e-5)
        max_iter = config.get('max_iter', 50)
        beta = config.get('beta', 0.5)
        

        B, T = inputs.shape[0], inputs.shape[1]
        device = inputs.device
        x_init = self.init_state(B, device)
        x_curr = x_init.unsqueeze(1).expand(-1, T, -1, -1).clone()
        
        from ops.scan import parallel_scan
        
        for k in range(max_iter):
            x_prev_iter = x_curr
            
            A, b = self.get_linear_terms(x_curr, inputs, use_surrogate=use_surrogate)
            
            total_batch = B * A.shape[2] # B * D
            
            if A.dim() == 5:
                A_flat = A.view(total_batch, T, A.shape[-2], A.shape[-1])
                b_flat = b.view(total_batch, T, b.shape[-1])
            else:
                A_flat = A.view(total_batch, T, A.shape[-1])
                b_flat = b.view(total_batch, T, b.shape[-1])
            
            x_scan_flat = parallel_scan(A_flat, b_flat)
            x_scan = x_scan_flat.view_as(b)
            
            x_curr = (1.0 - beta) * x_prev_iter + beta * x_scan
            
            with torch.no_grad():
                 diff = torch.norm(x_curr - x_prev_iter) / (torch.norm(x_curr) + 1e-6)
            if diff < tol:
                break
                
        return x_curr

    def _param_name_to_partial_key(self) -> dict[str, str]:
        """
        Example for FastLIF:
            return {"log_dt": "dlog_dt", "tau_m": "dtau_m", "R": "dR",
                    "v_rest": "dv_rest", "v_th": "dv_th"}
        """
        raise NotImplementedError(
            f"{type(self).__name__} 必须覆写 _param_name_to_partial_key() 以声明需要梯度的参数"
        )

    def triton_compute_A_dI(
        self,
        v_prev3: torch.Tensor,
        I_in3: torch.Tensor,
        *,
        use_surrogate: bool = False,
        temperature_override: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        计算 A = dv_t/dv_{t-1} 和 dI = dv_t/dI_t.  均为 [B,T,D].
        默认 PyTorch 实现；子类覆写为 Triton kernel 以获得加速。
        """
        terms = self.get_local_terms_and_partials(
            v_prev3, I_in3,
            use_surrogate=use_surrogate,
            temperature_override=temperature_override,
        )
        return terms["A"], terms["dI"]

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
        计算各参数偏导数、乘以伴随状态 y3、沿 (B,T) 求和 → [D] 梯度向量.
        默认 PyTorch 实现；子类覆写为 Triton kernel 以获得加速。

        Args:
            param_names: forward() 传入的参数名顺序（与 *params_values 一致）
        Returns:
            list of tensors [D]（或 None），顺序与 param_names 一致
        """
        terms = self.get_local_terms_and_partials(
            v_prev3, I_in3,
            use_surrogate=use_surrogate,
            temperature_override=temperature_override,
        )
        name_to_key = self._param_name_to_partial_key()
        grads = []
        for name in param_names:
            key = name_to_key.get(name)
            grads.append((y3 * terms[key]).sum(dim=(0, 1)) if key and key in terms else None)
        return grads