"""

Fast Implicit Solvers for Fixed-Point SNNs
Using triton scan and save Jacobi in the forward pass, which can be used in the backward pass

"""
import torch
import torch.nn as nn
from torch.autograd import Function
from torch.func import jacrev, vmap, functional_call
from einops import rearrange 
from FidLIF.ops.official_scan import triton_official_scan, triton_reverse_scan
import copy
from FidLIF.solvers.strategies import get_solver_strategy
from FidLIF.dynamics.BenchLIF import BenchLIFDynamics


class FastImplicitSolver(Function):
    
    @staticmethod
    def forward(ctx, inputs: torch.Tensor, neuron_module: nn.Module, 
                use_surrogate: bool, explicit_guess: torch.Tensor, 
                bound, *params_values) -> torch.Tensor:
        
        config = neuron_module.solver_config
        max_iter = int(config.get("max_iter", 50))
        solver_strategy = get_solver_strategy(config)
        tol = config.get("tol", 1e-5)
        # hoist schedule lookup (one if outside loop)
        temp_sche = getattr(neuron_module, "temperature_schedule", None)
        has_temp_sche = isinstance(temp_sche, (list, tuple))
        
        with torch.no_grad():
            assert inputs.dim() == 4 and inputs.shape[-1] == 1, "expected inputs [B,T,D,1]"
            B,T,D,_ = inputs.shape
            #if T > 4096:
            #    raise ValueError(f"Sequence length T={T} is too long for triton scan. Please reduce T to <= 4096.")
            
            device = inputs.device
            I_in3 = inputs[..., 0] # [B,T,D]
            
            x_init = neuron_module.init_state(batch_size=B, device=device) # [B,D,1]
            x_init3 = x_init[..., 0] # [B,D]
            
            # x_current3: [B,T,D]
            if explicit_guess is None:
                x_current3 = x_init3.unsqueeze(1).expand(B, T, D).clone()
            else:
                # keep this single branch; enforce one allowed shape to avoid extra ifs
                assert explicit_guess.shape == (B, T, D, 1), f"explicit_guess must be [B,T,D,1], got {tuple(explicit_guess.shape)}"
                x_current3 = explicit_guess[..., 0].contiguous()

            # reusable shift buffer: [B,T,D]
            x_shifted3 = torch.empty_like(x_current3)

            A_last, b_last = None, None # save last iter for backward
            
            for k in range(max_iter):
                if has_temp_sche:
                    neuron_module.temperature = temp_sche[k] if k < len(temp_sche) else temp_sche[-1]

                # prepare shifted input from -1 to T-2
                x_prev3 = x_current3
                # shift: v_prev aligned as x_{t-1}
                x_shifted3[:, 0].copy_(x_init3)
                x_shifted3[:, 1:].copy_(x_prev3[:, :-1])
                
                A3, b3 = neuron_module.triton_compute_A_b(x_shifted3, I_in3, use_surrogate=use_surrogate)

                A3 = A3.contiguous()
                b3 = b3.contiguous()

                # fold initial state into b[:,0] IN-PLACE
                b3[:, 0].add_(A3[:, 0] * x_init3)
                
                # Although triton scan can process x_init, we fold it into b3 outside
                # to avoid "copy" in triton scan
                x_scan3 = triton_official_scan(A3, b3, x_init=None)  # [B,T,D]

                if bound is not None:
                    min_b, max_b = bound
                    x_scan3 = x_scan3.clamp(min=min_b.to(x_scan3.dtype), max=max_b.to(x_scan3.dtype))

                x_current3 = solver_strategy.step(x_prev3, x_scan3, k)

                A_last, b_last = A3, b3
                
                diff_norm = torch.max(torch.abs(x_current3 - x_prev3))
                curr_norm = torch.max(torch.abs(x_current3))
                rel_diff = diff_norm / (curr_norm + 1e-6)
                if rel_diff < tol:
                    break
            
        ctx.neuron_module = neuron_module
        ctx.use_surrogate = use_surrogate
        ctx.temperature = float(getattr(neuron_module, "temperature", 1.0))
        ctx.save_for_backward(x_current3, I_in3, x_init3)   # 都是 Tensor
        
        # record param names in the exact *params_values order (robust)
        name_by_id = {id(p): n for n, p in neuron_module.named_parameters()}
        ctx.param_names_in_order = [name_by_id.get(id(pv), None) for pv in params_values]

        return x_current3.unsqueeze(-1)  # [B,T,D,1], last '1' for old interface
    
    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """
        Backward for:
            forward(inputs, neuron_module, use_surrogate, explicit_guess, bound, *params_values)

        Must return grads aligned with forward args:
            (grad_inputs, None, None, None, None, *grad_params)

        Shapes:
            grad_output: [B,T,D,1]
            saved:
                x_star3: [B,T,D]
                I_in3:   [B,T,D]
                x_init3: [B,D]
        """

        neuron_module = ctx.neuron_module
        use_surrogate = ctx.use_surrogate
        temperature_used = float(getattr(ctx, "temperature", getattr(neuron_module, "temperature", 1.0)))

        # saved tensors from forward
        x_star3, I_in3, x_init3 = ctx.saved_tensors  # [B,T,D], [B,T,D], [B,D]
        B, T, D = x_star3.shape
        assert grad_output.shape == (B, T, D, 1), f"grad_output must be [B,T,D,1], got {tuple(grad_output.shape)}"

        # We compute gradients manually; don't build autograd graphs here.
        with torch.no_grad():
            g3 = grad_output[..., 0]  # [B,T,D]

            # ------------------------------------------------------------
            # 1) Build v_prev3 aligned with time: v_prev3[:,0]=x_init3, v_prev3[:,1:]=x_star3[:,:-1]
            # ------------------------------------------------------------
            v_prev3 = torch.empty_like(x_star3)  # [B,T,D]
            v_prev3[:, 0].copy_(x_init3)
            v_prev3[:, 1:].copy_(x_star3[:, :-1])

            # ------------------------------------------------------------
            # 2) Get A and all local partials from neuron (all [B,T,D])
            # ------------------------------------------------------------
            A3, dI3 = neuron_module.triton_compute_A_dI(
                v_prev3, I_in3,
                use_surrogate=use_surrogate,
                temperature_override=temperature_used,
            )
            
            # ------------------------------------------------------------
            # 3) Solve adjoint y via ONE reverse-time scan
            #
            # Adjoint recurrence (scalar state):
            #   y_{T-1} = g_{T-1}
            #   y_t     = g_t + A_{t+1} * y_{t+1}    for t=0..T-2
            #
            # Build reverse scan:
            #   let g_rev[r] = g_{T-1-r}
            #   y_rev[0] = g_rev[0]
            #   y_rev[r] = g_rev[r] + A_{T-r} * y_rev[r-1]   (r>=1)
            #
            # So:
            #   A_rev[:,0]=0
            #   A_rev[:,1:] = flip(A[:,1:], time)
            # ------------------------------------------------------------
            # ------------------------------------------------------------
            # 3) Solve adjoint y via ONE reverse-time scan (NO copies)
            # ------------------------------------------------------------
            y3 = triton_reverse_scan(A3, g3)

            del g3, A3  
            # ------------------------------------------------------------
            # 4) Gradients wrt inputs and parameters
            #
            # dL/dI_t = y_t * dv_t/dI_t
            # dL/dθ   = sum_{b,t} y_t * dv_t/dθ
            # ------------------------------------------------------------
            grad_inputs3 = y3 * dI3                          # [B,T,D]
            
            del dI3  # free memory; no longer needed after this point
            
            grad_inputs = grad_inputs3.unsqueeze(-1)         # [B,T,D,1]

            del grad_inputs3  # free memory; no longer needed after this point

            param_names = getattr(ctx, "param_names_in_order", None)
            if param_names is None or any(n is None for n in param_names):
                param_names = [n for n, _ in neuron_module.named_parameters()]

            grad_params = neuron_module.triton_accumulate_param_grads(
                v_prev3, I_in3, y3,
                use_surrogate=use_surrogate,
                temperature_override=temperature_used,
                param_names=param_names,
            )
            
            del v_prev3, I_in3, y3  # free memory; no longer needed after this point

            return grad_inputs, None, None, None, None, *grad_params