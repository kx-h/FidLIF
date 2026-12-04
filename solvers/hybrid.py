import torch
import torch.nn as nn
from torch.autograd import Function
from torch.func import jacrev, vmap, functional_call
from einops import rearrange
import copy
from FidLIF.ops.scan import parallel_scan

class HybridFixedPointSolver(Function):
    """
    Hybrid solver: serial forward (physics simulation), parallel backward (adjoint scan).
    """

    @staticmethod
    def forward(ctx, inputs: torch.Tensor, neuron_module: nn.Module, 
                use_surrogate: bool, explicit_guess: torch.Tensor, 
                bound, *params_values) -> torch.Tensor:
        
        ctx.neuron_module = neuron_module
        ctx.use_surrogate = use_surrogate
        
        with torch.no_grad():
            B, T, D, C = inputs.shape
            device = inputs.device
            
            x_curr = neuron_module.init_state(B, device)
            x_trajectory = torch.empty(B, T, D, x_curr.shape[-1], device=device, dtype=inputs.dtype)
            
            for t in range(T):
                i_t = inputs[:, t]
                x_next = neuron_module.forward_physics_step(x_curr, i_t, use_surrogate=use_surrogate)
                x_trajectory[:, t] = x_next
                x_curr = x_next
        
        ctx.save_for_backward(x_trajectory, inputs)
        
        return x_trajectory

    @staticmethod
    def backward(ctx, grad_output):
        x_star, inputs = ctx.saved_tensors
        neuron_module = ctx.neuron_module
        use_surrogate = ctx.use_surrogate
        
        params_dict = dict(neuron_module.named_parameters())
        B, T, D, S = x_star.shape
        
        # 1. 恢复边界
        x_boundary = neuron_module.init_state(B, x_star.device)
        x_boundary_expanded = x_boundary.unsqueeze(1)
        x_in_for_grad = torch.cat([x_boundary_expanded, x_star[:, :-1]], dim=1)
        
        # --- Jacobian Calculation ---
        x_in = rearrange(x_in_for_grad, 'b t d s -> (b t) d s')
        i_in = rearrange(inputs, 'b t d c -> (b t) d c')
        
        def single_neuron_step(x_s, i_s, p_s_dict):
            module_proxy = copy.copy(neuron_module)
            module_proxy.forward = module_proxy.forward_physics_step
            return functional_call(
                module_proxy, 
                p_s_dict, 
                (x_s, i_s), 
                kwargs={"use_surrogate": use_surrogate}
            )

        # 1. Single Jacobian
        jac_single = jacrev(single_neuron_step, argnums=0)
        
        # 2. Vmap over Spatial and Temporal
        params_in_dims_d = {k: 0 if p.ndim > 0 and p.shape[0] == D else None for k, p in params_dict.items()}
        jac_spatial = vmap(jac_single, in_dims=(0, 0, params_in_dims_d))
        
        params_in_dims_n = {k: None for k in params_dict.keys()}
        jac_temporal = vmap(jac_spatial, in_dims=(0, 0, params_in_dims_n))
        
        J_flat = jac_temporal(x_in, i_in, params_dict)
        J_scan = rearrange(J_flat, '(b t) d s1 s2 -> (b d) t s1 s2', b=B)

        # --- Solve Adjoint System (I - J)^T * y = g ---
        J_T = J_scan.transpose(-1, -2)
        grad_flat = rearrange(grad_output, 'b t d s -> (b d) t s')
        
        J_T_flipped = torch.flip(J_T, dims=[1])
        grad_flipped = torch.flip(grad_flat, dims=[1])
        
        # Jacobian 对齐
        A_adjoint = torch.zeros_like(J_T_flipped)
        A_adjoint[:, 1:] = J_T_flipped[:, :-1] 
        
        # 并行扫描求解梯度
        y_flipped = parallel_scan(A_adjoint, grad_flipped)
        
        y_flat = torch.flip(y_flipped, dims=[1])
        y_reshaped = rearrange(y_flat, '(b d) t s -> b t d s', b=B)
        
        # --- VJP: Distribute Gradients ---
        with torch.enable_grad():
            x_in_detach = x_in_for_grad.detach().requires_grad_(True)
            inputs_detach = inputs.detach().requires_grad_(True)
            param_list = list(neuron_module.parameters())
            
            module_proxy = copy.copy(neuron_module)
            module_proxy.forward = module_proxy.forward_physics_step
            x_next = module_proxy(x_in_detach, inputs_detach, use_surrogate=use_surrogate)
            
            grads = torch.autograd.grad(
                outputs=[x_next],
                inputs=[inputs_detach] + param_list,
                grad_outputs=[y_reshaped],
                allow_unused=True
            )
            
            grad_inputs = grads[0]
            grad_params = [g if g is not None else torch.zeros_like(p) for g, p in zip(grads[1:], param_list)]

        # 返回值对齐：4个 None 对应 neuron_module, use_surrogate, explicit_guess, bound
        return grad_inputs, None, None, None, None, *grad_params