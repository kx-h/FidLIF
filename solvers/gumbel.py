import copy
import torch
import torch.nn as nn
from torch.autograd import Function
from torch.func import jacrev, vmap, functional_call
from einops import rearrange

from FidLIF.ops.scan import parallel_scan
from FidLIF.solvers.strategies import get_solver_strategy


class GumbelSoftFixedPointSolver(Function):
    @staticmethod
    def forward(
        ctx,
        inputs: torch.Tensor,            # [B,T,D,1]  (I_in)
        noise: torch.Tensor,             # [B,T,D,1]  (g logistic noise) 外部固定传入
        neuron_module: nn.Module,
        temperature,                     # float/tensor, 外部传入
        use_surrogate: bool,             # 为了接口一致保留，但这里会强制 True
        explicit_guess,
        bound,
        *params_values
    ) -> torch.Tensor:
        ctx.neuron_module = neuron_module
        ctx.use_surrogate = use_surrogate
        ctx.c_in = int(inputs.shape[-1])

        # 保存温度到 module 属性（proxy copy 会携带这个 float）
        if torch.is_tensor(temperature):
            neuron_module.gumbel_temperature = float(temperature.detach().cpu().item())
        else:
            neuron_module.gumbel_temperature = float(temperature)

        # 拼接成 inputs_aug: [I_in, g]
        inputs_aug = torch.cat([inputs, noise], dim=-1)

        config = neuron_module.solver_config
        tol = config.get("tol", 1e-5)
        max_iter = config.get("max_iter", 50)
        solver_strategy = get_solver_strategy(config)

        with torch.no_grad():
            B, T = inputs_aug.shape[0], inputs_aug.shape[1]
            device = inputs_aug.device
            x_boundary_val = neuron_module.init_state(B, device)

            if explicit_guess is not None:
                x_curr = explicit_guess
            else:
                x_curr = rearrange(x_boundary_val, "b d s -> b 1 d s").expand(-1, T, -1, -1).clone()

            for k in range(max_iter):
                x_prev = x_curr
                x_boundary_expanded = x_boundary_val.unsqueeze(1)
                x_shifted = torch.cat([x_boundary_expanded, x_curr[:, :-1]], dim=1)

                A, b = neuron_module.get_linear_terms_gumbel(x_shifted, inputs_aug, use_surrogate=True)

                if A.dim() == 5:
                    A_flat = rearrange(A, "b t d s1 s2 -> (b d) t s1 s2")
                    b_flat = rearrange(b, "b t d s -> (b d) t s")
                    x_init_flat = rearrange(x_boundary_val, "b d s -> (b d) s 1")
                else:
                    A_flat = rearrange(A, "b t d s -> (b d) t s")
                    b_flat = rearrange(b, "b t d s -> (b d) t s")
                    x_init_flat = rearrange(x_boundary_val, "b d s -> (b d) s")

                x_scan_flat = parallel_scan(A_flat, b_flat, x_init=x_init_flat)
                x_scan = rearrange(x_scan_flat, "(b d) t s -> b t d s", b=B)

                if bound is not None:
                    min_b, max_b = bound
                    x_scan = x_scan.clamp(min=min_b, max=max_b)

                x_curr = solver_strategy.step(x_prev, x_scan, k)

                diff_norm = torch.max(torch.abs(x_curr - x_prev))
                curr_norm = torch.max(torch.abs(x_curr))
                if diff_norm / (curr_norm + 1e-6) < tol:
                    break

        if hasattr(neuron_module, "solver_stats"):
            neuron_module.solver_stats["iter_count"] = int(k + 1)
        else:
            neuron_module.last_solver_steps = int(k + 1)

        ctx.save_for_backward(x_curr, inputs_aug)
        return x_curr

    @staticmethod
    def backward(ctx, grad_output):
        x_star, inputs_aug = ctx.saved_tensors
        neuron_module = ctx.neuron_module
        use_surrogate = ctx.use_surrogate
        c_in = ctx.c_in

        params_dict = dict(neuron_module.named_parameters())

        B, T, D, S = x_star.shape
        x_boundary = neuron_module.init_state(B, x_star.device)
        x_boundary_expanded = x_boundary.unsqueeze(1)
        x_in_for_grad = torch.cat([x_boundary_expanded, x_star[:, :-1]], dim=1)

        x_in = rearrange(x_in_for_grad, "b t d s -> (b t) d s")
        i_in = rearrange(inputs_aug, "b t d c -> (b t) d c")

        def single_neuron_step(x_s, i_s, p_s_dict):
            module_proxy = copy.copy(neuron_module)
            module_proxy.forward = module_proxy.forward_physics_step_gumbel_soft
            return functional_call(
                module_proxy,
                p_s_dict,
                (x_s, i_s, use_surrogate),
            )

        jac_single = jacrev(single_neuron_step, argnums=0)

        params_in_dims_d = {k: 0 if p.ndim > 0 and p.shape[0] == D else None for k, p in params_dict.items()}
        jac_spatial = vmap(jac_single, in_dims=(0, 0, params_in_dims_d))

        params_in_dims_n = {k: None for k in params_dict.keys()}
        jac_temporal = vmap(jac_spatial, in_dims=(0, 0, params_in_dims_n))

        J_flat = jac_temporal(x_in, i_in, params_dict)
        J_scan = rearrange(J_flat, "(b t) d s1 s2 -> (b d) t s1 s2", b=B)

        J_T = J_scan.transpose(-1, -2)
        grad_flat = rearrange(grad_output, "b t d s -> (b d) t s")

        J_T_flipped = torch.flip(J_T, dims=[1])
        grad_flipped = torch.flip(grad_flat, dims=[1])

        A_adjoint = torch.zeros_like(J_T_flipped)
        A_adjoint[:, 1:] = J_T_flipped[:, :-1]

        y_flipped = parallel_scan(A_adjoint, grad_flipped)
        y_flat = torch.flip(y_flipped, dims=[1])
        y_reshaped = rearrange(y_flat, "(b d) t s -> b t d s", b=B)

        with torch.enable_grad():
            x_in_detach = x_in_for_grad.detach().requires_grad_(True)
            inputs_detach = inputs_aug.detach().requires_grad_(True)
            param_list = list(neuron_module.parameters())

            module_proxy = copy.copy(neuron_module)
            module_proxy.forward = module_proxy.forward_physics_step_gumbel_soft
            x_next = module_proxy(x_in_detach, inputs_detach, use_surrogate)

            grads = torch.autograd.grad(
                outputs=[x_next],
                inputs=[inputs_detach] + param_list,
                grad_outputs=[y_reshaped],
                allow_unused=True
            )

            grad_inputs_aug = grads[0]
            grad_params = [g if g is not None else torch.zeros_like(p)
                           for g, p in zip(grads[1:], param_list)]

        # 只回传原始 inputs 的梯度，不回传 noise 的梯度
        grad_inputs = grad_inputs_aug[..., :c_in]
        grad_noise = None

        # forward args: (inputs, noise, neuron_module, temperature, use_surrogate, explicit_guess, bound, *params)
        return grad_inputs, grad_noise, None, None, None, None, None, *grad_params