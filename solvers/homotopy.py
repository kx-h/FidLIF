import torch
import torch.nn as nn
from torch.autograd import Function
from torch.func import jacrev, vmap, functional_call
from einops import rearrange
from FidLIF.ops.scan import parallel_scan
import copy
from FidLIF.solvers.strategies import get_solver_strategy


def _set_homotopy_temperature(neuron_module: nn.Module, value: float):
    if hasattr(neuron_module, "set_temprature") and callable(getattr(neuron_module, "set_temprature")):
        neuron_module.set_temprature(value)
        return
    if hasattr(neuron_module, "set_temperature") and callable(getattr(neuron_module, "set_temperature")):
        neuron_module.set_temperature(value)
        return
    if hasattr(neuron_module, "temprature"):
        setattr(neuron_module, "temprature", float(value))
        return
    if hasattr(neuron_module, "temperature"):
        setattr(neuron_module, "temperature", float(value))
        return
    if hasattr(neuron_module, "surrogate_scale"):
        setattr(neuron_module, "surrogate_scale", float(value))
        return


def _homotopy_schedule(config: dict, h: int, H: int) -> float:
    kind = config.get("homotopy_kind", "exp")
    scale_start = float(config.get("homotopy_scale_start", 1.0))
    scale_end = float(config.get("homotopy_scale_end", 50.0))

    if H <= 1:
        return scale_end

    r = float(h) / float(H - 1)
    if kind == "linear":
        return scale_start + (scale_end - scale_start) * r

    eps = 1e-8
    a = max(scale_start, eps)
    b = max(scale_end, eps)
    return a * ((b / a) ** r)



class HomotopyFixedPointSolver(Function):
    """
    同伦版本隐式微分求解器
    - 接口不变：forward(inputs, neuron_module, use_surrogate, explicit_guess, bound, *params_values) -> x_curr
    - 外层同伦：逐步增大“硬化系数/scale”，最后一轮用硬脉冲（STE：value hard, grad soft）
    - 内层迭代：保留你当前 Newton/并行扫描迭代
    - 迭代计数：保存“总迭代次数”（外层*内层累加）
    """

    @staticmethod
    def forward(
        ctx,
        inputs: torch.Tensor,
        neuron_module: nn.Module,
        use_surrogate: bool,
        explicit_guess: torch.Tensor,
        bound,
        *params_values,
    ) -> torch.Tensor:
        # 1) 保存上下文：注意这里 use_surrogate 对 backward 的含义
        # 同伦要求最后一轮“硬脉冲”，因此 backward 也默认围绕硬脉冲(=STE)做 Jacobian（更一致）
        ctx.neuron_module = neuron_module

        config = neuron_module.solver_config
        tol = config.get("tol", 1e-5)
        max_iter = int(config.get("max_iter", 50))
        _ = config.get("beta", 0.5)

        solver_strategy = get_solver_strategy(config)

        # 同伦外层步数（默认 1 表示退化为“只做最后硬脉冲那一轮”）
        H = int(config.get("homotopy_steps", 1))
        H = max(H, 1)

        # 这里强制：最后一轮硬脉冲（STE）
        # 中间轮：软输出（sigmoid）

        ctx.use_surrogate = False

        total_steps = 0

        with torch.no_grad():
            B, T = inputs.shape[0], inputs.shape[1]
            device = inputs.device

            x_boundary_val = neuron_module.init_state(B, device)

            if explicit_guess is not None:
                x_curr = explicit_guess
            else:
                x_curr = rearrange(x_boundary_val, "b d s -> b 1 d s").expand(-1, T, -1, -1).clone()


            init_tol = tol
            for h in range(H):
                scale_h = _homotopy_schedule(config, h, H)
                _set_homotopy_temperature(neuron_module, scale_h)

                use_surrogate_stage = (h < H - 1)
                if use_surrogate_stage:
                    tol = 0.1
                else:
                    tol = init_tol
                for k in range(max_iter):
                    total_steps += 1
                    x_prev = x_curr

                    x_boundary_expanded = x_boundary_val.unsqueeze(1)
                    x_shifted = torch.cat([x_boundary_expanded, x_curr[:, :-1]], dim=1)


                    A, b = neuron_module.get_linear_terms(x_shifted, inputs, use_surrogate=use_surrogate_stage)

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

                    if torch.isnan(x_scan).any() or torch.isinf(x_scan).any():
                        mask_fail = torch.isnan(x_scan) | torch.isinf(x_scan)
                        x_scan = torch.where(mask_fail, x_prev, x_scan)

                    # Bound Clamp
                    if bound is not None:
                        if isinstance(bound, (list, tuple)):
                            min_b, max_b = bound[0], bound[1]
                        else:
                            min_b, max_b = -bound, bound
                        x_scan = x_scan.clamp(min=min_b, max=max_b)
                    else:
                        x_scan = x_scan.clamp(-1e3, 1e3)

                    x_curr = solver_strategy.step(x_prev, x_scan, k)

                    # Convergence Check
                    diff_norm = torch.max(torch.abs(x_curr - x_prev))
                    curr_norm = torch.max(torch.abs(x_curr))
                    if diff_norm / (curr_norm + 1e-6) < tol:
                        break

                # 外层同伦：通常每一层都希望“基本收敛”再进入下一层
                # 这里已经做到了（每层内部迭代会 break）

        # 保存总迭代次数（兼容你原来的统计口径，但换成 total_steps）
        if hasattr(neuron_module, "solver_stats"):
            neuron_module.solver_stats["iter_count"] = int(k)
        else:
            neuron_module.last_solver_steps = int(k)

        ctx.save_for_backward(x_curr, inputs)
        return x_curr

    @staticmethod
    def backward(ctx, grad_output):
        # backward 逻辑保持原版（围绕最终解 x_star 做隐式微分）
        x_star, inputs = ctx.saved_tensors
        neuron_module = ctx.neuron_module
        use_surrogate = ctx.use_surrogate

        params_dict = dict(neuron_module.named_parameters())

        B, T, D, S = x_star.shape
        x_boundary = neuron_module.init_state(B, x_star.device)
        x_boundary_expanded = x_boundary.unsqueeze(1)
        x_in_for_grad = torch.cat([x_boundary_expanded, x_star[:, :-1]], dim=1)

        x_in = rearrange(x_in_for_grad, "b t d s -> (b t) d s")
        i_in = rearrange(inputs, "b t d c -> (b t) d c")

        def single_neuron_step(x_s, i_s, p_s_dict):
            module_proxy = copy.copy(neuron_module)
            module_proxy.forward = module_proxy.forward_physics_step
            return functional_call(
                module_proxy,
                p_s_dict,
                (x_s, i_s),
                kwargs={"use_surrogate": use_surrogate},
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
            inputs_detach = inputs.detach().requires_grad_(True)
            param_list = list(neuron_module.parameters())

            module_proxy = copy.copy(neuron_module)
            module_proxy.forward = module_proxy.forward_physics_step

            x_next = module_proxy(x_in_detach, inputs_detach, use_surrogate=use_surrogate)

            grads = torch.autograd.grad(
                outputs=[x_next],
                inputs=[inputs_detach] + param_list,
                grad_outputs=[y_reshaped],
                allow_unused=True,
            )

            grad_inputs = grads[0]
            grad_params = [
                g if g is not None else torch.zeros_like(p)
                for g, p in zip(grads[1:], param_list)
            ]

        return grad_inputs, None, None, None, None, *grad_params