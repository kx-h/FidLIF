import torch
import torch.nn as nn
from torch.autograd import Function
from torch.func import jacrev, vmap, functional_call
from einops import rearrange
from FidLIF.ops.scan import parallel_scan
import copy
from FidLIF.solvers.strategies import get_solver_strategy


def _set_homotopy_tau(neuron_module: nn.Module, tau_value: torch.Tensor):
    """
    将 tau 写入 neuron_module。
    兼容 tau_m 是 Parameter/Buffer 的情形（常见形状 [D]）。
    tau_value: Tensor shape [D] or scalar tensor
    """
    if hasattr(neuron_module, "set_tau") and callable(getattr(neuron_module, "set_tau")):
        neuron_module.set_tau(tau_value)
        return

    if hasattr(neuron_module, "tau_m"):
        tm = getattr(neuron_module, "tau_m")
        # tm 可能是 Parameter 或 Tensor buffer
        if isinstance(tm, torch.nn.Parameter):
            tm.data.copy_(tau_value.to(tm.data))
        else:
            tm.copy_(tau_value.to(tm))
        return

    # 找不到就静默，避免破坏其他 neuron
    return


def _decay_schedule(config: dict, h: int, H: int, decay_start: torch.Tensor, decay_target: torch.Tensor) -> torch.Tensor:
    """
    decay 延拓：decay in (0,1)
    kind:
      - "linear": decay 线性插值（简单，但当 decay_target 非常接近 1 时，后几步等效 tau 跳得很大）
      - "log":    在 lambda=-log(decay) 上线性插值（更稳，推荐）
    """
    kind = config.get("tau_homotopy_kind", "log")
    if H <= 1:
        return decay_target

    r = float(h) / float(H - 1)

    eps = 1e-6
    ds = decay_start.clamp(min=eps, max=1.0 - eps)
    dt = decay_target.clamp(min=eps, max=1.0 - eps)

    if kind == "linear":
        return (ds + (dt - ds) * r).clamp(min=eps, max=1.0 - eps)

    # "log" by default: interpolate lambda = -log(decay)
    lam_s = -torch.log(ds)
    lam_t = -torch.log(dt)
    lam_h = lam_s + (lam_t - lam_s) * r
    decay_h = torch.exp(-lam_h)
    return decay_h.clamp(min=eps, max=1.0 - eps)


class TauHomotopyFixedPointSolver(Function):
    @staticmethod
    def forward(ctx, inputs: torch.Tensor, neuron_module: nn.Module,
                use_surrogate: bool, explicit_guess: torch.Tensor, bound, *params_values) -> torch.Tensor:
        ctx.neuron_module = neuron_module
        ctx.use_surrogate = use_surrogate

        config = neuron_module.solver_config
        tol = config.get("tol", 1e-5)
        max_iter = int(config.get("max_iter", 50))
        solver_strategy = get_solver_strategy(config)

        H = int(config.get("tau_homotopy_steps", 1))
        H = max(H, 1)

        total_steps = 0

        with torch.no_grad():
            B, T = inputs.shape[0], inputs.shape[1]
            device = inputs.device

            x_boundary_val = neuron_module.init_state(B, device)

            if explicit_guess is not None:
                x_curr = explicit_guess
            else:
                x_curr = rearrange(x_boundary_val, "b d s -> b 1 d s").expand(-1, T, -1, -1).clone()

            # --- target tau (per-neuron) ---
            if hasattr(neuron_module, "tau_m"):
                tau_target = neuron_module.tau_m.detach().clone()
            else:
                raise AttributeError("neuron_module has no tau_m; cannot run tau_homotopy")

            # dt may be Tensor([D]) via property
            dt = neuron_module.dt.detach()
            # ensure dt is shape [D]
            if dt.ndim == 0:
                dt = dt.expand_as(tau_target)

            decay_target = torch.exp(-dt / tau_target)

            # choose start decay
            if "tau_homotopy_decay_start" in config:
                d0 = float(config["tau_homotopy_decay_start"])
                decay_start = torch.full_like(decay_target, d0)
            elif "tau_homotopy_tau_start" in config:
                tau0 = float(config["tau_homotopy_tau_start"])
                tau_start = torch.full_like(tau_target, tau0)
                decay_start = torch.exp(-dt / tau_start)
            else:
                # default: start from smaller tau (more contractive)
                # e.g. tau_start = max(0.2*tau_target, 0.5)
                tau_start = torch.clamp(0.2 * tau_target, min=0.5)
                decay_start = torch.exp(-dt / tau_start)

            init_tol = tol

            for h in range(H):
                decay_h = _decay_schedule(config, h, H, decay_start, decay_target)
                tau_h = -dt / torch.log(decay_h)  # since decay_h in (0,1), log<0 => tau_h>0
                _set_homotopy_tau(neuron_module, tau_h)

                # optional: loosen tol in early stages (match your current homotopy trick)
                tol = float(config.get("tau_homotopy_tol_stage", 0.1)) if (h < H - 1 and "tau_homotopy_tol_stage" in config) else init_tol

                for k in range(max_iter):
                    total_steps += 1
                    x_prev = x_curr

                    x_shifted = torch.cat([x_boundary_val.unsqueeze(1), x_curr[:, :-1]], dim=1)
                    A, b = neuron_module.get_linear_terms(x_shifted, inputs, use_surrogate=use_surrogate)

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

                    if bound is not None:
                        min_b, max_b = (bound[0], bound[1]) if isinstance(bound, (list, tuple)) else (-bound, bound)
                        x_scan = x_scan.clamp(min=min_b, max=max_b)
                    else:
                        x_scan = x_scan.clamp(-1e3, 1e3)

                    x_curr = solver_strategy.step(x_prev, x_scan, k)

                    diff_norm = torch.max(torch.abs(x_curr - x_prev))
                    curr_norm = torch.max(torch.abs(x_curr))
                    if diff_norm / (curr_norm + 1e-6) < tol:
                        break

            # ensure final tau is exactly target (safety)
            _set_homotopy_tau(neuron_module, tau_target)

        if hasattr(neuron_module, "solver_stats"):
            neuron_module.solver_stats["iter_count"] = int(k)
        else:
            neuron_module.last_solver_steps = int(k)

        ctx.save_for_backward(x_curr, inputs)
        return x_curr

    @staticmethod
    def backward(ctx, grad_output):
        # 反传完全复用 implicit/homotopy 的写法（围绕最终 x_star、最终 tau_target）
        x_star, inputs = ctx.saved_tensors
        neuron_module = ctx.neuron_module
        use_surrogate = ctx.use_surrogate

        params_dict = dict(neuron_module.named_parameters())
        B, T, D, S = x_star.shape

        x_boundary = neuron_module.init_state(B, x_star.device)
        x_in_for_grad = torch.cat([x_boundary.unsqueeze(1), x_star[:, :-1]], dim=1)

        x_in = rearrange(x_in_for_grad, "b t d s -> (b t) d s")
        i_in = rearrange(inputs, "b t d c -> (b t) d c")

        def single_neuron_step(x_s, i_s, p_s_dict):
            module_proxy = copy.copy(neuron_module)
            module_proxy.forward = module_proxy.forward_physics_step
            return functional_call(module_proxy, p_s_dict, (x_s, i_s), kwargs={"use_surrogate": use_surrogate})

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
            grad_params = [g if g is not None else torch.zeros_like(p) for g, p in zip(grads[1:], param_list)]

        return grad_inputs, None, None, None, None, *grad_params