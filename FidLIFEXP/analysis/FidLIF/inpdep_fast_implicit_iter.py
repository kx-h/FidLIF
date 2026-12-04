"""InpdepFastImplicitSolver with iteration recording."""

import torch
import torch.nn as nn
from torch.autograd import Function
from typing import Optional

import sys
sys.path.append("/gemini/code/")
from FidLIF.ops.official_scan import triton_official_scan, triton_reverse_scan
from FidLIF.solvers.strategies import get_solver_strategy


class InpdepFastImplicitSolver_Record(Function):
    
    """
    #################################################################
    #### Recording version of InpdepFastImplicitSolver           ####
    #### for debugging and analysis.                             ####
    #### Only add iteration recording,                           ####
    #### no other changes compared to InpdepFastImplicitSolver.  ####
    #################################################################
    
    Fast implicit solver for input-dependent FastLIF dynamics.

    Forward signature:
        apply(inputs, neuron_module, use_surrogate, explicit_guess, bound,
              ext_tau, ext_R, log_dt, v_rest, v_th)

    Backward returns:
        grad_inputs, None, None, None, None,
        grad_ext_tau, grad_ext_R,
        grad_log_dt, grad_v_rest, grad_v_th
    """

    @staticmethod
    def forward(
        ctx,
        inputs: torch.Tensor,           # [B, T, D, 1]
        neuron_module: nn.Module,       # InpdepFastLIFDynamics
        use_surrogate: bool,
        explicit_guess: Optional[torch.Tensor],
        bound: tuple,
        ext_tau: torch.Tensor,          # [B, T, D]  input-dependent
        ext_R: torch.Tensor,            # [B, T, D]  input-dependent
        log_dt: torch.Tensor,           # [D] nn.Parameter
        v_rest: torch.Tensor,           # [D] nn.Parameter
        v_th: torch.Tensor,             # [D] nn.Parameter
    ) -> torch.Tensor:
        """
        Fixed-point forward pass using parallel scan.

        Returns v [B, T, D, 1].
        """
        config = neuron_module.solver_config
        max_iter = int(config.get("max_iter", 50))
        solver_strategy = get_solver_strategy(config)
        tol = config.get("tol", 1e-5)

        temp_sche = getattr(neuron_module, "temperature_schedule", None)
        has_temp_sche = isinstance(temp_sche, (list, tuple))

        with torch.no_grad():
            assert inputs.dim() == 4 and inputs.shape[-1] == 1
            B, T, D, _ = inputs.shape

            # Validate external param shapes
            assert ext_tau.shape == (B, T, D), \
                f"ext_tau must be [B,T,D], got {tuple(ext_tau.shape)}"
            assert ext_R.shape == (B, T, D), \
                f"ext_R must be [B,T,D], got {tuple(ext_R.shape)}"

            device = inputs.device
            I_in3 = inputs[..., 0]  # [B, T, D]

            x_init = neuron_module.init_state(batch_size=B, device=device)  # [B, D, 1]
            x_init3 = x_init[..., 0]  # [B, D]

            if explicit_guess is None:
                x_current3 = x_init3.unsqueeze(1).expand(B, T, D).clone()
            else:
                assert explicit_guess.shape == (B, T, D, 1)
                x_current3 = explicit_guess[..., 0].contiguous()

            x_shifted3 = torch.empty_like(x_current3)
            
            # Record history of x_current3 at each iteration
            x_history = []
            k = 0  # default if max_iter == 0
            
            if max_iter == 0:
                # No iteration — just use the explicit guess as-is
                x_history.append(x_current3.clone())
            else:
                for k in range(max_iter):
                    if has_temp_sche:
                        neuron_module.temperature = (
                            temp_sche[k] if k < len(temp_sche) else temp_sche[-1]
                        )

                    x_prev3 = x_current3
                    x_shifted3[:, 0].copy_(x_init3)
                    x_shifted3[:, 1:].copy_(x_prev3[:, :-1])

                    A3, b3 = neuron_module.triton_compute_A_b(
                        x_shifted3, I_in3, ext_tau, ext_R,
                        use_surrogate=use_surrogate,
                    )

                    A3 = A3.contiguous()
                    b3 = b3.contiguous()

                    # fold initial state into b[:, 0]
                    b3[:, 0].add_(A3[:, 0] * x_init3)

                    x_scan3 = triton_official_scan(A3, b3, x_init=None)  # [B, T, D]

                    if bound is not None:
                        min_b, max_b = bound
                        x_scan3 = x_scan3.clamp(
                            min=min_b.to(x_scan3.dtype),
                            max=max_b.to(x_scan3.dtype),
                        )

                    x_current3 = solver_strategy.step(x_prev3, x_scan3, k)
                    
                    # Record the current iteration's result
                    x_history.append(x_current3.clone())
                    
                    diff_norm = torch.max(torch.abs(x_current3 - x_prev3))
                    curr_norm = torch.max(torch.abs(x_current3))
                    rel_diff = diff_norm / (curr_norm + 1e-6)
                    if rel_diff < tol:
                        break

        ctx.neuron_module = neuron_module
        ctx.use_surrogate = use_surrogate
        ctx.temperature = float(getattr(neuron_module, "temperature", 1.0))

        # Save tensors needed for backward
        ctx.save_for_backward(x_current3, I_in3, x_init3, ext_tau, ext_R)

        # return the final result and the history of iterations for analysis
        x_history_tensor = torch.stack(x_history, dim=0)  # [num_iters, B, T, D]
        return x_current3.unsqueeze(-1), x_history_tensor, k  # [B, T, D, 1], [num_iters, B, T, D]

    @staticmethod
    def backward(ctx, *grad_outputs):
        """
        Backward pass: adjoint solve + parameter gradient computation.

        Accepts variable number of grad outputs because forward returns
        (states, x_history, k) — only the first (states) carries gradient.
        """
        grad_output = grad_outputs[0]  # only the main output needs grad
        neuron_module = ctx.neuron_module
        use_surrogate = ctx.use_surrogate
        temperature_used = float(getattr(
            ctx, "temperature",
            getattr(neuron_module, "temperature", 1.0),
        ))

        x_star3, I_in3, x_init3, ext_tau, ext_R = ctx.saved_tensors
        B, T, D = x_star3.shape
        assert grad_output.shape == (B, T, D, 1)

        with torch.no_grad():
            g3 = grad_output[..., 0]  # [B, T, D]

            # ── 1) Build v_prev3: aligned with time ──
            v_prev3 = torch.empty_like(x_star3)
            v_prev3[:, 0].copy_(x_init3)
            v_prev3[:, 1:].copy_(x_star3[:, :-1])

            # ── 2) Get A, dI (Triton fused) ──
            A3, dI3 = neuron_module.triton_compute_A_dI(
                v_prev3, I_in3, ext_tau, ext_R,
                use_surrogate=use_surrogate,
                temperature_override=temperature_used,
            )

            # ── 3) Solve adjoint y via reverse scan ──
            y3 = triton_reverse_scan(A3, g3)

            # ── 4) grad_inputs = y * dI ──
            grad_inputs3 = y3 * dI3
            grad_inputs = grad_inputs3.unsqueeze(-1)  # [B, T, D, 1]

            del A3, dI3, grad_inputs3, g3

            # ── 5) Run fused backward kernel → 5 partials × y ──
            y_dtau, y_dR, y_dlog_dt, y_dv_rest, y_dv_th = \
                neuron_module.triton_backward_partials(
                    v_prev3, I_in3, y3, ext_tau, ext_R,
                    use_surrogate=use_surrogate,
                    temperature_override=temperature_used,
                )

            # ── 6) External: per-element [B,T,D], NO sum → autograd chains ──
            grad_ext_tau = y_dtau    # [B, T, D]
            grad_ext_R   = y_dR      # [B, T, D]

            # ── 7) Static: sum over (B,T) → [D] ──
            grad_log_dt = y_dlog_dt.sum(dim=(0, 1))   # [D]
            grad_v_rest = y_dv_rest.sum(dim=(0, 1))   # [D]
            grad_v_th   = y_dv_th.sum(dim=(0, 1))     # [D]

            del v_prev3, I_in3, y3, y_dtau, y_dR, y_dlog_dt, y_dv_rest, y_dv_th

        return (
            grad_inputs,   # inputs
            None,          # neuron_module
            None,          # use_surrogate
            None,          # explicit_guess
            None,          # bound
            grad_ext_tau,  # ext_tau [B,T,D] → autograd
            grad_ext_R,    # ext_R   [B,T,D] → autograd
            grad_log_dt,   # log_dt  [D] → optimizer
            grad_v_rest,   # v_rest  [D] → optimizer
            grad_v_th,     # v_th    [D] → optimizer
        )
