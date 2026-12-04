import torch
import torch.nn as nn
from torch.autograd import Function
from torch.func import jacrev, vmap, functional_call
from einops import rearrange
from FidLIF.ops.scan import parallel_scan
import copy
from FidLIF.solvers.strategies import get_solver_strategy
from FidLIF.dynamics.BenchLIF import BenchLIFDynamics
class ParallelFixedPointSolver(Function):

    @staticmethod
    def forward(ctx, inputs: torch.Tensor, neuron_module: nn.Module, 
                use_surrogate: bool, explicit_guess: torch.Tensor, 
                bound, *params_values) -> torch.Tensor:
        """
        注意参数顺序：
        1. inputs (Tensor) -> 需要梯度
        2. neuron_module (Object) -> None
        3. use_surrogate (bool) -> None
        4. explicit_guess (Tensor/None) -> None (通常不需要对猜测求导)
        5. bound (Any) -> None
        6. *params_values (Tensors) -> 需要梯度 (对应 *grad_params)
        """
        
        # 1. 保存配置和非 Tensor 上下文
        ctx.neuron_module = neuron_module
        ctx.use_surrogate = use_surrogate
        
        # 2. 运行前向计算 (No Grad)
        config = neuron_module.solver_config
        tol = config.get('tol', 1e-5)
        max_iter = config.get('max_iter', 50) # 建议设高一点
        beta = config.get('beta', 0.5)
        
        solver_strategy = get_solver_strategy(config)
        
        ########
        ## 记录
        
                # -------------------------
        # Optional: record iteration history (disabled by default)
        # -------------------------
        record_history = bool(config.get("record_history", False))
        history_stride = int(config.get("history_stride", 1))
        history_last_n = int(config.get("history_last_n", 0))  # 0 => keep all (can be large)

        monitor_spikes = bool(config.get("monitor_spikes", False))
        spike_state_index = int(config.get("spike_state_index", 0))  # usually 0 == membrane voltage
        spike_margin = float(config.get("spike_margin", 0.02))

        # store spikes for ONE probe neuron (cheap + good for visualization)
        store_spikes_last_n = int(config.get("store_spikes_last_n", 0))  # 0 => don't store
        probe_b = int(config.get("probe_b", 0))
        probe_d = int(config.get("probe_d", 0))
        store_state_history = bool(config.get("store_state_history", False))
        store_state_on_cpu = bool(config.get("store_state_on_cpu", False))
        record_linear_terms_norm = bool(config.get("record_linear_terms_norm", False))
        linear_terms_on_cpu = bool(config.get("linear_terms_on_cpu", False))
        linear_terms_dtype = config.get("linear_terms_dtype", "float16")  # "float16" or "float32"

        
        history = None
        prev_spk = None
        if record_history:
            if not hasattr(neuron_module, "solver_stats") or not isinstance(getattr(neuron_module, "solver_stats"), dict):
                neuron_module.solver_stats = {}

            history = {
                "k": [],
                "rel_step_max": [],
                "abs_step_max": [],
                "abs_step_mean": [],
                "resid_max": [],
                "resid_mean": [],
                "clamp_hit_frac": [],
                "spike_flip_frac": [],
                "near_th_frac": [],
            }
            if record_linear_terms_norm:
                history["A_norm_T"] = []  # list of [T]
                history["b_norm_T"] = []  # list of [T]
            if store_spikes_last_n > 0:
                history["spikes_probe"] = []
            if store_state_history:
                history["x_curr"] = []
        
        ## 记录结束
        ########
        
        
        with torch.no_grad():
            B, T = inputs.shape[0], inputs.shape[1]
            device = inputs.device
            
            # 物理系统初值
            x_boundary_val = neuron_module.init_state(B, device)
            
            # 迭代初值
            if explicit_guess is not None:
                x_curr = explicit_guess
            else:
                x_curr = rearrange(x_boundary_val, 'b d s -> b 1 d s').expand(-1, T, -1, -1).clone()
        
        
            
            
            # --- Newton Iteration Loop ---
            for k in range(max_iter):
                x_prev = x_curr
                
                # 构造 shifted input (Time Shift for Causality)
                x_boundary_expanded = x_boundary_val.unsqueeze(1)
                x_shifted = torch.cat([x_boundary_expanded, x_curr[:, :-1]], dim=1)
                if hasattr(neuron_module, "temperature_schedule"):
                    temp_sche = getattr(neuron_module, "temperature_schedule")
                    if isinstance(temp_sche, (list, tuple)):
                        temp = temp_sche[k] if k < len(temp_sche) else temp_sche[-1]
                        neuron_module.temperature = temp

                A, b = neuron_module.get_linear_terms(x_shifted, inputs, use_surrogate=use_surrogate)
                
                ####记录A,b
                if record_history and (k % history_stride == 0 or k == max_iter - 1):

                    if record_linear_terms_norm:
                        # A: [B,T,D,S,S] or [B,T,D,S]
                        A_det = A.detach()
                        b_det = b.detach()

                        # flatten per time step -> norm over (D,S,...) ; then mean over batch
                        A_bt = A_det.reshape(A_det.shape[0], A_det.shape[1], -1)  # [B,T,N]
                        b_bt = b_det.reshape(b_det.shape[0], b_det.shape[1], -1)  # [B,T,N]

                        A_norm_T = torch.linalg.vector_norm(A_bt, dim=-1).mean(dim=0)  # [T]
                        b_norm_T = torch.linalg.vector_norm(b_bt, dim=-1).mean(dim=0)  # [T]

                        if linear_terms_dtype == "float16":
                            A_norm_T = A_norm_T.to(torch.float16)
                            b_norm_T = b_norm_T.to(torch.float16)

                        if linear_terms_on_cpu:
                            A_norm_T = A_norm_T.cpu()
                            b_norm_T = b_norm_T.cpu()

                        history["A_norm_T"].append(A_norm_T)
                        history["b_norm_T"].append(b_norm_T)
                ####记录结束
                
                
                
                
                # 展平与并行扫描
                if A.dim() == 5: # Matrix Mode
                    A_flat = rearrange(A, 'b t d s1 s2 -> (b d) t s1 s2')
                    b_flat = rearrange(b, 'b t d s -> (b d) t s')
                    x_init_flat = rearrange(x_boundary_val, 'b d s -> (b d) s 1')
                else: # Scalar Mode
                    A_flat = rearrange(A, 'b t d s -> (b d) t s')
                    b_flat = rearrange(b, 'b t d s -> (b d) t s')
                    x_init_flat = rearrange(x_boundary_val, 'b d s -> (b d) s')

                x_scan_flat = parallel_scan(A_flat, b_flat, x_init=x_init_flat)
                x_scan = rearrange(x_scan_flat, '(b d) t s -> b t d s', b=B)
                
                if torch.isnan(x_scan).any() or torch.isinf(x_scan).any():
                   mask_fail = torch.isnan(x_scan) | torch.isinf(x_scan)
                   x_scan = torch.where(mask_fail, x_prev, x_scan)

                # 2. Bound Clamp (源头限制)
                if bound is not None:
                    if isinstance(bound, (list, tuple)):
                        min_b, max_b = bound[0], bound[1]
                    else:
                        min_b, max_b = -bound, bound
                    x_scan = x_scan.clamp(min=min_b, max=max_b)
                else:
                    x_scan = x_scan.clamp(-1e3, 1e3)
                # Damping
                # x_curr = (1.0 - beta) * x_prev + beta * x_scan
                x_curr = solver_strategy.step(x_prev, x_scan, k)
                
                ##### 记录指标
            
                if record_history and (k % history_stride == 0 or k == max_iter - 1):
                        # step metrics (after strategy update)
                        step = (x_curr - x_prev).abs()
                        abs_step_max = float(step.max().item())
                        abs_step_mean = float(step.mean().item())
                        curr_norm_local = torch.max(torch.abs(x_curr))
                        rel_step_max = abs_step_max / float(curr_norm_local.item() + 1e-6)

                        # fixed-point residual f(x)=G(x)-x (use clamped x_scan as G(x_prev))
                        resid = (x_scan - x_prev).abs()
                        resid_max = float(resid.max().item())
                        resid_mean = float(resid.mean().item())

                        # clamp hit fraction (helps diagnose "stuck because of bounds")
                        clamp_hit_frac = float("nan")
                        if bound is not None:
                            if isinstance(bound, (list, tuple)):
                                min_b, max_b = bound[0], bound[1]
                            else:
                                min_b, max_b = -bound, bound

                            min_bt = min_b.to(x_scan.device) if torch.is_tensor(min_b) else torch.tensor(min_b, device=x_scan.device, dtype=x_scan.dtype)
                            max_bt = max_b.to(x_scan.device) if torch.is_tensor(max_b) else torch.tensor(max_b, device=x_scan.device, dtype=x_scan.dtype)

                            # broadcast to x_scan shape
                            while min_bt.ndim < x_scan.ndim:
                                min_bt = min_bt.view(*([1] * (x_scan.ndim - min_bt.ndim)), *min_bt.shape)
                                max_bt = max_bt.view(*([1] * (x_scan.ndim - max_bt.ndim)), *max_bt.shape)

                            eps_b = 1e-6
                            hit = (x_scan <= (min_bt + eps_b)) | (x_scan >= (max_bt - eps_b))
                            clamp_hit_frac = float(hit.to(torch.float32).mean().item())

                        # spike flip / near-threshold stats (optional, only if module has v_th)
                        spike_flip_frac = float("nan")
                        near_th_frac = float("nan")
                        if monitor_spikes and hasattr(neuron_module, "v_th") and x_curr.shape[-1] > spike_state_index:
                            v = x_curr[..., spike_state_index]  # [B,T,D]

                            v_th = getattr(neuron_module, "v_th")
                            if torch.is_tensor(v_th):
                                v_th_det = v_th.detach()
                                if v_th_det.ndim == 0:
                                    v_th_view = v_th_det.view(1, 1, 1)
                                else:
                                    v_th_view = v_th_det.view(1, 1, -1)
                            else:
                                v_th_view = torch.tensor(float(v_th), device=v.device, dtype=v.dtype).view(1, 1, 1)

                            spk = (v >= v_th_view)
                            near = (v - v_th_view).abs() < float(spike_margin)
                            near_th_frac = float(near.to(torch.float32).mean().item())

                            if prev_spk is not None:
                                spike_flip_frac = float((spk != prev_spk).to(torch.float32).mean().item())
                            prev_spk = spk

                            if store_spikes_last_n > 0:
                                pb = max(0, min(int(probe_b), spk.shape[0] - 1))
                                pd = max(0, min(int(probe_d), spk.shape[2] - 1))
                                history["spikes_probe"].append(spk[pb, :, pd].to(torch.uint8).cpu())

                        history["k"].append(int(k))
                        history["rel_step_max"].append(float(rel_step_max))
                        history["abs_step_max"].append(float(abs_step_max))
                        history["abs_step_mean"].append(float(abs_step_mean))
                        history["resid_max"].append(float(resid_max))
                        history["resid_mean"].append(float(resid_mean))
                        history["clamp_hit_frac"].append(float(clamp_hit_frac))
                        history["spike_flip_frac"].append(float(spike_flip_frac))
                        history["near_th_frac"].append(float(near_th_frac))

                        if store_state_history:
                            x_save = x_curr.detach()
                            if store_state_on_cpu:
                                x_save = x_save.to("cpu")
                            history["x_curr"].append(x_save)
                    
                ##### 记录结束
                
                # Convergence Check
                diff_norm = torch.max(torch.abs(x_curr - x_prev))
                curr_norm = torch.max(torch.abs(x_curr))
                
                if diff_norm / (curr_norm + 1e-6) < tol:
                    # print(f"   [Solver] Converged in {k+1} iterations. Relative Max Diff: {diff_norm / (curr_norm + 1e-6):.2e} < {tol}")
                    break
        
        if k == max_iter - 1:
            diff_norm = torch.max(torch.abs(x_curr - x_prev))
            curr_norm = torch.max(torch.abs(x_curr))
            # print(f"   [Solver] Reached max iterations. Relative Max Diff: {diff_norm / (curr_norm + 1e-6):.2e} >= {tol}")
        
        if hasattr(neuron_module, 'solver_stats'):
             # 如果已经有 stats 字典，就更新
            neuron_module.solver_stats['iter_count'] = k + 1
            neuron_module.last_solver_steps = k + 1
        else:
            # 否则直接挂一个属性
            neuron_module.last_solver_steps = k + 1
        
        
        ### 记录
        # --- finalize history (optional) ---
        if record_history and history is not None:
            if history_last_n and history_last_n > 0:
                for kk, vv in history.items():
                    if isinstance(vv, list):
                        history[kk] = vv[-history_last_n:]

            neuron_module.solver_stats["history"] = history

            # lightweight summary
            last_rel = float((diff_norm / (curr_norm + 1e-6)).item())
            neuron_module.solver_stats["last_rel_step_max"] = last_rel
            neuron_module.solver_stats["converged_by_tol"] = bool(last_rel < tol)
            neuron_module.solver_stats["stop_reason"] = "tol" if last_rel < tol else "max_iter"
        ### 记录结束
        
        
        # 3. 保存 Tensor 用于反向传播
        ctx.save_for_backward(x_curr, inputs)
        
        return x_curr

    @staticmethod
    def backward(ctx, grad_output):
        x_star, inputs = ctx.saved_tensors
        neuron_module = ctx.neuron_module
        use_surrogate = ctx.use_surrogate
        if isinstance(neuron_module, BenchLIFDynamics):
            save4forward = neuron_module.solver_config['linear_terms_mode']  # 先保存原来的设置
            neuron_module.solver_config['linear_terms_mode'] = 'analytic_ste'  # 强制使用解析梯度（不使用随机采样）
        # 准备参数字典用于 functional_call
        # params_values 是 forward 传进来的，但我们需要 name-to-tensor 的映射
        params_dict = dict(neuron_module.named_parameters())
        
        B, T, D, S = x_star.shape
        x_boundary = neuron_module.init_state(B, x_star.device)
        x_boundary_expanded = x_boundary.unsqueeze(1)
        # x_in_for_grad: [x_{-1}, x_0, ..., x_{T-2}]
        x_in_for_grad = torch.cat([x_boundary_expanded, x_star[:, :-1]], dim=1)
        # --- Jacobian Calculation Setup ---
        x_in = rearrange(x_in_for_grad, 'b t d s -> (b t) d s')
        i_in = rearrange(inputs, 'b t d c -> (b t) d c')
        
        # 定义单步微分函数 (Proxy Trick)
        def single_neuron_step(x_s, i_s, p_s_dict):
            # [关键] 使用浅拷贝 (Shallow Copy) 创建替身
            module_proxy = copy.copy(neuron_module)
            # 重定向 forward 到 物理方程
            module_proxy.forward = module_proxy.forward_physics_step
            # 调用替身
            return functional_call(
                module_proxy, 
                p_s_dict, 
                (x_s, i_s), 
                kwargs={"use_surrogate": use_surrogate}
            )

        # --- Automatic Differentiation (vmap + jacrev) ---
        # 1. 单个样本的 Jacobian
        jac_single = jacrev(single_neuron_step, argnums=0)
        
        # 2. 空间维度 (D) 并行
        # params_in_dims_d: 参数是否有 neuron 维度? 
        # Izhikevich 的参数通常是 [D]，所以 dim=0。如果是共享参数则是 None。
        # 为了通用，我们假设所有 Parameter 第一维都是 D (或者 1 广播)
        # 这里的处理需要稍微小心，如果某些参数是标量，vmap 会报错。
        # 稳妥起见，我们假设 BaseParallelNeuron 保证了参数形状是 [D] 或 [1]
        params_in_dims_d = {k: 0 if p.ndim > 0 and p.shape[0] == D else None for k, p in params_dict.items()}
        jac_spatial = vmap(jac_single, in_dims=(0, 0, params_in_dims_d))
        
        # 3. 时间维度 (B*T) 并行
        # 参数在时间上共享，所以是 None
        params_in_dims_n = {k: None for k in params_dict.keys()}
        jac_temporal = vmap(jac_spatial, in_dims=(0, 0, params_in_dims_n))
        
        # 计算 J: [(B T), D, S, S]
        J_flat = jac_temporal(x_in, i_in, params_dict)
        J_scan = rearrange(J_flat, '(b t) d s1 s2 -> (b d) t s1 s2', b=B)

        # --- Solve Adjoint System (I - J)^T * y = g ---
        J_T = J_scan.transpose(-1, -2)
        grad_flat = rearrange(grad_output, 'b t d s -> (b d) t s')
        
        # Time Reversal Scan
        # 1. 翻转时间轴
        J_T_flipped = torch.flip(J_T, dims=[1])
        grad_flipped = torch.flip(grad_flat, dims=[1])
        
        A_adjoint = torch.zeros_like(J_T_flipped)
        A_adjoint[:, 1:] = J_T_flipped[:, :-1] 
        
        y_flipped = parallel_scan(A_adjoint, grad_flipped)
        
        y_flat = torch.flip(y_flipped, dims=[1])
        y_reshaped = rearrange(y_flat, '(b d) t s -> b t d s', b=B)
        
        # --- VJP: Distribute Gradients ---
        with torch.enable_grad():
            x_in_detach = x_in_for_grad.detach().requires_grad_(True)
            inputs_detach = inputs.detach().requires_grad_(True)
            param_list = list(neuron_module.parameters())
            # 再次使用 Proxy 算 VJP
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
            grad_params = [g if g is not None else torch.zeros_like(p) 
                           for g, p in zip(grads[1:], param_list)]

        # 恢复 neuron_module 的原始配置（如果之前修改过）
        if isinstance(neuron_module, BenchLIFDynamics):
            neuron_module.solver_config['linear_terms_mode'] = save4forward
        
        # [关键] 返回值对齐
        # Forward Args: (inputs, neuron_module, use_surrogate, explicit_guess, bound, *params)
        # Returns:      (g_in,   None,          None,          None,           None,  *g_params)
        
        return grad_inputs, None, None, None, None, *grad_params