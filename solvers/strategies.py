import torch
import torch.nn.functional as F

class IterationStrategy:
    """Base class for iteration strategies."""
    def step(self, x_prev: torch.Tensor, g_x: torch.Tensor, k: int) -> torch.Tensor:
        """
        x_prev: 上一步的估计值 x_k
        g_x:    物理方程计算出的“建议值” G(x_k) (即 parallel_scan 的结果)
        k:      当前迭代步数
        return: x_{k+1}
        """
        raise NotImplementedError
    

class BoundedStrategy(IterationStrategy):
    """Bounded iteration with per-element jump limits and anti-oscillation."""
    def __init__(self, 
                 base_bound_ratio: float = 0.5, 
                 oscillation_decay: float = 0.5,
                 hard_min: float = None,
                 hard_max: float = None):
        self.base_bound_ratio = base_bound_ratio
        self.oscillation_decay = oscillation_decay
        self.hard_min = hard_min
        self.hard_max = hard_max
        self.prev_delta = None
        self.dynamic_factor = None

    def step(self, x_prev: torch.Tensor, g_x: torch.Tensor, k: int) -> torch.Tensor:
        delta_suggested = g_x - x_prev
        
        if k == 0:
            self.prev_delta = delta_suggested.clone()
            self.dynamic_factor = torch.ones_like(x_prev)
            x_next = g_x
            if self.hard_min is not None:
                x_next = torch.clamp(x_next, min=self.hard_min)
            if self.hard_max is not None:
                x_next = torch.clamp(x_next, max=self.hard_max)
            return x_next

        sign_check = torch.sign(delta_suggested) * torch.sign(self.prev_delta)
        is_oscillating = sign_check < 0
        
        self.dynamic_factor = torch.where(
            is_oscillating,
            self.dynamic_factor * self.oscillation_decay,
            torch.clamp(self.dynamic_factor * 1.1, max=1.0)
        )
        
        abs_bound = (self.base_bound_ratio * torch.abs(x_prev) + 1e-6)
        upper_bound = abs_bound * self.dynamic_factor
        lower_bound = (-torch.abs(x_prev) - 1e-6)
        
        delta_clipped = torch.clamp(delta_suggested, lower_bound, upper_bound)
        x_next = x_prev + delta_clipped
        
        if self.hard_min is not None:
            x_next = torch.clamp(x_next, min=self.hard_min)
        if self.hard_max is not None:
            x_next = torch.clamp(x_next, max=self.hard_max)
            
        self.prev_delta = (x_next - x_prev).clone()
        return x_next
    

class PicardStrategy(IterationStrategy):
    """Damped iteration: x_{k+1} = (1 - beta) * x_k + beta * G(x_k)."""
    def __init__(self, beta=0.5):
        self.beta = beta

    def step(self, x_prev, g_x, k):
        return (1.0 - self.beta) * x_prev + self.beta * g_x

class AndersonStrategy(IterationStrategy):
    """Anderson Acceleration (Type-II) with warm-up and safeguard."""
    def __init__(self, history_size=5, beta=1.0, ridge=1e-8, start_iter=20):
        self.history_size = history_size
        self.beta = beta
        self.ridge = ridge
        self.start_iter = start_iter
        self.X_history = []
        self.F_history = []
        
    def step(self, x_prev, g_x, k):
        res = g_x - x_prev
        
        if k < self.start_iter:
            return 0.5 * x_prev + 0.5 * g_x
            
        B = x_prev.shape[0]
        # 展平所有特征维度 [B, -1]
        flat_x = x_prev.reshape(B, -1) # B, N_feat
        flat_res = res.reshape(B, -1) # B, N_feat
        
        # 更新历史
        self.X_history.append(flat_x)
        self.F_history.append(flat_res)
        
        if len(self.X_history) > self.history_size:
            self.X_history.pop(0)
            self.F_history.pop(0)
        
        m = len(self.X_history)
        
        # 如果历史太短，继续 Picard
        if m <= 1:
             return (1.0 - self.beta) * x_prev + self.beta * g_x
             
        # Stack: [B, m, N_feat]
        G_k = torch.stack(self.F_history, dim=1) # [B, m, N_feat]
        X_k = torch.stack(self.X_history, dim=1)
        
        # 差分: [B, m-1, N_feat]
        delta_F = G_k[:, 1:] - G_k[:, :-1]
        delta_X = X_k[:, 1:] - X_k[:, :-1]
        
        # 当前残差目标: [B, N_feat, 1]
        f_vec = flat_res.unsqueeze(-1)
        
        # Solve: (delta_F @ delta_F^T + ridge*I) @ gamma = delta_F @ f
        
        # df_mat (即 delta_F^T 的角色): [B, N, m-1]
        df_mat = delta_F.transpose(1, 2)
        
        # 1. 计算 H = delta_F @ delta_F^T -> [B, m-1, m-1]
        # 这是一个很小的矩阵 (e.g. 4x4)
        H = torch.bmm(delta_F, df_mat) + self.ridge * torch.eye(m-1, device=x_prev.device).unsqueeze(0)
        
        # 2. 计算 RHS y = delta_F @ f_vec -> [B, m-1, 1]
        y = torch.bmm(delta_F, f_vec)
        
        try:
            # solve: [B, m-1, 1]
            gamma = torch.linalg.solve(H, y) # B,
        except RuntimeError:
            return (1.0 - self.beta) * x_prev + self.beta * g_x

        # Safeguard: fall back to Picard if gamma norm is too large
        if torch.norm(gamma) > 1e4: 
             return (1.0 - self.beta) * x_prev + self.beta * g_x

        # 计算修正量
        # x_{k+1} = x_k + beta * f_k - (delta_X + delta_F) * gamma
        # 这里的数学推导：
        # delta_X: [B, m-1, N] -> Transpose -> [B, N, m-1]
        # df_mat (即 delta_F^T): [B, N, m-1]
        # gamma: [B, m-1, 1]
        
        mat_sum = delta_X.transpose(1, 2) + df_mat
        correction = torch.bmm(mat_sum, gamma).squeeze(-1) # [B, N]
        
        x_next_flat = flat_x + self.beta * flat_res - correction
        
        return x_next_flat.reshape_as(x_prev)

def get_solver_strategy(config: dict) -> IterationStrategy:
    """工厂函数：根据配置返回对应的策略实例"""
    method = config.get('method', 'anderson')
    
    if method == 'anderson':
        return AndersonStrategy(
            history_size=config.get('history_size', 5),
            beta=config.get('beta', 1.0),
            ridge=config.get('ridge', 1e-8),
            start_iter=config.get('start_iter', 20)
        )
    elif method == 'picard' or method == 'damping':
        return PicardStrategy(
            beta=config.get('beta', 0.5)
        )
    elif method == 'bounded':
        return BoundedStrategy(
            base_bound_ratio=config.get('base_bound_ratio', 0.5),
            oscillation_decay=config.get('oscillation_decay', 0.5),
            hard_min=config.get('hard_min', None),
            hard_max=config.get('hard_max', None)
        )
    else:
        return PicardStrategy(beta=0.5)