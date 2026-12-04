import torch

def parallel_scan(A, b, x_init=None):
    """
    通用并行扫描求解线性递归: x_t = A_t * x_{t-1} + b_t
    Args:
        A (torch.Tensor): 递归系数/转移矩阵。
            - Scalar Mode (LIF): Shape [Batch, Time, D]
            - Matrix Mode (Izhi/HH): Shape [Batch, Time, D, D]
        b (torch.Tensor): 输入/偏置项。
            - Shape [Batch, Time, D]
            
    Returns:
        X (torch.Tensor): 状态序列，Shape [Batch, Time, D]
        
    注意:
        该实现假设初始状态 x_{-1} = 0。如果需要非零初始状态，
        可以将其预处理合并到 b[:, 0] 中。
    """
    if A.dim() == b.dim():
        mode = 'scalar'
    elif A.dim() == b.dim() + 1:
        mode = 'matrix'
        assert A.shape[-1] == A.shape[-2] == b.shape[-1], \
            f"Matrix dimension mismatch: A={A.shape}, b={b.shape}"
    else:
        raise ValueError(f"Shape mismatch: A={A.shape}, b={b.shape}")

    if x_init is not None:
        b = b.clone()
        if mode == 'matrix':
            # 确保维度匹配: A[0] is [B, D, D], x_init needs to be vector-like
            if x_init.dim() == b.dim() - 1:
                x_init = x_init.unsqueeze(-1) # [B, D] -> [B, D, 1]
            
            # b[0] += A[0] @ x_init
            contribution = torch.matmul(A[:, 0], x_init).squeeze(-1)
            b[:, 0] = b[:, 0] + contribution
            
        else: # scalar
            contribution = A[:, 0] * x_init
            b[:, 0] = b[:, 0] + contribution
            
    T = A.shape[1]
    
    curr_A = A.clone()
    curr_b = b.clone()
    
    # 2. 倍增法循环 
    num_steps = int(torch.ceil(torch.log2(torch.tensor(T))))
    
    for i in range(num_steps):
        k = 2 ** i
        
        
        if k >= T:
            break
            
        A_prev = curr_A[:, :-k]
        b_prev = curr_b[:, :-k]
        
        A_curr = curr_A[:, k:]
        b_curr = curr_b[:, k:]
        
        if mode == 'matrix':
            # 矩阵乘法: [B, T-k, D, D] @ [B, T-k, D, D]
            A_new = torch.matmul(A_curr, A_prev)
            
            # 矩阵向量乘: [B, T-k, D, D] @ [B, T-k, D, 1] -> [B, T-k, D, 1]
    
            b_new = torch.matmul(A_curr, b_prev.unsqueeze(-1)).squeeze(-1) + b_curr
            
        else: # scalar
    
            A_new = A_curr * A_prev
            b_new = A_curr * b_prev + b_curr
            
    
        curr_A = torch.cat([curr_A[:, :k], A_new], dim=1)
        curr_b = torch.cat([curr_b[:, :k], b_new], dim=1)
        
    return curr_b

def combine(A_L, b_L, A_R, b_R):
    """
    组合左半段 (A_L, b_L) 和右半段 (A_R, b_R) 的结果。
    Args:
        A_L: 左半段的转移矩阵/系数
        b_L: 左半段的输入/偏置
        A_R: 右半段的转移矩阵/系数
        b_R: 右半段的输入/偏置
        
    Returns:
        A_combined: 组合后的转移矩阵/系数
        b_combined: 组合后的输入/偏置
    """
    if A_L.dim() == b_L.dim() + 1:
        # Matrix Mode
        A_combined = torch.matmul(A_R, A_L)
        b_combined = torch.matmul(A_R, b_L.unsqueeze(-1)).squeeze(-1) + b_R
    else:
        # Scalar Mode
        A_combined = A_R * A_L
        b_combined = A_R * b_L + b_R
        
    return A_combined, b_combined


def parallel_scan_discarded(A, b, x_init=None):
    """
    Fast GPU-friendly parallel scan for linear recurrences.

    This uses a Hillis–Steele style doubling scheme (O(T log T) flops) but
    avoids `torch.cat` and keeps each step as a small number of large batched
    ops, which is typically faster on GPU for small state sizes (e.g., 2x2).

    Args:
        A (torch.Tensor): 递归系数/转移矩阵。
            - Scalar Mode (LIF): Shape [Batch, Time, D]
            - Matrix Mode (Izhi/HH): Shape [Batch, Time, D, D]
        b (torch.Tensor): 输入/偏置项。
            - Shape [Batch, Time, D]
            
    Returns:
        X (torch.Tensor): 状态序列，Shape [Batch, Time, D]
    """
    if A.dim() == b.dim():
        mode = 'scalar'
    elif A.dim() == b.dim() + 1:
        mode = 'matrix'
        assert A.shape[-1] == A.shape[-2] == b.shape[-1], \
            f"Matrix dimension mismatch: A={A.shape}, b={b.shape}"
    else:
        raise ValueError(f"Shape mismatch: A={A.shape}, b={b.shape}")

    # Scalar mode is extremely fast with the original doubling+cat scheme.
    # In practice on GPU for small state sizes, this can outperform Blelloch
    # style scans due to fewer/simpler kernels.
    if mode == 'scalar':
        return parallel_scan_old(A, b, x_init=x_init)

    if x_init is not None:
        if mode == 'matrix':
            if x_init.dim() == b.dim() - 1:
                x_init = x_init.unsqueeze(-1) # [B, D] -> [B, D, 1]
            contribution = torch.matmul(A[:, 0], x_init).squeeze(-1)
            b = b.clone()
            b[:, 0] = b[:, 0] + contribution
            
        else: # scalar
            contribution = A[:, 0] * x_init
            b = b.clone()
            b[:, 0] = b[:, 0] + contribution
            
    T = A.shape[1]

    if T == 0:
        return b

    curr_A = A.clone()
    curr_b = b.clone()

    k = 1
    while k < T:
        A_prev = curr_A[:, :-k].clone()
        b_prev = curr_b[:, :-k].clone()
        A_curr = curr_A[:, k:].clone()
        b_curr = curr_b[:, k:].clone()

        if mode == 'matrix':
            A_new = torch.matmul(A_curr, A_prev)
            b_new = torch.matmul(A_curr, b_prev.unsqueeze(-1)).squeeze(-1) + b_curr
        else:
            A_new = A_curr * A_prev
            b_new = A_curr * b_prev + b_curr

        curr_A[:, k:] = A_new
        curr_b[:, k:] = b_new
        k <<= 1

    return curr_b


    
    

# ==========================================
# 单元测试 (Unit Tests)
# ==========================================
if __name__ == "__main__":
    print("Running parallel_scan unit tests...")
    
    # 1. 串行版本作为 Ground Truth
    def sequential_scan(A, b):
        B, T, D = b.shape
        X = []
        x_curr = torch.zeros(B, D, device=b.device, dtype=b.dtype)
        
        for t in range(T):
            if A.dim() == 4: # Matrix
                # A[t]: [B, D, D], x_curr: [B, D]
                # Ax = (A @ x.unsqueeze(-1)).squeeze(-1)
                Ax = torch.matmul(A[:, t], x_curr.unsqueeze(-1)).squeeze(-1)
                x_curr = Ax + b[:, t]
            else: # Scalar
                x_curr = A[:, t] * x_curr + b[:, t]
            X.append(x_curr)
            
        return torch.stack(X, dim=1)

    torch.manual_seed(42)
    BATCH = 5
    TIME = 100  
    DIM = 5     # simulates Izhikevich
    
    dtype = torch.float64
    
    print("\n[Test 1] Matrix Mode (Izhikevich Structure)...")
    # NOTE: If A is unconstrained N(0,1), this recurrence can be extremely unstable.
    # Tree-reduction (parallel scan) and strict sequential evaluation differ in
    # floating-point parenthesization, and the numerical error can explode.
    # In practice (e.g., neuron linearizations), A is typically closer to stable.
    A_mat = (0.1 * torch.randn(BATCH, TIME, DIM, DIM, dtype=dtype)).requires_grad_()
    b_mat = torch.randn(BATCH, TIME, DIM, dtype=dtype, requires_grad=True)
    
    # 并行计算
    x_par = parallel_scan(A_mat, b_mat)
    # 串行计算 (Ground Truth)
    x_seq = sequential_scan(A_mat, b_mat)
    
    diff = (x_par - x_seq).abs().max()
    print(f"Max Difference: {diff.item():.2e}")
    assert diff < 1e-5, "Matrix scan output mismatch!"
    
    # 验证反向传播 (Autograd)
    loss = x_par.sum()
    loss.backward()
    print(f"Gradient Check: A.grad exists? {A_mat.grad is not None}")
    assert A_mat.grad is not None, "Gradient flow failed!"
    print(">> Matrix Mode Passed.")

    # --- Test Case B: Scalar Mode (LIF 场景) ---
    print("\n[Test 2] Scalar Mode (LIF Structure)...")
    A_sca = (0.1 * torch.randn(BATCH, TIME, DIM, dtype=dtype)).requires_grad_()
    b_sca = torch.randn(BATCH, TIME, DIM, dtype=dtype, requires_grad=True)
    
    x_par_s = parallel_scan(A_sca, b_sca)
    x_seq_s = sequential_scan(A_sca, b_sca)
    
    diff_s = (x_par_s - x_seq_s).abs().max()
    print(f"Max Difference: {diff_s.item():.2e}")
    assert diff_s < 1e-5, "Scalar scan output mismatch!"
    print(">> Scalar Mode Passed.")
    
    print("\nALL TESTS PASSED. OPS READY.")