"""FidLIF.ops.official_scan

Triton-based parallel scan for first-order linear recurrences:
    x_t = a_t * x_{t-1} + b_t    (x_{-1} = 0)

Accepts [B, T, D] directly — NO internal copies.
"""

from __future__ import annotations
import torch
import triton
import triton.language as tl


@triton.jit
def _linrec_combine(a1, b1, a2, b2):
    a_out = a2 * a1
    b_out = a2 * b1 + b2
    return a_out, b_out


@triton.jit
def _official_linear_scan_kernel(
    a_ptr, b_ptr, out_ptr,
    B, D,
    T: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    直接处理 [B, T, D] C-contiguous 布局，无需 layout 转换。
    B*D 个 program，每个处理一个 (b,d) 对的 T 长序列。
    时间维 stride = D。
    """
    seq_idx = tl.program_id(0)   # 0 .. B*D-1
    b_idx = seq_idx // D
    d_idx = seq_idx % D

    # (b, 0, d) 的基地址
    base = b_idx * T * D + d_idx

    a_ptr = a_ptr + base
    b_ptr = b_ptr + base
    out_ptr = out_ptr + base

    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < T

    # 时间维 stride = D（在 [B,T,D] C-contiguous 布局中）
    a = tl.load(a_ptr + offsets * D, mask=mask, other=1.0)
    b = tl.load(b_ptr + offsets * D, mask=mask, other=0.0)

    _, b_scan = tl.associative_scan((a, b), axis=0, combine_fn=_linrec_combine)

    tl.store(out_ptr + offsets * D, b_scan, mask=mask)


def triton_official_scan(A: torch.Tensor, b: torch.Tensor,
                         x_init: torch.Tensor | None = None) -> torch.Tensor:
    """Parallel scan for [B, T, D] inputs. Zero internal copies."""
    assert A.is_contiguous() and b.is_contiguous()
    assert A.dim() == 3, f"Expected 3D [B,T,D], got {A.dim()}D"
    B, T, D = A.shape

    if T > 16384*2:
        raise ValueError(f"T={T} > 4096; chunking required.")

    if x_init is not None:
        # fold x_init into b[:,0] — clone because we modify
        b = b.clone()
        b[:, 0] = b[:, 0] + A[:, 0] * x_init

    out = torch.empty_like(b)            # [B, T, D] — no layout change!
    BLOCK_SIZE = triton.next_power_of_2(T)
    grid = (B * D,)

    _official_linear_scan_kernel[grid](
        A, b, out,
        B, D,
        T=T, BLOCK_SIZE=BLOCK_SIZE,
    )
    return out



@triton.jit
def _reverse_linear_scan_kernel(
    A_ptr,          # [B, T, D] 前向 A
    g_ptr,          # [B, T, D] 前向 g（= grad_output）
    y_out_ptr,      # [B, T, D] 输出伴随状态 y（前向顺序）
    B, D,
    T: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    逆向扫描，直接在 kernel 内完成：
      g_rev[r] = g[T-1-r]           (逆向加载 g)
      a_scan[0] = 0, a_scan[r] = A[T-r]  (逆向加载 A)
      scan → y_rev
      y[t] = y_rev[T-1-t]           (逆向写出)

    零额外显存分配！不需要 flip/g_rev/A_rev/y_rev/y3 中间张量。
    """
    seq_idx = tl.program_id(0)
    b_idx = seq_idx // D
    d_idx = seq_idx % D

    base = b_idx * T * D + d_idx

    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < T

    # ── 构建逆向扫描输入 ──
    # b_scan[r] = g[T-1-r]
    t_for_b = T - 1 - offsets
    b_scan = tl.load(g_ptr + base + t_for_b * D, mask=mask, other=0.0)

    # a_scan[0] = 0; a_scan[r] = A[T-r]  (r ≥ 1)
    t_for_a = T - offsets          # r=0 → T (OOB), r=1 → T-1, r=2 → T-2, ...
    a_scan = tl.where(
        offsets == 0,
        0.0,
        tl.load(A_ptr + base + t_for_a * D,
                mask=(offsets > 0) & (offsets < T), other=0.0)
    )

    # ── 并行扫描 ──
    _, y_rev = tl.associative_scan((a_scan, b_scan), axis=0, combine_fn=_linrec_combine)

    # ── 逆向写出：y[t] = y_rev[T-1-t] ──
    t_forward = T - 1 - offsets
    tl.store(y_out_ptr + base + t_forward * D, y_rev, mask=mask)
    

def triton_reverse_scan(A: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """
    逆向并行扫描，直接输出 y3（无需 flip/copy）。

    Args:
        A: [B, T, D]  前向 Jacobian 对角线 A_t = dv_t/dv_{t-1}
        g: [B, T, D]  grad_output

    Returns:
        y: [B, T, D]  伴随状态，满足 y_t = g_t + A_{t+1} * y_{t+1}
    """
    assert A.is_contiguous() and g.is_contiguous()
    B, T, D = A.shape

    if T > 16384*2:
        raise ValueError(f"T={T} > 4096")

    y = torch.empty_like(g)
    BLOCK_SIZE = triton.next_power_of_2(T)
    grid = (B * D,)

    _reverse_linear_scan_kernel[grid](
        A, g, y,
        B, D,
        T=T, BLOCK_SIZE=BLOCK_SIZE,
    )
    return y