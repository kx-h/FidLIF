import torch
from torch.autograd import Function

# 暂不使用, 因为vmap不支持, 必须override, 暂时不考虑
class _HeavisideWithSigmoidGrad(Function):
    """
    Forward : hard Heaviside(v - v_th)
    Backward: sigmoid'(scale * (v - v_th))
    functorch-compatible: implements setup_context.
    """

    @staticmethod
    def forward(v: torch.Tensor, v_th: torch.Tensor, scale):
        return (v >= v_th).to(v.dtype)

    @staticmethod
    def setup_context(ctx, inputs, output):
        v, v_th, scale = inputs
        ctx.save_for_backward(v, v_th)
        # scale may be float/int or Tensor
        if isinstance(scale, torch.Tensor):
            ctx.scale = float(scale.detach().cpu().item())
        else:
            ctx.scale = float(scale)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        v, v_th = ctx.saved_tensors
        s = ctx.scale
        x = v - v_th
        z = torch.sigmoid(s * x)
        g = grad_output * (s * z * (1.0 - z))
        # grads for (v, v_th, scale)
        return g, -g, None



def spike_heaviside_with_sigmoid_grad(
    v: torch.Tensor,
    v_th: torch.Tensor,
    scale: float = 10.0,
    use_surrogate: bool = False,
    grad_scale_ratio: float = 1.0,
) -> torch.Tensor:
    """
    Forward : hard spike 1[v >= v_th]
    Backward: gradient of sigmoid(scale * (v - v_th))

    This is vmap/jacrev-friendly because it's composed of native PyTorch ops.
    """
    x = v - v_th
    k_fwd = scale

    k_bwd = scale * grad_scale_ratio

    
    soft_fwd = torch.sigmoid(k_fwd * x)
    soft_bwd = torch.sigmoid(k_bwd * x)
    soft = soft_bwd + (soft_fwd - soft_bwd).detach()
    
    hard = (v >= v_th).to(v.dtype)
    if not use_surrogate:
        return soft + (hard - soft).detach()

    
    # value == hard, grad == soft (i.e., sigmoid derivative)
    return soft

def spike_heaviside_with_pwl_grad(
    v: torch.Tensor,
    v_th: torch.Tensor,
    scale: float = 10.0,
    use_surrogate: bool = False,
    grad_scale_ratio: float = 1.0,
) -> torch.Tensor:
    """
    Forward : hard spike 1[v >= v_th]
    Backward: piecewise-linear surrogate gradient (via saturated linear surrogate)

    Surrogate value:
        soft(x; k) = clamp(0.5 + k * x, 0, 1),  x = v - v_th
    where k (= scale) controls both slope and linear window endpoints:
        x in [-0.5/k, 0.5/k] is the linear region.

    This is vmap/jacrev-friendly because it's composed of native PyTorch ops.
    """
    x = v - v_th

    # keep same "separate fwd/bwd steepness" trick as your sigmoid version
    k_fwd = float(scale)
    k_bwd = float(scale) * float(grad_scale_ratio)

    # (optional) make sure slope is non-negative to avoid inverted surrogate
    if k_fwd < 0:
        k_fwd = -k_fwd
    if k_bwd < 0:
        k_bwd = -k_bwd

    def _pwl_surrogate(x: torch.Tensor, k: float) -> torch.Tensor:
        y = 0.5 + (x * k)
        # clamp keeps dtype/device, grad is k inside (0,1) region, else 0
        return torch.clamp(y, 0.0, 1.0)

    soft_fwd = _pwl_surrogate(x, k_fwd)
    soft_bwd = _pwl_surrogate(x, k_bwd)
    soft = soft_fwd + (soft_bwd - soft_fwd).detach()

    hard = (v >= v_th).to(v.dtype)
    if not use_surrogate:
        # value == hard, grad == soft (piecewise-linear surrogate)
        return soft + (hard - soft).detach()

    return soft