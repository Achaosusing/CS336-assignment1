import torch
from typing import Iterable

def get_gradient_clipping_fn(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    """
    Clip gradients by the global L2 norm across all parameters that have gradients.

    Compute a single scaling factor using the combined norm of all grads,
    and scale each grad in-place. Parameters with p.grad is None are ignored.
    Matches the behavior of torch.nn.utils.clip_grad.clip_grad_norm_.
    """
    grads = [p.grad for p in parameters if getattr(
        p, "grad", None) is not None]
    if not grads:
        return

    device = grads[0].device
    total_sq = torch.zeros((), device=device)
    for g in grads:
        total_sq = total_sq + g.detach().float().pow(2).sum()
    total_norm = torch.sqrt(total_sq)

    eps = 1e-6
    clip_coef = (max_l2_norm / (total_norm + eps)).item()
    if clip_coef >= 1.0:
        return

    for p in parameters:
        if p.grad is None:
            continue
        p.grad.mul_(clip_coef)