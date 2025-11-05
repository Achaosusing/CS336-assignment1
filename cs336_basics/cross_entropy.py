import torch
from jaxtyping import Float, Int
from torch import Tensor


def cross_entropy(inputs: Float[Tensor, "batch_size vocab_size"], targets: Int[Tensor, "batch_size"]) -> torch.Tensor:
    """
    Compute the average cross-entropy loss between logits and target indices.

    Args:
        inputs: Unnormalized logits of shape (batch_size, vocab_size)
        targets: Target indices of shape (batch_size,)

    Returns:
        Average cross-entropy loss
    """
    # 使用PyTorch的log_softmax，它内部已经优化了log和exp的抵消
    log_softmax = torch.log_softmax(inputs, dim=-1)

    # 获取目标类别的log概率
    batch_size = inputs.size(0)
    # 确保targets是long类型用于索引
    targets = targets.long()
    target_log_probs = log_softmax[torch.arange(batch_size, device=inputs.device), targets]

    # 计算平均交叉熵损失（注意交叉熵是负对数似然）
    loss = -target_log_probs.mean()

    return loss