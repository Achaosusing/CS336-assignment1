import torch
import numpy as np
import numpy.typing as npt


def get_batch(dataset: npt.NDArray, batch_size: int, context_length: int, device: str) -> tuple[
    torch.Tensor, torch.Tensor]:
    """
    Get a batch of data from the dataset.

    Args:
        dataset: 输入数据集，形状为 (seq_len,)
        batch_size: 批次大小
        context_length: 上下文长度
        device: 设备类型 ('cpu' 或 'cuda')

    Returns:
        tuple: (x, y) 其中：
            - x: 输入序列，形状为 (batch_size, context_length)
            - y: 目标序列，形状为 (batch_size, context_length)
    """
    # 确保数据集长度足够
    if len(dataset) < context_length + 1:
        raise ValueError(f"数据集长度 {len(dataset)} 小于 context_length + 1 = {context_length + 1}")

    # 随机选择起始位置
    # 确保每个样本都有足够的后续token作为目标
    max_start_idx = len(dataset) - context_length - 1
    start_indices = np.random.randint(0, max_start_idx + 1, size=batch_size)

    # 创建批次数据
    x = np.zeros((batch_size, context_length), dtype=dataset.dtype)
    y = np.zeros((batch_size, context_length), dtype=dataset.dtype)

    for i, start_idx in enumerate(start_indices):
        # 输入序列：从 start_idx 开始的 context_length 个token
        x[i] = dataset[start_idx:start_idx + context_length]
        # 目标序列：从 start_idx + 1 开始的 context_length 个token（向右偏移1）
        y[i] = dataset[start_idx + 1:start_idx + context_length + 1]

    # 转为 int64（long）以满足 nn.Embedding / CrossEntropyLoss 的索引与目标要求
    x_tensor = torch.from_numpy(x.astype(np.int64)).to(device)
    y_tensor = torch.from_numpy(y.astype(np.int64)).to(device)

    return x_tensor, y_tensor