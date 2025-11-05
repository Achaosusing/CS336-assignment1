import torch
import torch.nn as nn
import numpy as np
from einops import einsum


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, in_features: torch.Tensor):
        """
        d_model: 输入/输出维度
        d_ff: 中间层维度（测试会传入，如 128）
        in_features: 一个示例输入张量，用于获取 device 和 dtype
        """
        super(SwiGLU, self).__init__()

        self.d_model = d_model
        self.d_ff = d_ff

        # 从 in_features 获取 device 和 dtype
        device = in_features.device
        dtype = in_features.dtype

        # 创建权重参数
        self.w1_weight = nn.Parameter(torch.empty(d_ff, d_model, device=device, dtype=dtype))
        self.w2_weight = nn.Parameter(torch.empty(d_model, d_ff, device=device, dtype=dtype))
        self.w3_weight = nn.Parameter(torch.empty(d_ff, d_model, device=device, dtype=dtype))

        # 初始化权重
        nn.init.kaiming_uniform_(self.w1_weight, a=np.sqrt(5))
        nn.init.kaiming_uniform_(self.w3_weight, a=np.sqrt(5))
        nn.init.kaiming_uniform_(self.w2_weight, a=np.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., d_model)
        gate = einsum(x, self.w1_weight, "... d_model, d_ff d_model -> ... d_ff")
        silu = gate * torch.sigmoid(gate)
        value = einsum(x, self.w3_weight, "... d_model, d_ff d_model -> ... d_ff")
        gated_value = silu * value
        output = einsum(self.w2_weight, gated_value, "d_model d_ff, ... d_ff -> ... d_model")
        return output