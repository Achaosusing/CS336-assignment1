import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        # 可学习的 gain 参数 g，初始化为 1
        self.weight = nn.Parameter(
            torch.ones(d_model, device=device, dtype=dtype)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 保存原始数据类型
        in_dtype = x.dtype

        # 转为 float32 防止平方时溢出
        x_f32 = x.to(torch.float32)

        # 计算 RMS: 在最后一个维度（d_model）上求均方根
        # x_f32.shape = (..., d_model)
        rms = torch.sqrt(torch.mean(x_f32 ** 2, dim=-1, keepdim=True) + self.eps)

        # 归一化并缩放
        x_norm = x_f32 / rms

        # 应用可学习的缩放参数（自动广播）
        result = x_norm * self.weight.to(torch.float32)

        # 转回原始 dtype
        return result.to(in_dtype)