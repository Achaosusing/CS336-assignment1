# import torch
# import torch.nn as nn
#
#
# class MyEmbedding(nn.Module):
#
#     def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
#         # num_embeddings is vocab size
#         # embedding_dim is d_model
#         super(MyEmbedding, self).__init__()
#         self.weight = nn.Parameter(torch.empty(
#             num_embeddings, embedding_dim, device=device, dtype=dtype))
#         self.weight = nn.init.trunc_normal_(
#             self.weight, mean=0, std=1, a=-3, b=3)
#
#     def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
#         # embedding metrix is vocabsize*d_model
#         # for each token, select embedding in embedding metrix
#         # token_ids is batch*sequence
#         # Ensure token_ids is long type for indexing
#         token_ids = token_ids.long()
#         return self.weight[token_ids]


import torch
import torch.nn as nn
import torch.nn.init as init

class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        # 创建嵌入矩阵：(vocab_size, d_model)
        self.weight = nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype)
        )
        # 初始化：N(0, 1) 截断于 [-3, 3]
        init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # 自动广播：(B, L) → (B, L, d_model)
        return self.weight[token_ids]