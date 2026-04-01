"""
GraphVAE.py  — CI-GNN v3
=========================
改进：
  1. 编码器换用 GATConv（注意力），3层 + 残差
  2. 多尺度池化 (sum + mean + max) 拼接，信息更丰富
  3. 保留节点级特征 h_node 供 GCE 生成因果边权重
  4. EdgeScorer：用 alpha 为每条边打分 s∈(0,1)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_add_pool, global_mean_pool, global_max_pool


class GraphEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, device,
                 heads: int = 4):
        super().__init__()
        self.device = device
        head_dim = hidden_dim // heads   # per-head dimension

        # 3 层 GATConv，前两层 concat，最后一层 mean
        self.conv1 = GATConv(input_dim,  head_dim, heads=heads, concat=True,  dropout=0.1)
        self.conv2 = GATConv(hidden_dim, head_dim, heads=heads, concat=True,  dropout=0.1)
        self.conv3 = GATConv(hidden_dim, hidden_dim,             heads=1,     concat=False, dropout=0.1)

        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.bn3 = nn.BatchNorm1d(hidden_dim)

        # 输入到 hidden 的跳跃连接
        self.skip = nn.Linear(input_dim, hidden_dim)

        # 多尺度图级池化后，拼接 sum+mean+max → 3×hidden
        pool_dim = hidden_dim * 3
        half     = hidden_dim // 2

        self.alpha_mu = nn.Linear(pool_dim, half)
        self.alpha_lv = nn.Linear(pool_dim, half)
        self.beta_mu  = nn.Linear(pool_dim, half)
        self.beta_lv  = nn.Linear(pool_dim, half)

        # 节点级投影（供 EdgeScorer 使用）
        self.node_proj = nn.Linear(hidden_dim, half)

    def forward(self, x, edge_index, batch):
        h1 = F.elu(self.bn1(self.conv1(x,  edge_index)))
        h2 = F.elu(self.bn2(self.conv2(h1, edge_index)))
        h3 = F.elu(self.bn3(self.conv3(h2, edge_index)))
        h  = h3 + self.skip(x)                         # [N, hidden]

        # 多尺度池化
        g_sum  = global_add_pool(h, batch)
        g_mean = global_mean_pool(h, batch)
        g_max  = global_max_pool(h, batch)
        g      = torch.cat([g_sum, g_mean, g_max], dim=-1)  # [B, 3*hidden]

        # 节点级表示（用于生成因果边权重）
        h_node = self.node_proj(h)   # [N, half]

        return (self.alpha_mu(g), self.alpha_lv(g),
                self.beta_mu(g),  self.beta_lv(g),
                h_node)


class GraphDecoder(nn.Module):
    def __init__(self, latent_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 2),
            nn.ReLU(),
            nn.Linear(latent_dim * 2, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, output_dim),
        )

    def forward(self, z):
        return self.net(z)


class EdgeScorer(nn.Module):
    """
    用图级 alpha（已扩展到节点级）为每条边生成因果权重 s∈(0,1)。
    输入：拼接的 [alpha_src || alpha_dst] 向量。
    """
    def __init__(self, alpha_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(alpha_dim * 2, alpha_dim),
            nn.ReLU(),
            nn.Linear(alpha_dim, 1),
        )

    def forward(self, alpha_node: torch.Tensor,
                edge_index: torch.Tensor) -> torch.Tensor:
        """
        alpha_node : [N, alpha_dim]  — 每个节点的 alpha（由 alpha_mu[batch] 得来）
        edge_index : [2, E]
        returns    : [E]  ∈ (0,1)
        """
        src, dst = edge_index
        pair = torch.cat([alpha_node[src], alpha_node[dst]], dim=-1)  # [E, 2*alpha_dim]
        return torch.sigmoid(self.net(pair)).squeeze(-1)               # [E]


def reparameterize(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    log_var = torch.clamp(log_var, -4.0, 4.0)
    return mu + torch.exp(0.5 * log_var) * torch.randn_like(mu)
