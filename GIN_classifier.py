"""
GIN_classifier.py  — CI-GNN v3
================================
支持可选的 edge_weight 参数，用于因果子图的软掩码消息传递。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (GINConv, GINEConv,
                                  global_add_pool, global_mean_pool, global_max_pool)
from torch_geometric.utils import add_self_loops


def _mlp(in_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, out_dim),
        nn.BatchNorm1d(out_dim),
        nn.ReLU(),
        nn.Linear(out_dim, out_dim),
    )


class WeightedGINConv(nn.Module):
    """
    GIN with edge weights: messages are scaled by w_ij before aggregation.
    m_ij = w_ij * h_j
    h_i' = MLP((1+ε) h_i + Σ_j m_ij)
    Falls back to standard GIN when edge_weight is None.
    """
    def __init__(self, in_dim: int, out_dim: int, eps: float = 0.0):
        super().__init__()
        self.mlp = _mlp(in_dim, out_dim)
        self.eps = nn.Parameter(torch.tensor(eps))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_weight: torch.Tensor = None) -> torch.Tensor:
        n = x.size(0)
        src, dst = edge_index

        msg = x[src]                          # [E, in_dim]
        if edge_weight is not None:
            msg = msg * edge_weight.unsqueeze(-1)   # scale by causal weight

        agg = torch.zeros_like(x)
        agg.scatter_add_(0, dst.unsqueeze(-1).expand_as(msg), msg)

        out = (1 + self.eps) * x + agg
        return self.mlp(out)


class GINNet(nn.Module):
    """
    GIN classifier with optional edge_weight support.

    When edge_weight is provided (CI-GNN causal subgraph path),
    each conv layer scales messages by the causal edge weights.
    """

    def __init__(self, input_dim: int, output_dim: int, args, device):
        super().__init__()
        self.device  = device
        hidden       = args.GIN_hidden_dim
        n_layers     = args.GIN_num_layers
        self.readout = getattr(args, "readout", "sum")
        dropout      = getattr(args, "dropout", 0.3)

        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()
        for i in range(n_layers):
            in_ch = input_dim if i == 0 else hidden
            self.convs.append(WeightedGINConv(in_ch, hidden))
            self.bns.append(nn.BatchNorm1d(hidden))

        self.fc1     = nn.Linear(hidden * n_layers, hidden)
        self.fc2     = nn.Linear(hidden, output_dim)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, edge_index, batch,
                edge_weight: torch.Tensor = None):
        xs, h = [], x
        for conv, bn in zip(self.convs, self.bns):
            h = F.relu(bn(conv(h, edge_index, edge_weight)))
            xs.append(h)

        out = torch.cat([self._pool(xi, batch) for xi in xs], dim=-1)
        out = F.relu(self.fc1(out))
        out = self.dropout(out)
        return self.fc2(out)

    def _pool(self, x, batch):
        if self.readout == "sum":  return global_add_pool(x, batch)
        if self.readout == "mean": return global_mean_pool(x, batch)
        return global_max_pool(x, batch)
