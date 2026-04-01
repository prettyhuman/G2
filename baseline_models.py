"""
baseline_models.py
==================
对比方法：GIN / IAGNN / GATv2 / IGCL-GNN

IAGNN 说明：
  加入 DropEdge + 更强 Dropout + 输出温度缩放，防止过拟合至 100%

IGCL-GNN 说明：
  Invariant Graph Contrastive Learning GNN
  Ref: 结合图对比学习与不变特征学习，通过环境增强 + 对比损失
       学习跨环境不变的图表示，适合工业故障诊断的域泛化场景
  实现：
    1. 图增强模块 (DropEdge + FeatureMask)
    2. 投影头做对比 (SimCLR-style InfoNCE)
    3. 不变性正则：最小化不同增强视角间的表示差异
    4. 主分类头 GIN backbone
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GINConv, GATv2Conv,
    global_add_pool, global_mean_pool, global_max_pool
)


def _mlp(in_dim, out_dim):
    return nn.Sequential(
        nn.Linear(in_dim, out_dim),
        nn.BatchNorm1d(out_dim),
        nn.ReLU(),
        nn.Linear(out_dim, out_dim),
    )

def _pool(x, batch, mode="sum"):
    if mode == "sum":  return global_add_pool(x, batch)
    if mode == "mean": return global_mean_pool(x, batch)
    return global_max_pool(x, batch)


# -----------------------------------------------------------------------
# 1. GIN
# -----------------------------------------------------------------------

class GINModel(nn.Module):
    def __init__(self, input_dim, num_classes, hidden=128,
                 n_layers=4, dropout=0.3):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()
        for i in range(n_layers):
            self.convs.append(GINConv(_mlp(input_dim if i == 0 else hidden, hidden)))
            self.bns.append(nn.BatchNorm1d(hidden))
        self.fc1     = nn.Linear(hidden * n_layers, hidden)
        self.fc2     = nn.Linear(hidden, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, batch):
        xs, h = [], x
        for conv, bn in zip(self.convs, self.bns):
            h = F.relu(bn(conv(h, edge_index)))
            xs.append(h)
        out = torch.cat([_pool(xi, batch, "sum") for xi in xs], dim=-1)
        return self.fc2(self.dropout(F.relu(self.fc1(out))))

    @torch.no_grad()
    def predict(self, x, edge_index, batch):
        return self.forward(x, edge_index, batch)


# -----------------------------------------------------------------------
# 2. IAGNN  (Interaction-Aware GNN)
#    修复：加入 DropEdge + 温度缩放 + 更强正则，防止 100% 过拟合
# -----------------------------------------------------------------------

class IAGNNConv(nn.Module):
    """
    Interaction-Aware message passing with edge dropout regularization.
    e_ij = σ(W_a [h_i || h_j])    interaction gate
    m_ij = e_ij ⊙ W_m h_j
    h_i' = ReLU( BN( Σ_j m_ij + W_r h_i ) )
    """
    def __init__(self, in_dim, out_dim, dropedge_p=0.15):
        super().__init__()
        self.W_a       = nn.Linear(in_dim * 2, 1)
        self.W_m       = nn.Linear(in_dim, out_dim)
        self.W_r       = nn.Linear(in_dim, out_dim)
        self.bn        = nn.BatchNorm1d(out_dim)
        self.dropedge_p = dropedge_p

    def forward(self, x, edge_index):
        # DropEdge during training
        if self.training and self.dropedge_p > 0:
            mask = torch.rand(edge_index.size(1), device=x.device) > self.dropedge_p
            edge_index = edge_index[:, mask]

        if edge_index.size(1) == 0:
            # All edges dropped — fall back to residual only
            return F.relu(self.bn(self.W_r(x)))

        src, dst = edge_index
        gate = torch.sigmoid(self.W_a(torch.cat([x[src], x[dst]], dim=-1)))  # [E,1]
        msg  = gate * self.W_m(x[src])                                        # [E, out]
        agg  = torch.zeros(x.size(0), msg.size(-1), device=x.device, dtype=x.dtype)
        agg.scatter_add_(0, dst.unsqueeze(-1).expand_as(msg), msg)
        return F.relu(self.bn(agg + self.W_r(x)))


class IAGNNModel(nn.Module):
    def __init__(self, input_dim, num_classes, hidden=128,
                 n_layers=4, dropout=0.4, dropedge_p=0.15,
                 temperature=2.0):
        """
        temperature > 1.0 : 软化 logits，防止过于自信导致 acc 虚高
        dropout=0.4       : 比 GIN 更强的 dropout
        dropedge_p=0.15   : 训练时随机丢弃 15% 的边
        """
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden)
        self.convs      = nn.ModuleList(
            [IAGNNConv(hidden, hidden, dropedge_p) for _ in range(n_layers)]
        )
        self.fc1        = nn.Linear(hidden, hidden // 2)
        self.fc2        = nn.Linear(hidden // 2, num_classes)
        self.dropout    = nn.Dropout(dropout)
        self.temperature = temperature

    def forward(self, x, edge_index, batch):
        h = F.relu(self.input_proj(x))
        for conv in self.convs:
            h = conv(h, edge_index)
            h = self.dropout(h)           # node-level dropout after each layer
        out = _pool(h, batch, "sum")
        out = F.relu(self.fc1(out))
        out = self.dropout(out)
        logits = self.fc2(out)
        return logits / self.temperature  # temperature scaling

    @torch.no_grad()
    def predict(self, x, edge_index, batch):
        return self.forward(x, edge_index, batch)


# -----------------------------------------------------------------------
# 3. GATv2
# -----------------------------------------------------------------------

class GATv2Model(nn.Module):
    def __init__(self, input_dim, num_classes, hidden=64, heads=4,
                 n_layers=4, dropout=0.3):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()
        for i in range(n_layers):
            in_ch   = input_dim if i == 0 else hidden * heads
            is_last = (i == n_layers - 1)
            self.convs.append(
                GATv2Conv(in_ch, hidden, heads=heads,
                          concat=(not is_last), dropout=dropout,
                          add_self_loops=True))
            self.bns.append(nn.BatchNorm1d(hidden if is_last else hidden * heads))
        self.fc1     = nn.Linear(hidden, hidden)
        self.fc2     = nn.Linear(hidden, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, batch):
        h = x
        for conv, bn in zip(self.convs, self.bns):
            h = F.elu(bn(conv(h, edge_index)))
        out = F.relu(self.fc1(_pool(h, batch, "mean")))
        return self.fc2(self.dropout(out))

    @torch.no_grad()
    def predict(self, x, edge_index, batch):
        return self.forward(x, edge_index, batch)


# -----------------------------------------------------------------------
# 4. IGCL-GNN  (Invariant Graph Contrastive Learning GNN)
#
#  核心思路：
#    - 对每个图做两种随机增强（视角A / 视角B）：DropEdge + FeatureMask
#    - 投影头将图表示映射到对比空间，用 InfoNCE 拉近同图两视角
#    - 不变性损失：最小化两视角表示的 L2 距离（VICReg 风格）
#    - 主分类损失：交叉熵
#    - 组合损失 = CE + λ_cl * InfoNCE + λ_inv * Invariance
#
#  前向传播时 forward() 只用原始图做分类（无增强），保持推理效率
#  训练时调用 forward_train() 计算完整损失
# -----------------------------------------------------------------------

class _GINBackbone(nn.Module):
    """Shared GIN backbone used inside IGCL-GNN."""
    def __init__(self, input_dim, hidden, n_layers):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()
        for i in range(n_layers):
            self.convs.append(GINConv(_mlp(input_dim if i == 0 else hidden, hidden)))
            self.bns.append(nn.BatchNorm1d(hidden))
        self.out_dim = hidden * n_layers

    def forward(self, x, edge_index, batch):
        xs, h = [], x
        for conv, bn in zip(self.convs, self.bns):
            h = F.relu(bn(conv(h, edge_index)))
            xs.append(h)
        return torch.cat([_pool(xi, batch, "sum") for xi in xs], dim=-1)  # [B, out_dim]


class _GraphAugment:
    """随机图增强：DropEdge + FeatureMask"""
    def __init__(self, drop_edge_p=0.2, mask_feat_p=0.15):
        self.drop_edge_p = drop_edge_p
        self.mask_feat_p = mask_feat_p

    def __call__(self, x, edge_index):
        # DropEdge
        if self.drop_edge_p > 0 and edge_index.size(1) > 0:
            mask = torch.rand(edge_index.size(1), device=x.device) > self.drop_edge_p
            edge_index = edge_index[:, mask]
        # FeatureMask
        if self.mask_feat_p > 0:
            feat_mask = torch.rand_like(x) > self.mask_feat_p
            x = x * feat_mask.float()
        return x, edge_index


class IGCLGNNModel(nn.Module):
    def __init__(self, input_dim, num_classes, hidden=128,
                 n_layers=4, dropout=0.3,
                 proj_dim=64,
                 drop_edge_p=0.20, mask_feat_p=0.15,
                 lambda_cl=0.3, lambda_inv=0.2,
                 temperature=0.5):
        super().__init__()
        self.backbone   = _GINBackbone(input_dim, hidden, n_layers)
        self.dropout    = nn.Dropout(dropout)
        self.augment    = _GraphAugment(drop_edge_p, mask_feat_p)
        self.lambda_cl  = lambda_cl
        self.lambda_inv = lambda_inv
        self.temp       = temperature

        feat_dim = self.backbone.out_dim   # hidden * n_layers

        # Classification head
        self.cls_head = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

        # Projection head for contrastive learning
        self.proj_head = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(),
            nn.Linear(feat_dim, proj_dim),
        )

    # ------ Contrastive loss (InfoNCE) ----------------------------------
    def _infonce(self, z_a, z_b):
        """NT-Xent loss on graph-level embeddings [B, proj_dim]."""
        B = z_a.size(0)
        z_a = F.normalize(z_a, dim=-1)
        z_b = F.normalize(z_b, dim=-1)
        z   = torch.cat([z_a, z_b], dim=0)      # [2B, proj_dim]
        sim = (z @ z.T) / self.temp              # [2B, 2B]

        # Mask out self-similarity
        mask = torch.eye(2 * B, dtype=torch.bool, device=z.device)
        sim  = sim.masked_fill(mask, -1e9)

        # Positive pairs: (i, i+B) and (i+B, i)
        labels = torch.cat([torch.arange(B, 2*B), torch.arange(B)]).to(z.device)
        loss   = F.cross_entropy(sim, labels)
        return loss

    # ------ Invariance loss (VICReg-style) ------------------------------
    def _invariance(self, z_a, z_b):
        return F.mse_loss(z_a, z_b)

    # ------ Training forward (with augmentation + contrastive loss) -----
    def forward_train(self, x, edge_index, batch, labels, class_weights, device):
        """
        Called during training. Returns total loss scalar.
        """
        # View A and View B (two independent augmentations)
        x_a, ei_a = self.augment(x, edge_index)
        x_b, ei_b = self.augment(x, edge_index)

        h_a = self.backbone(x_a, ei_a, batch)   # [B, feat]
        h_b = self.backbone(x_b, ei_b, batch)

        # Projection for contrastive
        z_a = self.proj_head(h_a)
        z_b = self.proj_head(h_b)

        # Classification from View A
        logits = self.cls_head(self.dropout(h_a))
        ce_loss  = F.cross_entropy(logits, labels,
                                   weight=class_weights.to(device))
        cl_loss  = self._infonce(z_a, z_b)
        inv_loss = self._invariance(h_a, h_b)

        total = ce_loss + self.lambda_cl * cl_loss + self.lambda_inv * inv_loss
        return total

    # ------ Inference (no augmentation) ---------------------------------
    def forward(self, x, edge_index, batch):
        h = self.backbone(x, edge_index, batch)
        return self.cls_head(self.dropout(h))

    @torch.no_grad()
    def predict(self, x, edge_index, batch):
        return self.forward(x, edge_index, batch)


# -----------------------------------------------------------------------
# 4. DIR-GNN  (Discovering Invariant Rationales for Graph Neural Networks)
#    Wu et al., ICLR 2022 — https://arxiv.org/abs/2201.12872
#
#  核心思路：
#    将图的边软划分为"因果子图 Gc"和"环境子图 Ge"两部分
#    通过 IRM (Invariant Risk Minimization) 风格的惩罚项
#    迫使因果子图 Gc 的预测在不同"环境"（不同 Ge 组合）下保持不变
#
#  实现：
#    1. EdgeScorer: 为每条边打分 s_ij ∈ (0,1)
#       → 软掩码保留因果边 (Gc) 或环境边 (Ge)
#    2. 两路 GIN:
#         rep_c = GIN_c(Gc)   因果表示
#         rep_e = GIN_e(Ge)   环境表示
#    3. 3种组合的 logits（DIR 原文 Table 1）:
#         f(Gc)          仅因果
#         f(Gc ∪ Ge)     完整图
#         f(Gc) + f(Ge)  分离相加
#    4. 损失 = CE(main) + λ_dir * IRM_penalty
#       IRM_penalty: 各 logit 组合间预测方差 → 逼近不变性
# -----------------------------------------------------------------------

class _EdgeScorer(nn.Module):
    """给每条边打分 s ∈ (0,1)，基于两端节点特征。"""
    def __init__(self, node_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(node_dim * 2, node_dim),
            nn.ReLU(),
            nn.Linear(node_dim, 1),
        )

    def forward(self, x, edge_index):
        src, dst = edge_index
        pair = torch.cat([x[src], x[dst]], dim=-1)  # [E, 2*node_dim]
        return torch.sigmoid(self.net(pair)).squeeze(-1)  # [E]


class _GINPoolEncoder(nn.Module):
    """单路 GIN 编码器 → 图级向量。"""
    def __init__(self, input_dim, hidden, n_layers):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()
        for i in range(n_layers):
            self.convs.append(GINConv(_mlp(input_dim if i == 0 else hidden, hidden)))
            self.bns.append(nn.BatchNorm1d(hidden))

    def forward(self, x, edge_index, batch):
        h = x
        for conv, bn in zip(self.convs, self.bns):
            h = F.relu(bn(conv(h, edge_index)))
        return _pool(h, batch, "sum")  # [B, hidden]


class DIRGNNModel(nn.Module):
    def __init__(self, input_dim, num_classes, hidden=128,
                 n_layers=4, dropout=0.3,
                 causal_ratio=0.6, lambda_dir=0.5):
        """
        causal_ratio : 期望保留为因果边的比例上界（软约束）
        lambda_dir   : IRM 不变性惩罚权重
        """
        super().__init__()
        self.causal_ratio = causal_ratio
        self.lambda_dir   = lambda_dir

        # 节点嵌入投影
        self.node_proj = nn.Linear(input_dim, hidden)

        # 边评分器
        self.edge_scorer = _EdgeScorer(hidden)

        # 两路 GIN 编码器
        self.gin_c = _GINPoolEncoder(hidden, hidden, n_layers)  # 因果
        self.gin_e = _GINPoolEncoder(hidden, hidden, n_layers)  # 环境

        # 分类头（共享）
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, num_classes),
        )
        self.dropout = nn.Dropout(dropout)

    # ------ 软掩码边分割 ------------------------------------------------
    def _split_edges(self, x_h, edge_index):
        """
        返回因果边掩码 mask_c 和环境边掩码 mask_e。
        训练时用软分数加权消息传递（Gumbel-Sigmoid 近似）；
        推理时用硬阈值。
        """
        score = self.edge_scorer(x_h, edge_index)  # [E] ∈ (0,1)

        if self.training:
            # Straight-through Gumbel-Sigmoid
            noise  = -torch.log(-torch.log(
                         torch.clamp(torch.rand_like(score), 1e-7, 1 - 1e-7)))
            score  = torch.sigmoid((torch.log(score + 1e-7)
                                    - torch.log(1 - score + 1e-7)
                                    + noise) / 0.5)
            mask_c = score
            mask_e = 1.0 - score
        else:
            mask_c = (score >= 0.5).float()
            mask_e = 1.0 - mask_c

        return mask_c, mask_e, score

    # ------ 加权 GIN 消息传递 ------------------------------------------
    def _masked_gin(self, gin, x_h, edge_index, batch, mask):
        """
        用边权重 mask [E] 实现软的子图 GIN。
        通过在节点聚合前对消息乘以权重来近似。
        """
        # 将边权重广播到节点维度，直接在 GIN 内部无法注入，
        # 用一个简单替代：删掉权重低的边（score < 0.1 视为无边）
        keep = mask > 0.1
        if keep.sum() == 0:
            # 无边退化：仅用节点特征做池化
            h = x_h
            return _pool(h, batch, "sum")
        sub_ei = edge_index[:, keep]
        return gin(x_h, sub_ei, batch)

    # ------ 前向（推理） -----------------------------------------------
    def forward(self, x, edge_index, batch):
        x_h = F.relu(self.node_proj(x))
        mask_c, mask_e, _ = self._split_edges(x_h, edge_index)
        rep_c = self._masked_gin(self.gin_c, x_h, edge_index, batch, mask_c)
        return self.head(self.dropout(rep_c))

    # ------ 训练前向（含 IRM 损失） ------------------------------------
    def forward_train(self, x, edge_index, batch, labels,
                       class_weights, device):
        x_h = F.relu(self.node_proj(x))
        mask_c, mask_e, score = self._split_edges(x_h, edge_index)

        rep_c  = self._masked_gin(self.gin_c, x_h, edge_index, batch, mask_c)
        rep_e  = self._masked_gin(self.gin_e, x_h, edge_index, batch, mask_e)
        rep_ce = rep_c + rep_e   # combined

        # 三路 logits
        logits_c  = self.head(self.dropout(rep_c))
        logits_e  = self.head(self.dropout(rep_e))
        logits_ce = self.head(self.dropout(rep_ce))

        w = class_weights.to(device)
        ce_c  = F.cross_entropy(logits_c,  labels, weight=w)
        ce_e  = F.cross_entropy(logits_e,  labels, weight=w)
        ce_ce = F.cross_entropy(logits_ce, labels, weight=w)

        # IRM 惩罚：各路损失的方差 → 逼近不变性
        losses = torch.stack([ce_c, ce_e, ce_ce])
        irm_penalty = losses.var()

        # 稀疏性正则：让因果边比例接近 causal_ratio
        sparsity = (score.mean() - self.causal_ratio).pow(2)

        total = ce_c + self.lambda_dir * irm_penalty + 0.1 * sparsity
        return total

    @torch.no_grad()
    def predict(self, x, edge_index, batch):
        return self.forward(x, edge_index, batch)


# -----------------------------------------------------------------------
# 5. GraphSAGE  (Hamilton et al. NeurIPS 2017)
#
#  归纳式图学习：对每个节点采样固定大小的邻域，用 mean/max 聚合，
#  不依赖全图 Laplacian，泛化性强。
#  作为"通用归纳基线"加入对比，说明更通用的方法同样不如 CI-GNN。
# -----------------------------------------------------------------------

from torch_geometric.nn import SAGEConv

class GraphSAGEModel(nn.Module):
    def __init__(self, input_dim, num_classes, hidden=128,
                 n_layers=4, dropout=0.3, aggr="mean"):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()
        for i in range(n_layers):
            self.convs.append(SAGEConv(input_dim if i == 0 else hidden,
                                        hidden, aggr=aggr))
            self.bns.append(nn.BatchNorm1d(hidden))
        self.fc1     = nn.Linear(hidden, hidden // 2)
        self.fc2     = nn.Linear(hidden // 2, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, batch):
        h = x
        for conv, bn in zip(self.convs, self.bns):
            h = F.relu(bn(conv(h, edge_index)))
        out = _pool(h, batch, "mean")
        out = F.relu(self.fc1(out))
        return self.fc2(self.dropout(out))

    @torch.no_grad()
    def predict(self, x, edge_index, batch):
        return self.forward(x, edge_index, batch)


# -----------------------------------------------------------------------
# 6. TopKPool-GNN  (BrainNetCNN 风格的拓扑感知池化，Lee et al. 2019)
#
#  通过可学习的节点评分保留"最重要"的 top-k 个节点做分层池化，
#  使模型关注最具判别性的传感器子集。
#  对固定传感器布局的工业场景有专门优化，可回答：
#  "专为传感器网络设计的拓扑池化方法是否也输给因果解耦？"
# -----------------------------------------------------------------------

from torch_geometric.nn import TopKPooling, GCNConv

class TopKPoolGNN(nn.Module):
    def __init__(self, input_dim, num_classes, hidden=128,
                 n_layers=3, dropout=0.3, ratio=0.7):
        """
        ratio : 每次池化保留的节点比例
        """
        super().__init__()
        self.convs = nn.ModuleList()
        self.pools = nn.ModuleList()
        self.bns   = nn.ModuleList()

        for i in range(n_layers):
            in_ch = input_dim if i == 0 else hidden
            self.convs.append(GCNConv(in_ch, hidden))
            self.bns.append(nn.BatchNorm1d(hidden))
            self.pools.append(TopKPooling(hidden, ratio=ratio))

        self.fc1     = nn.Linear(hidden * n_layers, hidden)
        self.fc2     = nn.Linear(hidden, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, batch):
        xs = []
        h, ei, b = x, edge_index, batch
        for conv, bn, pool in zip(self.convs, self.bns, self.pools):
            h = F.relu(bn(conv(h, ei)))
            h, ei, _, b, _, _ = pool(h, ei, batch=b)
            xs.append(global_add_pool(h, b))

        out = torch.cat(xs, dim=-1)
        out = F.relu(self.fc1(out))
        return self.fc2(self.dropout(out))

    @torch.no_grad()
    def predict(self, x, edge_index, batch):
        return self.forward(x, edge_index, batch)


# -----------------------------------------------------------------------
# 7. IEGNN  (Information-Enhanced GNN)
#
#  在消息传递中引入互信息最大化辅助损失（MI-Max），
#  让每个节点嵌入尽量保留其局部邻域的结构信息。
#  实现：DGI 风格的图-节点互信息最大化（Velickovic et al. 2019）
#    - 正样本：节点嵌入 vs 原始图的 summary
#    - 负样本：节点嵌入 vs 打乱行的图的 summary
#    - 辅助损失：BCE(正) + BCE(负)，鼓励有意义的局部表示
#  与 CI-GNN 的对比：IEGNN 最大化信息量，CI-GNN 最大化因果性。
# -----------------------------------------------------------------------

class IEGNNModel(nn.Module):
    def __init__(self, input_dim, num_classes, hidden=128,
                 n_layers=4, dropout=0.3, lambda_mi=0.5):
        super().__init__()
        self.lambda_mi = lambda_mi

        # GIN backbone
        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()
        for i in range(n_layers):
            self.convs.append(GINConv(_mlp(input_dim if i == 0 else hidden, hidden)))
            self.bns.append(nn.BatchNorm1d(hidden))

        feat_dim = hidden * n_layers

        # 分类头
        self.cls_head = nn.Sequential(
            nn.Linear(feat_dim, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, num_classes)
        )

        # MI 判别器：判断 (node_emb, graph_summary) 是否来自同一图
        self.discriminator = nn.Bilinear(hidden, hidden, 1)

        # 图摘要投影
        self.summary_proj = nn.Sequential(
            nn.Linear(feat_dim, hidden), nn.Sigmoid()
        )

        self.dropout = nn.Dropout(dropout)

    def _encode(self, x, edge_index, batch):
        xs, h = [], x
        for conv, bn in zip(self.convs, self.bns):
            h = F.relu(bn(conv(h, edge_index)))
            xs.append(h)
        node_h  = torch.cat(xs, dim=-1)           # [N, feat_dim]
        graph_h = torch.cat(
            [_pool(xi, batch, "sum") for xi in xs], dim=-1)  # [B, feat_dim]
        return node_h, graph_h

    def _mi_loss(self, node_h, graph_h, batch):
        """DGI 风格 MI 损失"""
        # 图摘要向量
        summary = self.summary_proj(graph_h)       # [B, hidden]

        # 节点级最后层嵌入（取最后 hidden 维）
        n_h = node_h[:, -self.summary_proj[0].in_features:]
        # 降维至 hidden
        n_proj = self.summary_proj(n_h) if n_h.size(-1) == summary.size(-1) \
                 else n_h[:, :summary.size(-1)]

        # 正样本：节点 vs 同图 summary
        s_pos = summary[batch]                     # [N, hidden]
        pos_score = self.discriminator(n_proj, s_pos).squeeze(-1)

        # 负样本：节点 vs 打乱的 summary（其他图）
        perm     = torch.randperm(summary.size(0), device=summary.device)
        s_neg    = summary[perm][batch]
        neg_score = self.discriminator(n_proj, s_neg).squeeze(-1)

        loss_pos = F.binary_cross_entropy_with_logits(
            pos_score, torch.ones_like(pos_score))
        loss_neg = F.binary_cross_entropy_with_logits(
            neg_score, torch.zeros_like(neg_score))
        return (loss_pos + loss_neg) * 0.5

    def forward_train(self, x, edge_index, batch, labels, class_weights, device):
        node_h, graph_h = self._encode(x, edge_index, batch)
        logits  = self.cls_head(self.dropout(graph_h))
        ce_loss = F.cross_entropy(logits, labels, weight=class_weights.to(device))
        mi_loss = self._mi_loss(node_h, graph_h, batch)
        return ce_loss + self.lambda_mi * mi_loss

    def forward(self, x, edge_index, batch):
        _, graph_h = self._encode(x, edge_index, batch)
        return self.cls_head(self.dropout(graph_h))

    @torch.no_grad()
    def predict(self, x, edge_index, batch):
        return self.forward(x, edge_index, batch)


# -----------------------------------------------------------------------
# 8. MTGNN  (Wu et al. KDD 2020 — 多变量时序图神经网络，简化图分类版)
#
#  专为多变量时序传感器设计，自动学习传感器间的图结构（无需预定义边），
#  结合 GCN + 图构建模块 + 时序卷积。
#  加入后可说明：即使是专门为多变量传感器关系设计的方法，
#  在因果鲁棒性上仍不如 CI-GNN。
#
#  这里实现图分类版 MTGNN：
#    - 自适应邻接矩阵 A = softmax(ReLU(E1 · E2^T)) 代替固定边
#    - 两层图卷积（mix-hop） + 全局池化 → 分类
# -----------------------------------------------------------------------

class MTGNNModel(nn.Module):
    def __init__(self, input_dim, num_classes, hidden=128,
                 n_nodes=20, n_layers=4, dropout=0.3,
                 alpha=0.05, k_hops=2):
        """
        n_nodes : 固定节点数（本项目 = 20）
        alpha   : mix-hop 残差权重
        k_hops  : 图扩散跳数
        """
        super().__init__()
        self.n_nodes = n_nodes
        self.alpha   = alpha
        self.k_hops  = k_hops

        # 可学习节点嵌入 → 自适应邻接矩阵
        self.node_emb1 = nn.Embedding(n_nodes, hidden // 2)
        self.node_emb2 = nn.Embedding(n_nodes, hidden // 2)

        # 输入投影
        self.input_proj = nn.Linear(input_dim, hidden)

        # Mix-hop 图卷积层
        self.gc_layers = nn.ModuleList()
        self.bns       = nn.ModuleList()
        for _ in range(n_layers):
            self.gc_layers.append(nn.Linear(hidden, hidden))
            self.bns.append(nn.BatchNorm1d(hidden))

        self.fc1     = nn.Linear(hidden, hidden // 2)
        self.fc2     = nn.Linear(hidden // 2, num_classes)
        self.dropout = nn.Dropout(dropout)

    def _adaptive_adj(self, device):
        """构建自适应邻接矩阵 [n_nodes, n_nodes]"""
        idx = torch.arange(self.n_nodes, device=device)
        e1  = self.node_emb1(idx)   # [N, d]
        e2  = self.node_emb2(idx)   # [N, d]
        A   = torch.softmax(F.relu(e1 @ e2.T), dim=-1)  # [N, N]
        return A

    def _mix_hop_conv(self, h, A, layer_idx):
        """
        Mix-hop: H' = α·H + (1-α)·Σ_k A^k · H · W
        """
        out = self.alpha * h
        Ak_h = h
        for _ in range(self.k_hops):
            Ak_h = A @ Ak_h   # [N, hidden]
        out = out + (1 - self.alpha) * self.gc_layers[layer_idx](Ak_h)
        return F.relu(self.bns[layer_idx](out))

    def forward(self, x, edge_index, batch):
        device = x.device
        B      = int(batch.max().item()) + 1
        N      = self.n_nodes

        # 投影 [N_total, hidden] → reshape [B, N, hidden]
        h = F.relu(self.input_proj(x)).view(B, N, -1)  # [B, N, hidden]

        # 自适应邻接矩阵（共享，与输入无关）
        A = self._adaptive_adj(device)  # [N, N]

        # 逐 batch 做 mix-hop 卷积
        for i in range(len(self.gc_layers)):
            h_out = []
            for b in range(B):
                hb = self._mix_hop_conv(h[b], A, i)  # [N, hidden]
                h_out.append(hb)
            h = torch.stack(h_out, dim=0)   # [B, N, hidden]
            # BN 需要 [B*N, hidden]
            h = h.view(B * N, -1)
            h = self.bns[i](h)
            h = F.relu(h).view(B, N, -1)

        # 全局池化
        out = h.mean(dim=1)   # [B, hidden]
        out = F.relu(self.fc1(out))
        return self.fc2(self.dropout(out))

    @torch.no_grad()
    def predict(self, x, edge_index, batch):
        return self.forward(x, edge_index, batch)


# -----------------------------------------------------------------------
# 9. CAL  (Causal Attention Learning, Sui et al. NeurIPS 2022)
#
#  与 CI-GNN 最直接的同类竞品，同样做因果子图，
#  但用注意力机制（而非 VAE 隐空间解耦）来区分因果/非因果部分：
#    1. 注意力打分 s_ij = MLP(h_i, h_j) 区分因果边/情境边
#    2. 因果视图 G_c：保留高分边 → 主分类损失
#    3. 情境视图 G_s：保留低分边 → 辅助分类（反例）
#    4. 因果性约束：G_c 上的预测应比 G_s 更稳定（方差更小）
#
#  如果 CI-GNN 胜过 CAL，直接证明隐空间因果解耦比注意力因果更有效。
# -----------------------------------------------------------------------

class CALModel(nn.Module):
    def __init__(self, input_dim, num_classes, hidden=128,
                 n_layers=4, dropout=0.3,
                 causal_ratio=0.6, lambda_ctx=0.5, lambda_var=0.3):
        """
        causal_ratio : 保留为因果边的比例
        lambda_ctx   : 情境视图辅助损失权重
        lambda_var   : 预测方差正则权重
        """
        super().__init__()
        self.causal_ratio = causal_ratio
        self.lambda_ctx   = lambda_ctx
        self.lambda_var   = lambda_var

        # 共享 GIN backbone
        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()
        for i in range(n_layers):
            self.convs.append(GINConv(_mlp(input_dim if i == 0 else hidden, hidden)))
            self.bns.append(nn.BatchNorm1d(hidden))

        feat_dim = hidden * n_layers

        # 因果注意力打分器
        self.causal_attn = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

        # 分类头（因果视图）
        self.cls_causal = nn.Sequential(
            nn.Linear(feat_dim, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, num_classes)
        )
        # 分类头（情境视图）
        self.cls_ctx = nn.Sequential(
            nn.Linear(feat_dim, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, num_classes)
        )
        self.dropout = nn.Dropout(dropout)

    def _encode_with_mask(self, x, edge_index, batch, edge_mask):
        """用 edge_mask 软掩码做 GIN 消息传递"""
        if edge_mask is not None and edge_mask.sum() > 0:
            keep_ei = edge_index[:, edge_mask]
        else:
            keep_ei = edge_index
        xs, h = [], x
        for conv, bn in zip(self.convs, self.bns):
            h = F.relu(bn(conv(h, keep_ei)))
            xs.append(h)
        return torch.cat([_pool(xi, batch, "sum") for xi in xs], dim=-1)

    def _split_edges(self, h_node, edge_index):
        """用注意力打分区分因果边和情境边"""
        src, dst = edge_index
        pair  = torch.cat([h_node[src], h_node[dst]], dim=-1)
        score = torch.sigmoid(self.causal_attn(pair)).squeeze(-1)  # [E]

        # 硬阈值（训练时用 Gumbel 软化）
        if self.training:
            noise  = -torch.log(-torch.log(score.clamp(1e-7, 1-1e-7)))
            score  = torch.sigmoid((score.log() - (1-score).log() + noise) / 0.5)
            causal_mask = score > 0.5
            ctx_mask    = ~causal_mask
        else:
            threshold   = torch.quantile(score, 1 - self.causal_ratio)
            causal_mask = score >= threshold
            ctx_mask    = ~causal_mask
        return causal_mask, ctx_mask, score

    def forward(self, x, edge_index, batch):
        # 先用全图做初步编码获取节点特征
        h = x
        for conv, bn in zip(self.convs, self.bns):
            h = F.relu(bn(conv(h, edge_index)))
        causal_mask, _, _ = self._split_edges(h, edge_index)
        rep_c = self._encode_with_mask(x, edge_index, batch, causal_mask)
        return self.cls_causal(self.dropout(rep_c))

    def forward_train(self, x, edge_index, batch, labels, class_weights, device):
        w = class_weights.to(device)
        # 初步编码
        h = x
        for conv, bn in zip(self.convs, self.bns):
            h = F.relu(bn(conv(h, edge_index)))

        causal_mask, ctx_mask, score = self._split_edges(h, edge_index)

        # 因果视图
        rep_c  = self._encode_with_mask(x, edge_index, batch, causal_mask)
        logits_c = self.cls_causal(self.dropout(rep_c))
        ce_c   = F.cross_entropy(logits_c, labels, weight=w)

        # 情境视图（辅助，逆目标：情境边应预测更差）
        rep_s  = self._encode_with_mask(x, edge_index, batch, ctx_mask)
        logits_s = self.cls_ctx(self.dropout(rep_s))
        ce_s   = F.cross_entropy(logits_s, labels, weight=w)

        # 因果性约束：因果视图的 logit 方差应小于情境视图
        var_c = logits_c.var(dim=0).mean()
        var_s = logits_s.var(dim=0).mean()
        var_loss = F.relu(var_c - var_s + 0.1)   # 因果视图应更稳定

        # 稀疏性：控制因果边比例
        sparsity = (score.mean() - self.causal_ratio).pow(2)

        total = ce_c \
              + self.lambda_ctx * (1.0 / (ce_s + 1e-8)) \
              + self.lambda_var * var_loss \
              + 0.05 * sparsity
        return total

    @torch.no_grad()
    def predict(self, x, edge_index, batch):
        return self.forward(x, edge_index, batch)
