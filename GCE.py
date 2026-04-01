"""
GCE.py  — GenerativeCausalExplainer v3
========================================
核心修复：
  1. 不再广播 alpha 给所有节点（原始错误）
  2. 用 EdgeScorer(alpha) 生成因果边权重，GIN 在原始特征上做掩码消息传递
  3. 双路预测：GIN路径 + 直接路径(alpha→MLP)，加权集成
  4. Stage1 重建损失保留（不影响 Stage2 结构改变）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from GraphVAE import reparameterize, EdgeScorer
from causaleffect import CMIEstimator, hsic


class GenerativeCausalExplainer(nn.Module):

    def __init__(self, classifier, decoder, encoder, causal_decoder, device,
                 num_classes: int = 6):
        super().__init__()
        self.classifier     = classifier
        self.decoder        = decoder
        self.encoder        = encoder
        self.causal_decoder = causal_decoder   # 保留用于 Stage1 重建；Stage2 不再使用
        self.device         = device

        # EdgeScorer：从 alpha_node 生成因果边权重
        # alpha_dim = encoder.alpha_mu.out_features
        alpha_dim = encoder.alpha_mu.out_features
        self.edge_scorer = EdgeScorer(alpha_dim)

        # 直接预测头：alpha_mu → logits（旁路 GIN）
        self.direct_head = nn.Sequential(
            nn.Linear(alpha_dim, alpha_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(alpha_dim * 2, num_classes),
        )

        # 集成权重（可学习标量，初始 0.5/0.5）
        self.ensemble_w = nn.Parameter(torch.tensor(0.5))

    # ------------------------------------------------------------------
    # Stage 1: GraphVAE 重建预训练
    # ------------------------------------------------------------------

    def stage1_loss(self, x, edge_index, batch):
        alpha_mu, alpha_lv, beta_mu, beta_lv, _ = \
            self.encoder(x, edge_index, batch)

        alpha  = reparameterize(alpha_mu, alpha_lv)
        beta   = reparameterize(beta_mu,  beta_lv)
        z      = torch.cat([alpha, beta], dim=-1)   # [B, Nalpha+Nbeta]
        z_node = z[batch]                            # [N, Nalpha+Nbeta]
        x_hat  = self.decoder(z_node)                # [N, input_dim]

        recon_loss = F.mse_loss(x_hat, x)

        alpha_lv_c = torch.clamp(alpha_lv, -4.0, 4.0)
        beta_lv_c  = torch.clamp(beta_lv,  -4.0, 4.0)
        kl = -0.5 * torch.mean(1 + alpha_lv_c - alpha_mu.pow(2) - alpha_lv_c.exp()) \
           + -0.5 * torch.mean(1 + beta_lv_c  - beta_mu.pow(2)  - beta_lv_c.exp())

        return recon_loss + kl, recon_loss.item()

    # ------------------------------------------------------------------
    # Stage 2：因果子图 + 分类器（核心修复）
    # ------------------------------------------------------------------

    def _causal_forward(self, x, edge_index, batch,
                         alpha_mu: torch.Tensor):
        """
        用 alpha_mu 生成因果边权重，然后：
          - Path A: WeightedGIN(原始 x, 因果边权重) → logits
          - Path B: DirectHead(alpha_mu) → logits
          - output: α*PathA + (1-α)*PathB
        """
        # 将图级 alpha 扩展到节点级（同图的节点共享同一 alpha）
        alpha_node = alpha_mu[batch]             # [N, alpha_dim]

        # 因果边权重
        edge_weights = self.edge_scorer(alpha_node, edge_index)  # [E]

        # Path A: GIN on 原始特征 + 因果边权重
        logits_gin = self.classifier(x, edge_index, batch,
                                      edge_weight=edge_weights)  # [B, C]

        # Path B: 直接从 alpha 预测
        logits_dir = self.direct_head(alpha_mu)                   # [B, C]

        # 集成（可学习权重，sigmoid 保证 ∈ (0,1)）
        w = torch.sigmoid(self.ensemble_w)
        logits = w * logits_gin + (1 - w) * logits_dir

        return logits, edge_weights

    # ------------------------------------------------------------------
    # Inference（直接调用，无 @no_grad，由外层控制）
    # ------------------------------------------------------------------

    def predict(self, x, edge_index, batch):
        alpha_mu, _, _, _, _ = self.encoder(x, edge_index, batch)
        logits, _ = self._causal_forward(x, edge_index, batch, alpha_mu)
        return logits
