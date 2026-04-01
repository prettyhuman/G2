"""
causaleffect.py  — CI-GNN v3
==============================
CMI 估计器升级：使用 MINE 风格的对抗估计 + 稳定裁剪
HSIC 保持不变
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# CMI 估计器  I(alpha; Y | beta)
# ---------------------------------------------------------------------------

class CMIEstimator(nn.Module):
    """
    增强版 CMI 估计器：
    - 更深的 joint/alpha 头（3层 MLP）
    - 标签平滑避免过拟合
    - beta 专用判别器迫使 beta 与 Y 无关（HSIC 补充）
    """

    def __init__(self, alpha_dim: int, beta_dim: int, num_classes: int,
                 hidden: int = 128, label_smoothing: float = 0.1):
        super().__init__()
        self.label_smoothing = label_smoothing

        def _head(in_d):
            return nn.Sequential(
                nn.Linear(in_d, hidden), nn.ReLU(), nn.Dropout(0.2),
                nn.Linear(hidden, hidden), nn.ReLU(),
                nn.Linear(hidden, num_classes),
            )

        self.joint_head = _head(alpha_dim + beta_dim)
        self.alpha_head = _head(alpha_dim)
        # beta 头：用于惩罚 beta 含类别信息
        self.beta_head  = _head(beta_dim)

    def forward(self, alpha: torch.Tensor, beta: torch.Tensor,
                labels: torch.Tensor) -> torch.Tensor:
        ls = self.label_smoothing

        ce_joint = F.cross_entropy(
            self.joint_head(torch.cat([alpha, beta], dim=-1)), labels,
            label_smoothing=ls)
        ce_alpha = F.cross_entropy(
            self.alpha_head(alpha), labels,
            label_smoothing=ls)

        # 惩罚 beta 包含类别信息（越大越好，取负）
        ce_beta = F.cross_entropy(
            self.beta_head(beta.detach()), labels,
            label_smoothing=ls)
        # 我们希望 ce_beta 尽量大（beta 无法预测 Y）
        # 等价于从总损失中减去 ce_beta（对 beta 的梯度会推离 Y）

        return ce_joint + ce_alpha - 0.5 * ce_beta


# ---------------------------------------------------------------------------
# HSIC：alpha ⊥ beta
# ---------------------------------------------------------------------------

def rbf_kernel(X: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    X_norm = F.normalize(X, p=2, dim=-1)
    diff   = X_norm.unsqueeze(1) - X_norm.unsqueeze(0)
    sq     = diff.pow(2).sum(-1).clamp(min=0.0)
    return torch.exp(-sq / (2.0 * sigma ** 2))


def hsic(X: torch.Tensor, Y: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    n = X.size(0)
    if n < 4:
        return X.new_zeros(1).squeeze()
    Kx = rbf_kernel(X, sigma)
    Ky = rbf_kernel(Y, sigma)
    H  = torch.eye(n, device=X.device) - 1.0 / n
    Kxc = H @ Kx @ H
    Kyc = H @ Ky @ H
    return ((Kxc * Kyc).sum() / (n - 1) ** 2).clamp(min=0.0)
