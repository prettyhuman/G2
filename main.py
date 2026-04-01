"""
main.py — CI-GNN v3 镍顶吹炉故障诊断
=======================================
单独运行: python main.py
对比实验: from main import train_cignn, get_cignn_args
"""

import argparse
import random
import numpy as np
import torch
import torch.nn.functional as F

from GraphVAE       import GraphEncoder, GraphDecoder
from GIN_classifier import GINNet
from GCE            import GenerativeCausalExplainer
from causaleffect   import CMIEstimator, hsic as hsic_fn
from utils          import load_dataset, evaluate
from explain        import (class_importance_summary,
                             plot_importance_heatmap,
                             plot_confusion_matrix,
                             plot_edge_importance,
                             plot_edge_importance_per_class)


# -----------------------------------------------------------------------
# 参数
# -----------------------------------------------------------------------

def get_cignn_args(override: dict = None):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--data_root",         default="data/nickel")
    p.add_argument("--window_size",       type=int,   default=64)
    p.add_argument("--corr_threshold",    type=float, default=0.5)
    p.add_argument("--batch_size",        type=int,   default=128)
    p.add_argument("--seed",              type=int,   default=42)
    p.add_argument("--force_regen",       action="store_true")

    # GraphVAE
    p.add_argument("--GVAE_hidden_dim",   type=int,   default=128)
    p.add_argument("--GAT_heads",         type=int,   default=4)

    # Stage 1
    p.add_argument("--stage1_epochs",     type=int,   default=120)
    p.add_argument("--stage1_lr",         type=float, default=1e-3)
    p.add_argument("--recon_threshold",   type=float, default=0.02)

    # GIN classifier
    p.add_argument("--GIN_hidden_dim",    type=int,   default=128)
    p.add_argument("--GIN_num_layers",    type=int,   default=4)
    p.add_argument("--readout",           default="sum")
    p.add_argument("--dropout",           type=float, default=0.3)

    # Stage 2
    p.add_argument("--stage2_epochs",     type=int,   default=300)
    p.add_argument("--stage2_lr",         type=float, default=1e-4)   # 更低更稳
    p.add_argument("--lambda_cmi",        type=float, default=0.8)    # 更强因果约束
    p.add_argument("--lambda_hsic",       type=float, default=0.2)
    p.add_argument("--label_smoothing",   type=float, default=0.05)
    p.add_argument("--use_class_weight",  action="store_true", default=True)

    p.add_argument("--device",
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--verbose",           type=int,   default=10)
    p.add_argument("--no_explain",        action="store_true")

    args, _ = p.parse_known_args()

    if override:
        for k, v in override.items():
            setattr(args, k, v)

    args.Nalpha = args.GVAE_hidden_dim // 2
    args.Nbeta  = args.GVAE_hidden_dim // 2
    return args


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# -----------------------------------------------------------------------
# 核心训练函数
# -----------------------------------------------------------------------

def train_cignn(args, train_loader, val_loader,
                input_dim, num_classes, class_weights, device,
                curve_tracker=None):
    """
    训练 CI-GNN v3 并返回最优 gce。
    v3 改进：因果边权重 + 双路预测 + 更强 CMI 估计器
    """

    # ---- 构建模型 -------------------------------------------------------
    encoder = GraphEncoder(
        input_dim, args.GVAE_hidden_dim, device,
        heads=getattr(args, "GAT_heads", 4)
    ).to(device)

    # Stage1 重建用的全图 decoder
    decoder = GraphDecoder(args.Nalpha + args.Nbeta, input_dim).to(device)

    # causal_decoder 仅 Stage1 用（Stage2 已不再使用它）
    causal_decoder = GraphDecoder(args.Nalpha, input_dim).to(device)

    classifier = GINNet(input_dim, num_classes, args, device).to(device)

    gce = GenerativeCausalExplainer(
        classifier, decoder, encoder, causal_decoder, device,
        num_classes=num_classes
    ).to(device)

    cmi_estimator = CMIEstimator(
        args.Nalpha, args.Nbeta, num_classes,
        label_smoothing=getattr(args, "label_smoothing", 0.05)
    ).to(device)

    total_p = (sum(p.numel() for p in gce.parameters())
               + sum(p.numel() for p in cmi_estimator.parameters()))
    print(f"  [CI-GNN v3] Parameters: {total_p:,}")

    # ---- Stage 1: GraphVAE 预训练 ----------------------------------------
    print("\n  [CI-GNN v3] Stage 1: GraphVAE pre-training")
    s1  = list(encoder.parameters()) + list(decoder.parameters())
    o1  = torch.optim.Adam(s1, lr=args.stage1_lr, weight_decay=1e-5)
    s1s = torch.optim.lr_scheduler.ReduceLROnPlateau(
              o1, patience=12, factor=0.5, min_lr=1e-5)

    for epoch in range(1, args.stage1_epochs + 1):
        gce.train()
        r_sum = nb = 0.0
        for b in train_loader:
            b = b.to(device); o1.zero_grad()
            loss, r = gce.stage1_loss(b.x, b.edge_index, b.batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(s1, 1.0)
            o1.step()
            r_sum += r; nb += 1
        avg_r = r_sum / nb
        s1s.step(avg_r)
        if args.verbose and epoch % args.verbose == 0:
            print(f"    S1 {epoch:4d}/{args.stage1_epochs}  recon={avg_r:.4f}")
        if avg_r < args.recon_threshold:
            print(f"    Stage1 early stop @ {epoch}"); break

    # ---- Stage 2: 因果子图 + 分类器（v3）---------------------------------
    print("\n  [CI-GNN v3] Stage 2: Causal-edge GIN + dual-path training")

    # s2 包含：encoder + edge_scorer + direct_head + classifier + cmi
    s2 = (list(encoder.parameters())
          + list(gce.edge_scorer.parameters())
          + list(gce.direct_head.parameters())
          + list(gce.classifier.parameters())
          + list([gce.ensemble_w])
          + list(cmi_estimator.parameters()))

    o2  = torch.optim.Adam(s2, lr=args.stage2_lr, weight_decay=1e-5)
    s2s = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
              o2, T_0=80, T_mult=2, eta_min=1e-6)

    best_f1, best_state = 0.0, None
    ep_rec, ac_rec      = [], []
    ls = getattr(args, "label_smoothing", 0.05)

    for epoch in range(1, args.stage2_epochs + 1):
        gce.train(); cmi_estimator.train()
        tot = cls_s = cmi_s = hsic_s = nb = 0.0

        for b in train_loader:
            b = b.to(device); o2.zero_grad()

            alpha_mu, _, beta_mu, _, _ = gce.encoder(b.x, b.edge_index, b.batch)

            # v3 核心：因果边权重 + 双路预测
            logits, edge_w = gce._causal_forward(
                b.x, b.edge_index, b.batch, alpha_mu)

            # 分类损失（标签平滑）
            cls = F.cross_entropy(
                logits, b.y,
                weight=class_weights.to(device) if args.use_class_weight else None,
                label_smoothing=ls)

            # 因果正则
            cmi  = cmi_estimator(alpha_mu, beta_mu, b.y)
            hsic = hsic_fn(alpha_mu, beta_mu)

            # 边稀疏性正则（让因果边比例适中，~60%）
            sparsity = (edge_w.mean() - 0.60).pow(2)

            loss = cls + args.lambda_cmi * cmi \
                       + args.lambda_hsic * hsic \
                       + 0.05 * sparsity

            if not torch.isfinite(loss): loss = cls
            loss.backward()
            torch.nn.utils.clip_grad_norm_(s2, 1.0)
            o2.step()

            tot   += loss.item(); cls_s  += cls.item()
            cmi_s += cmi.item(); hsic_s += hsic.item(); nb += 1
        s2s.step()

        if args.verbose and (epoch % args.verbose == 0
                              or epoch == args.stage2_epochs):
            res = evaluate(gce, val_loader, device)
            ep_rec.append(epoch); ac_rec.append(res["acc"])
            print(f"    S2 {epoch:4d}/{args.stage2_epochs}  "
                  f"loss={tot/nb:.4f}  cls={cls_s/nb:.4f}  "
                  f"| Val Acc={res['acc']:.1f}%  "
                  f"F1={res['f1']:.1f}%  MCC={res['mcc']:.1f}%")
            if res["f1"] > best_f1:
                best_f1 = res["f1"]
                best_state = {k: v.cpu().clone()
                              for k, v in gce.state_dict().items()}

    if best_state:
        gce.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    if curve_tracker is not None:
        curve_tracker["epochs"]  = ep_rec
        curve_tracker["val_acc"] = ac_rec

    return gce


# -----------------------------------------------------------------------
# 单独运行入口
# -----------------------------------------------------------------------

def main():
    args   = get_cignn_args()
    device = torch.device(args.device)
    set_seed(args.seed)

    print("=" * 60)
    print("  CI-GNN v3 — 镍顶吹炉故障诊断系统")
    print("  (因果边权重 + 双路预测 + 增强 CMI)")
    print("=" * 60)
    print(f"设备: {device}")

    (train_loader, val_loader, test_loader,
     input_dim, num_classes, class_weights) = load_dataset(
        args.data_root, args.batch_size, args.seed,
        args.window_size, args.corr_threshold, args.force_regen)

    gce = train_cignn(args, train_loader, val_loader,
                      input_dim, num_classes, class_weights, device)

    print("\n" + "=" * 60)
    print("最终评估结果")
    print("=" * 60)
    for split, loader in [("训练集", train_loader),
                           ("验证集", val_loader),
                           ("测试集", test_loader)]:
        res = evaluate(gce, loader, device)
        print(f"  {split}  Acc={res['acc']:.2f}%  "
              f"F1={res['f1']:.2f}%  MCC={res['mcc']:.2f}%")

    test_res = evaluate(gce, test_loader, device, verbose=True)
    torch.save(gce.state_dict(), "ci_gnn_nickel.pt")
    print("\n模型已保存 → ci_gnn_nickel.pt")

    if not args.no_explain:
        print("\n" + "=" * 60)
        print("可解释性分析")
        print("=" * 60)
        results = class_importance_summary(gce, test_loader, device, top_k=5)
        plot_importance_heatmap(results, "fault_importance.png")
        plot_confusion_matrix(test_res["cm"], "confusion_matrix.png")
        # 边级因果权重图（5类故障合图 + 每类单独图）
        plot_edge_importance(gce, test_loader, device,
                             save_path="edge_importance_all.png")
        plot_edge_importance_per_class(gce, test_loader, device,
                                       save_dir="results")


if __name__ == "__main__":
    main()
