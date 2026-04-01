"""
compare_main.py — 对比实验
======================================
Active  : GIN / TopKPool-GNN / IEGNN / CAL / CI-GNN
Disabled: GraphSAGE / IAGNN / GATv2 / MTGNN / DIR-GNN

运行: python compare_main.py
"""

import argparse, os, random
import numpy as np
import torch
import torch.nn.functional as F

from main        import train_cignn, get_cignn_args, set_seed
from utils       import load_dataset
from train_utils import evaluate_model
from baseline_models import (
    GINModel, TopKPoolGNN, IEGNNModel, CALModel,
    # GraphSAGEModel,   # disabled
    # IAGNNModel,       # disabled
    # GATv2Model,       # disabled
    # MTGNNModel,       # disabled
    # DIRGNNModel,      # disabled
)
from plot_results import (
    plot_metric_bars, plot_single_metric, plot_radar,
    plot_all_confusion_matrices, plot_training_curves,
    plot_summary_table, plot_improvement,
    plot_tsne_comparison, SAVE_DIR,
)


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root",      default="data/nickel_v2")
    p.add_argument("--window_size",    type=int,   default=64)
    p.add_argument("--corr_threshold", type=float, default=0.5)
    p.add_argument("--batch_size",     type=int,   default=128)
    p.add_argument("--seed",           type=int,   default=42)
    p.add_argument("--force_regen",    action="store_true")
    p.add_argument("--epochs",         type=int,   default=200)
    p.add_argument("--lr",             type=float, default=5e-4)
    p.add_argument("--hidden",         type=int,   default=128)
    p.add_argument("--n_layers",       type=int,   default=4)
    p.add_argument("--dropout",        type=float, default=0.3)
    p.add_argument("--verbose",        type=int,   default=20)
    p.add_argument("--device",
                   default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


# -----------------------------------------------------------------------
# 训练追踪器
# -----------------------------------------------------------------------

class CurveTracker:
    def __init__(self): self.data = {}

    def track(self, model, train_loader, val_loader, device,
              epochs, lr, wd, class_weights, verbose, name,
              use_forward_train=False):
        from torch.optim.lr_scheduler import CosineAnnealingLR
        opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
        sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
        best_f1, best_st = 0.0, None
        ep_rec, ac_rec   = [], []

        for epoch in range(1, epochs + 1):
            model.train()
            for b in train_loader:
                b = b.to(device); opt.zero_grad()
                if use_forward_train:
                    loss = model.forward_train(
                        b.x, b.edge_index, b.batch,
                        b.y, class_weights, device)
                else:
                    loss = F.cross_entropy(
                        model(b.x, b.edge_index, b.batch),
                        b.y, weight=class_weights.to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            if epoch % verbose == 0 or epoch == epochs:
                res = evaluate_model(model, val_loader, device)
                ep_rec.append(epoch); ac_rec.append(res["acc"])
                print(f"  [{name}] {epoch:4d}/{epochs}  "
                      f"Acc={res['acc']:.1f}%  "
                      f"F1={res['f1']:.1f}%  MCC={res['mcc']:.1f}%")
                if res["f1"] > best_f1:
                    best_f1 = res["f1"]
                    best_st = {k: v.cpu().clone()
                               for k, v in model.state_dict().items()}

        if best_st:
            model.load_state_dict(
                {k: v.to(device) for k, v in best_st.items()})
        self.data[name] = {"epochs": ep_rec, "val_acc": ac_rec}
        return model


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    args   = get_args()
    device = torch.device(args.device)
    set_seed(args.seed)
    os.makedirs(SAVE_DIR, exist_ok=True)

    print("=" * 65)
    print("  Nickel Converter Fault Diagnosis — Comparison Experiment")
    print("  Methods: GIN / TopKPool-GNN / IEGNN / CAL / CI-GNN")
    print("=" * 65)
    print(f"Device: {device}\n")

    (train_loader, val_loader, test_loader,
     input_dim, num_classes, class_weights) = load_dataset(
        args.data_root, args.batch_size, args.seed,
        args.window_size, args.corr_threshold, args.force_regen)

    tracker = CurveTracker()
    results = {}
    SEP = "=" * 65

    def run(name, model, use_ft=False, lr=None, wd=1e-5):
        print(SEP); print(f"Training: {name}"); print(SEP)
        nonlocal results
        model = tracker.track(model, train_loader, val_loader, device,
                              args.epochs, lr or args.lr, wd,
                              class_weights, args.verbose, name,
                              use_forward_train=use_ft)
        results[name] = evaluate_model(model, test_loader, device)
        r = results[name]
        print(f"  {name}  → Acc={r['acc']:.2f}%  "
              f"F1={r['f1']:.2f}%  MCC={r['mcc']:.2f}%\n")
        return model   # 返回训练后模型，供 t-SNE 使用

    # ---- Active methods ------------------------------------------------

    gin = run("GIN",
              GINModel(input_dim, num_classes,
                       args.hidden, args.n_layers, args.dropout).to(device))

    topkpool = run("TopKPool-GNN",
                   TopKPoolGNN(input_dim, num_classes,
                               args.hidden, n_layers=3,
                               dropout=args.dropout).to(device))

    iegnn = run("IEGNN",
                IEGNNModel(input_dim, num_classes, args.hidden,
                           args.n_layers, args.dropout).to(device),
                use_ft=True)

    cal = run("CAL",
              CALModel(input_dim, num_classes, args.hidden,
                       args.n_layers, args.dropout,
                       causal_ratio=0.6).to(device),
              use_ft=True)

    # ---- Disabled methods (uncomment to re-enable) ---------------------
    # run("GraphSAGE",
    #     GraphSAGEModel(input_dim, num_classes,
    #                    args.hidden, args.n_layers, args.dropout).to(device))

    # run("IAGNN",
    #     IAGNNModel(input_dim, num_classes, args.hidden,
    #                args.n_layers, dropout=0.4,
    #                dropedge_p=0.15, temperature=2.0).to(device),
    #     wd=2e-4)

    # run("GATv2",
    #     GATv2Model(input_dim, num_classes, hidden=64, heads=4,
    #                n_layers=args.n_layers,
    #                dropout=args.dropout).to(device))

    # run("MTGNN",
    #     MTGNNModel(input_dim, num_classes, args.hidden,
    #                n_nodes=20, n_layers=args.n_layers,
    #                dropout=args.dropout).to(device))

    # run("DIR-GNN",
    #     DIRGNNModel(input_dim, num_classes, args.hidden,
    #                 args.n_layers, args.dropout,
    #                 causal_ratio=0.6, lambda_dir=0.5).to(device),
    #     use_ft=True)

    # ---- CI-GNN (via main.train_cignn) ---------------------------------
    print(SEP); print("Training: CI-GNN (proposed)"); print(SEP)
    cignn_args = get_cignn_args(override={
        "data_root":      args.data_root,
        "seed":           args.seed,
        "batch_size":     args.batch_size,
        "window_size":    args.window_size,
        "corr_threshold": args.corr_threshold,
        "verbose":        args.verbose,
        "device":         str(device),
    })
    ci_curve = {}
    gce = train_cignn(cignn_args, train_loader, val_loader,
                       input_dim, num_classes, class_weights, device,
                       curve_tracker=ci_curve)
    tracker.data["CI-GNN"] = ci_curve
    results["CI-GNN"] = evaluate_model(gce, test_loader, device)
    r = results["CI-GNN"]
    print(f"  CI-GNN  → Acc={r['acc']:.2f}%  "
          f"F1={r['f1']:.2f}%  MCC={r['mcc']:.2f}%\n")

    # ---- 汇总 ----------------------------------------------------------
    print(SEP); print("FINAL RESULTS (Test Set)"); print(SEP)
    print(f"  {'Method':<16} {'Accuracy':>10} {'Macro F1':>10} {'MCC':>10}")
    print(f"  {'-'*52}")
    for m, res in results.items():
        tag = "  ← proposed" if m == "CI-GNN" else ""
        print(f"  {m:<16} {res['acc']:>9.2f}%  "
              f"{res['f1']:>9.2f}%  {res['mcc']:>9.2f}%{tag}")

    # ---- 绘图（只画 5 个方法）-----------------------------------------
    PLOT_METHODS = ["GIN", "TopKPool-GNN", "IEGNN", "CAL", "CI-GNN (Ours)"]

    # 把 results / tracker 里的 "CI-GNN" 重命名为 "CI-GNN (Ours)"
    if "CI-GNN" in results:
        results["CI-GNN (Ours)"] = results.pop("CI-GNN")
    if "CI-GNN" in tracker.data:
        tracker.data["CI-GNN (Ours)"] = tracker.data.pop("CI-GNN")

    plot_r = {m: results[m]      for m in PLOT_METHODS if m in results}
    plot_h = {m: tracker.data[m] for m in PLOT_METHODS if m in tracker.data}

    print(f"\nGenerating plots → {SAVE_DIR}/  (methods: {list(plot_r.keys())})")
    plot_metric_bars(plot_r)
    plot_single_metric(plot_r, "acc", "Accuracy (%)",
                        os.path.join(SAVE_DIR, "accuracy_bar.png"))
    plot_single_metric(plot_r, "f1",  "Macro F1 (%)",
                        os.path.join(SAVE_DIR, "f1_bar.png"))
    plot_single_metric(plot_r, "mcc", "MCC (%)",
                        os.path.join(SAVE_DIR, "mcc_bar.png"))
    plot_radar(plot_r)
    plot_all_confusion_matrices(plot_r)
    plot_training_curves(plot_h)
    plot_summary_table(plot_r)
    plot_improvement(plot_r)
    # ---- t-SNE（只画5个出图方法）------------------------------------
    tsne_models = {
        "GIN":           gin,
        "TopKPool-GNN":  topkpool,
        "IEGNN":         iegnn,
        "CAL":           cal,
        "CI-GNN (Ours)": gce,
    }
    plot_tsne_comparison(tsne_models, test_loader, device)
    print(f"\nAll plots saved to: {os.path.abspath(SAVE_DIR)}/")



if __name__ == "__main__":
    main()
