"""
explain.py
==========
CI-GNN 可解释性模块 — 镍顶吹炉故障诊断

节点重要性计算: 遮蔽法 (Occlusion-based, 无需梯度)
  对每个节点 i，将其特征置零后重新预测，
  重要性 = 原始预测置信度 - 遮蔽后置信度
  值越高说明该传感器越关键。

完全不依赖 .backward()，不受 no_grad 上下文影响。
"""

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_generator import VARIABLE_NAMES, CLASS_NAMES


# -----------------------------------------------------------------------
# 遮蔽法节点重要性
# -----------------------------------------------------------------------

@torch.no_grad()
def compute_node_importance(gce, batch, device):
    """
    遮蔽法: 逐一将每个节点特征置零，观察预测置信度下降幅度。

    Returns:
        importance : [B, N_VARS]  numpy array (越大越重要)
        preds      : [B]          predicted labels (numpy)
    """
    gce.eval()

    x          = batch.x.to(device)          # [N_total, feat_dim]
    edge_index = batch.edge_index.to(device)
    b          = batch.batch.to(device)
    n_graphs   = int(b.max().item()) + 1
    n_vars     = 20

    # 原始预测置信度
    logits_orig = gce.predict(x, edge_index, b)          # [B, num_classes]
    probs_orig  = F.softmax(logits_orig, dim=-1)          # [B, num_classes]
    preds       = logits_orig.argmax(dim=-1).cpu().numpy()

    # 每张图预测类的置信度
    base_conf = probs_orig[torch.arange(n_graphs), preds].cpu().numpy()  # [B]

    importance = np.zeros((n_graphs, n_vars), dtype=np.float32)

    # 按图+节点逐一遮蔽
    for node_idx in range(n_vars):
        x_masked = x.clone()
        # 找出所有图中第 node_idx 个节点（每张图节点数固定=20）
        global_node_ids = []
        for g in range(n_graphs):
            g_mask  = (b == g).nonzero(as_tuple=True)[0]
            if len(g_mask) > node_idx:
                global_node_ids.append(g_mask[node_idx].item())

        if len(global_node_ids) == 0:
            continue

        # 置零
        x_masked[global_node_ids] = 0.0

        logits_masked = gce.predict(x_masked, edge_index, b)
        probs_masked  = F.softmax(logits_masked, dim=-1)
        masked_conf   = probs_masked[torch.arange(n_graphs), preds].cpu().numpy()

        drop = base_conf - masked_conf    # [B]  正值=该节点重要
        for g in range(n_graphs):
            if g < len(global_node_ids):
                importance[g, node_idx] = max(float(drop[g]), 0.0)

    return importance, preds


# -----------------------------------------------------------------------
# 每类故障平均重要性汇总
# -----------------------------------------------------------------------

def class_importance_summary(gce, loader, device, top_k=5):
    """
    对整个数据集，按真实类别聚合平均节点重要性。
    打印每类故障最重要的 top_k 个传感器。
    """
    print("\n" + "=" * 60)
    print("CI-GNN 可解释性分析 — 各故障关键传感器 (遮蔽法)")
    print("=" * 60)

    class_imp   = {c: [] for c in range(6)}
    class_corr  = {c: 0  for c in range(6)}
    class_total = {c: 0  for c in range(6)}

    for batch in loader:
        labels = batch.y.cpu().numpy()
        imp, preds = compute_node_importance(gce, batch, device)

        for i, (label, pred) in enumerate(zip(labels, preds)):
            label = int(label)
            if i < imp.shape[0]:
                class_imp[label].append(imp[i])
            if pred == label:
                class_corr[label] += 1
            class_total[label] += 1

    results = {}
    for c in range(6):
        if len(class_imp[c]) == 0:
            continue

        avg_imp = np.mean(class_imp[c], axis=0)   # [N_VARS]
        top_idx = np.argsort(avg_imp)[::-1][:top_k]
        acc_c   = 100.0 * class_corr[c] / max(class_total[c], 1)

        print(f"\n  类别 {c}: {CLASS_NAMES[c]}  (类内准确率: {acc_c:.1f}%)")
        print(f"  {'排名':<4} {'传感器':<22} {'重要性(置信度下降)':>18}")
        print(f"  {'-'*46}")
        for rank, idx in enumerate(top_idx):
            print(f"  {rank+1:<4} {VARIABLE_NAMES[idx]:<22} {avg_imp[idx]:>18.4f}")

        results[c] = {"avg_importance": avg_imp, "top_idx": top_idx}

    return results


# -----------------------------------------------------------------------
# 可视化: 重要性热力图
# -----------------------------------------------------------------------

def plot_importance_heatmap(results: dict,
                             save_path: str = "fault_importance.png"):
    n_classes = 6
    n_vars    = 20

    matrix = np.zeros((n_classes, n_vars), dtype=np.float32)
    for c, res in results.items():
        imp = res["avg_importance"]
        rng = imp.max() - imp.min() + 1e-8
        matrix[c] = (imp - imp.min()) / rng

    fig, ax = plt.subplots(figsize=(18, 5))
    im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)

    ax.set_xticks(range(n_vars))
    ax.set_xticklabels(VARIABLE_NAMES, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n_classes))
    ax.set_yticklabels([CLASS_NAMES[c] for c in range(n_classes)], fontsize=9)

    for i in range(n_classes):
        for j in range(n_vars):
            val   = matrix[i, j]
            color = "white" if val > 0.6 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=6, color=color)

    plt.colorbar(im, ax=ax, label="归一化重要性")
    ax.set_title("CI-GNN 因果子图分析 — 各故障关键传感器热力图\n"
                 "(镍顶吹炉故障诊断, 遮蔽法)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n热力图已保存: {save_path}")


# -----------------------------------------------------------------------
# 可视化: 混淆矩阵
# -----------------------------------------------------------------------

def plot_confusion_matrix(cm: np.ndarray,
                           save_path: str = "confusion_matrix.png"):
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm, cmap="Blues")

    n = cm.shape[0]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    labels = [CLASS_NAMES[i] for i in range(n)]
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("预测类别", fontsize=10)
    ax.set_ylabel("真实类别", fontsize=10)
    ax.set_title("混淆矩阵 — 镍顶吹炉故障诊断 (CI-GNN)", fontsize=11)

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm  = cm / (row_sums + 1e-8)
    for i in range(n):
        for j in range(n):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm[i,j]}\n({cm_norm[i,j]*100:.1f}%)",
                    ha="center", va="center", fontsize=7, color=color)

    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"混淆矩阵已保存: {save_path}")


# -----------------------------------------------------------------------
# 边级可解释性（EdgeScorer 因果权重）
# -----------------------------------------------------------------------

EDGE_COLORS_BY_CLASS = {
    0: "#4C72B0",   # Normal      — 蓝
    1: "#C44E52",   # Lining      — 红
    2: "#DD8452",   # Lance       — 橙
    3: "#E8A020",   # OverBlow    — 金
    4: "#8172B2",   # Slagging    — 紫
    5: "#1D9E75",   # Cooling     — 绿
}

CLASS_NAMES_EN = {
    0: "Normal",
    1: "Lining Erosion",
    2: "Lance Blockage",
    3: "Over-Blowing",
    4: "Mouth Slagging",
    5: "Cooling Failure",
}

# 节点物理分组（用于布局）— 按工艺位置排列成圆形
NODE_GROUPS = {
    "Temperature":   [0, 1, 2, 15],
    "Pressure":      [3, 4, 5],
    "Flow":          [6, 7, 8],
    "Vibration":     [9, 10, 11],
    "Gas":           [12, 13, 14],
    "Shell/Pos":     [16, 17, 18, 19],
}



# ═══════════════════════════════════════════════════════════════════════
# 边级因果可解释性 — 环形节点链接图（Circular Node-link Diagram）
# ═══════════════════════════════════════════════════════════════════════

import math
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors

# -----------------------------------------------------------------------
# 常量
# -----------------------------------------------------------------------

CLASS_NAMES_EN = {
    0: "Normal",
    1: "Lining Erosion",
    2: "Lance Blockage",
    3: "Over-Blowing",
    4: "Mouth Slagging",
    5: "Cooling Failure",
}

FAULT_PALETTE = {
    1: "#C44E52",
    2: "#DD8452",
    3: "#E8A020",
    4: "#8172B2",
    5: "#1D9E75",
}

# 节点物理分组（顺序决定圆弧排列）
NODE_GROUPS = [
    ("Temperature",  [0, 1, 2, 15],    "#C44E52"),
    ("Pressure",     [3, 4, 5],        "#DD8452"),
    ("Flow",         [6, 7, 8],        "#55A868"),
    ("Vibration",    [9, 10, 11],      "#8172B2"),
    ("Gas",          [12, 13, 14],     "#E8A020"),
    ("Shell/Pos",    [16, 17, 18, 19], "#4C72B0"),
]

NODE_COLOR = {}
for _g, _ids, _c in NODE_GROUPS:
    for _i in _ids:
        NODE_COLOR[_i] = _c

# 传感器简称
SHORT = [n.split("(")[0] if "(" in n else n[:6]
         for n in VARIABLE_NAMES]


# -----------------------------------------------------------------------
# 布局：节点按分组顺序排列在圆周上，组间保留小间隙
# -----------------------------------------------------------------------

def _circular_pos(n=20, radius=1.0, gap_deg=6.0):
    """
    返回 {node_idx: (x, y, angle_rad)}
    节点按 NODE_GROUPS 顺序排列，组间留 gap_deg 度间距。
    """
    order = []
    for _, ids, _ in NODE_GROUPS:
        order.extend(ids)
    for i in range(n):
        if i not in order:
            order.append(i)

    n_gaps    = len(NODE_GROUPS)
    total_gap = math.radians(gap_deg) * n_gaps
    slot      = (2 * math.pi - total_gap) / n

    pos = {}
    cur = -math.pi / 2          # 从正上方 (-90°) 开始
    for k, node in enumerate(order):
        pos[node] = (radius * math.cos(cur),
                     radius * math.sin(cur),
                     cur)
        cur += slot
        # 组末尾加间隙
        for _, ids, _ in NODE_GROUPS:
            if node == ids[-1]:
                cur += math.radians(gap_deg)
                break
    return pos


# -----------------------------------------------------------------------
# 贝塞尔曲线弧（向圆心内弯）
# -----------------------------------------------------------------------

def _draw_arc(ax, x0, y0, x1, y1, color, lw, alpha, bend=0.38, npts=80):
    """二次贝塞尔弧，控制点向原点收缩 bend 倍，产生内弯效果。"""
    mx = (x0 + x1) / 2 * (1 - bend)
    my = (y0 + y1) / 2 * (1 - bend)
    t  = np.linspace(0, 1, npts)
    bx = (1-t)**2*x0 + 2*(1-t)*t*mx + t**2*x1
    by = (1-t)**2*y0 + 2*(1-t)*t*my + t**2*y1
    ax.plot(bx, by, color=color, lw=lw, alpha=alpha,
            solid_capstyle="round", zorder=2)


# -----------------------------------------------------------------------
# 提取每类故障的边级因果权重
# -----------------------------------------------------------------------

@torch.no_grad()
def compute_edge_importance(gce, loader, device, target_class,
                             n_samples=300):
    """
    对 target_class 的样本，用 EdgeScorer 计算平均因果边权重。

    策略：直接遍历 batch，找属于 target_class 的图，
    逐图提取 EdgeScorer 权重并累加平均，避免复杂 Batch 重组。

    Returns
    -------
    edge_index : np.ndarray [2, E]   边的 (src, dst) — 以第一张图为参考
    avg_w      : np.ndarray [E]      归一化平均权重 ∈ [0,1]
    node_imp   : np.ndarray [20]     归一化节点遮蔽重要性 ∈ [0,1]
    """
    from torch_geometric.data import Data, Batch

    gce.eval()

    ei_ref     = None      # 参考边（第一张目标类图的 edge_index，local 0..19）
    E_ref      = None
    w_acc      = None
    count      = 0
    ni_acc     = np.zeros(20, np.float64)
    ni_count   = 0

    for batch in loader:
        if count >= n_samples:
            break
        batch = batch.to(device)
        B     = int(batch.batch.max().item()) + 1

        for g in range(B):
            if count >= n_samples:
                break
            if int(batch.y[g]) != target_class:
                continue

            # 提取第 g 张图
            node_mask = (batch.batch == g)
            g_nodes   = node_mask.nonzero(as_tuple=True)[0]   # 全局节点 id
            offset    = int(g_nodes[0])
            n_nodes   = len(g_nodes)

            # 边掩码：src 属于本图
            e_mask = node_mask[batch.edge_index[0]]
            g_ei_global = batch.edge_index[:, e_mask]         # [2, E_g]
            g_ei_local  = g_ei_global - offset                # local 0..n-1
            g_ei_local  = g_ei_local.clamp(0, n_nodes - 1)

            if g_ei_local.size(1) == 0:
                continue

            # 取本图节点特征
            g_x = batch.x[g_nodes]                            # [N, feat]

            # 构建单图 batch
            g_batch = torch.zeros(n_nodes, dtype=torch.long,
                                  device=device)

            # 编码
            alpha_mu, *_ = gce.encoder(g_x, g_ei_local, g_batch)
            alpha_node   = alpha_mu[g_batch]                  # [N, alpha_dim]
            w = gce.edge_scorer(alpha_node, g_ei_local)       # [E_g]
            w_np = w.cpu().numpy().astype(np.float64)

            # 初始化参考边
            if ei_ref is None:
                ei_ref = g_ei_local.cpu().numpy()             # [2, E]
                E_ref  = ei_ref.shape[1]
                w_acc  = np.zeros(E_ref, np.float64)

            if len(w_np) != E_ref:
                continue    # 跳过边数不一致的图（理论上不该发生）

            w_acc  += w_np
            count  += 1

            # 节点遮蔽重要性（简化：单图 batch）
            g_data  = Data(x=g_x, edge_index=g_ei_local,
                           y=batch.y[g:g+1], batch=g_batch)
            imp, _  = compute_node_importance(gce, g_data, device)
            ni_acc += imp.mean(axis=0)
            ni_count += 1

    if count == 0 or ei_ref is None:
        return None, None, np.zeros(20)

    avg_w = w_acc / count

    # 归一化到 [0,1]
    wmin, wmax = avg_w.min(), avg_w.max()
    avg_w = (avg_w - wmin) / (wmax - wmin + 1e-8)

    ni = ni_acc / max(ni_count, 1)
    nmin, nmax = ni.min(), ni.max()
    ni = (ni - nmin) / (nmax - nmin + 1e-8)

    return ei_ref, avg_w, ni


# -----------------------------------------------------------------------
# 主绘图函数：环形节点链接图
# -----------------------------------------------------------------------

def plot_edge_importance(gce, loader, device,
                          target_classes=None,
                          save_path="edge_importance.png",
                          n_samples=300,
                          top_k_edges=30,
                          show_all_edges=True):
    """
    环形节点链接图（Circular Node-link Diagram）。

    参数
    ----
    top_k_edges   : 只画权重最高的 top_k 条边（避免过度拥挤）
    show_all_edges: True → 先用极细线画所有边作背景，再突出高权重边
    """
    if target_classes is None:
        target_classes = list(range(1, 6))

    n_cls = len(target_classes)
    fig, axes = plt.subplots(1, n_cls,
                              figsize=(5.4 * n_cls, 5.8),
                              facecolor="white")
    if n_cls == 1:
        axes = [axes]

    pos = _circular_pos(20)

    for ax, cls_id in zip(axes, target_classes):
        fault_col = FAULT_PALETTE.get(cls_id, "#555555")
        print(f"  Edge diagram: class {cls_id}  {CLASS_NAMES_EN[cls_id]} ...")

        ei_ref, avg_w, node_imp = compute_edge_importance(
            gce, loader, device, cls_id, n_samples)

        ax.set_aspect("equal")
        ax.set_xlim(-1.55, 1.55)
        ax.set_ylim(-1.62, 1.62)
        ax.axis("off")

        # ---- 绘边 -------------------------------------------------------
        if ei_ref is not None and len(avg_w) > 0:
            E = ei_ref.shape[1]

            # 排序：低权先画（被高权覆盖）
            order = np.argsort(avg_w)

            # 确定 top-k 阈值
            k         = min(top_k_edges, E)
            topk_mask = np.zeros(E, bool)
            topk_mask[np.argsort(avg_w)[-k:]] = True

            for eidx in order:
                src, dst = int(ei_ref[0, eidx]), int(ei_ref[1, eidx])
                if src == dst:
                    continue
                x0, y0, _ = pos[src]
                x1, y1, _ = pos[dst]
                w = float(avg_w[eidx])

                if show_all_edges and not topk_mask[eidx]:
                    # 背景边：极细、极淡
                    _draw_arc(ax, x0, y0, x1, y1,
                              color="#CCCCCC", lw=0.3, alpha=0.25)
                elif topk_mask[eidx]:
                    # 高权重边：宽度 + 颜色深度随权重变化
                    lw    = 0.8 + 4.5 * w
                    alpha = 0.25 + 0.70 * w
                    _draw_arc(ax, x0, y0, x1, y1,
                              fault_col, lw, alpha)
        else:
            ax.text(0, 0, "No edges extracted",
                    ha="center", va="center", fontsize=9, color="gray")

        # ---- 绘节点 -----------------------------------------------------
        for i in range(20):
            x, y, angle = pos[i]
            nc    = NODE_COLOR.get(i, "#888888")
            nsize = 60 + 380 * float(node_imp[i])

            # 高重要性节点：外发光圈（故障色半透明）
            if node_imp[i] > 0.50:
                ax.scatter(x, y, s=nsize * 2.2,
                           color=fault_col, zorder=3,
                           linewidths=0, alpha=0.18)

            ax.scatter(x, y, s=nsize, color=nc,
                       zorder=4, linewidths=1.0,
                       edgecolors="white")

            # 标签：放在节点外侧
            lr = 1.24
            lx = lr * math.cos(angle)
            ly = lr * math.sin(angle)
            ca = math.cos(angle)
            sa = math.sin(angle)
            ha = "left" if ca > 0.12 else "right" if ca < -0.12 else "center"
            va = "bottom" if sa > 0.15 else "top" if sa < -0.15 else "center"
            fw = "bold" if node_imp[i] > 0.50 else "normal"
            fs = 6.8 if node_imp[i] > 0.50 else 6.0
            ax.text(lx, ly, SHORT[i],
                    ha=ha, va=va, fontsize=fs,
                    fontweight=fw, color=nc, zorder=5)

        # ---- 组弧线（背景装饰，标注分组范围）---------------------------
        for grp_name, ids, grp_col in NODE_GROUPS:
            if not ids:
                continue
            angles = [pos[i][2] for i in ids]
            a_min, a_max = min(angles), max(angles)
            pad = math.radians(2)
            arc_r = 1.40
            ts = np.linspace(a_min - pad, a_max + pad, 40)
            ax.plot([arc_r * math.cos(t) for t in ts],
                    [arc_r * math.sin(t) for t in ts],
                    color=grp_col, lw=2.5, alpha=0.35,
                    solid_capstyle="round", zorder=1)

        # ---- 标题 -------------------------------------------------------
        ax.set_title(f"Class {cls_id}  —  {CLASS_NAMES_EN[cls_id]}",
                     fontsize=10, fontweight="bold",
                     color=fault_col, pad=4)

        # ---- 颜色条（手绘渐变）-----------------------------------------
        bar_x  = np.linspace(-0.40, 0.40, 50)
        bar_y0 = -1.52
        r0, g0, b0 = mcolors.to_rgb(fault_col)
        for k_i, bx in enumerate(bar_x):
            frac = k_i / 49
            ax.add_patch(plt.Rectangle(
                (bx, bar_y0), (bar_x[1]-bar_x[0]) * 1.1, 0.055,
                color=(r0, g0, b0, 0.12 + 0.83 * frac),
                zorder=1))
        ax.text(-0.42, bar_y0 - 0.06, "low",
                fontsize=6, ha="left",   color="#888888")
        ax.text( 0.42, bar_y0 - 0.06, "high",
                fontsize=6, ha="right",  color="#888888")
        ax.text( 0.00, bar_y0 - 0.06, "causal edge weight",
                fontsize=6, ha="center", color="#888888")

    # ---- 全局图例（节点分组）-------------------------------------------
    patches = [mpatches.Patch(color=c, label=g)
               for g, _, c in NODE_GROUPS]
    fig.legend(handles=patches, loc="lower center", ncol=6,
               fontsize=8, framealpha=0.9,
               title="Node group  |  Node size = occlusion importance  |"
                     "  Bold label = key sensor",
               title_fontsize=7.5,
               bbox_to_anchor=(0.5, -0.04))

    fig.suptitle(
        "CI-GNN  Edge-Level Causal Interpretation\n"
        "Circular Node-link Diagram  —  Nickel Converter Fault Diagnosis",
        fontsize=11, fontweight="bold", y=1.02)

    plt.tight_layout(rect=[0, 0.07, 1, 1])
    plt.savefig(save_path, dpi=180, bbox_inches="tight",
                facecolor="white")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_edge_importance_per_class(gce, loader, device,
                                    save_dir="results",
                                    n_samples=300):
    """为每类故障单独保存一张高分辨率环形链接图。"""
    import os
    os.makedirs(save_dir, exist_ok=True)
    for cls_id in range(1, 6):
        path = os.path.join(save_dir,
                            f"edge_importance_class{cls_id}.png")
        plot_edge_importance(gce, loader, device,
                              target_classes=[cls_id],
                              save_path=path,
                              n_samples=n_samples)
