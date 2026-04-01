import numpy as np
import matplotlib.pyplot as plt

def plot_confusion_matrix(cm, class_names, title="Confusion Matrix", save_path=None):
    cm = np.array(cm, dtype=float)

    # 行归一化为百分比
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_percent = np.divide(
        cm, row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums != 0
    ) * 100

    fig, ax = plt.subplots(figsize=(11, 9))

    # 颜色深浅按百分比显示
    im = ax.imshow(cm_percent, cmap="Blues", vmin=0, vmax=100)

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Recall (%)", fontsize=16)

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, fontsize=12)
    ax.set_yticklabels(class_names, fontsize=12)

    ax.set_xlabel("Predicted Label", fontsize=18)
    ax.set_ylabel("True Label", fontsize=18)
    ax.set_title(title, fontsize=22, weight="bold", pad=12)

    # 标注：百分比 + 原始计数
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm_percent[i, j]
            cnt = int(cm[i, j])
            color = "white" if val >= 50 else "black"
            ax.text(j, i, f"{val:.1f}%\n({cnt})",
                    ha="center", va="center",
                    color=color, fontsize=11)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()


# ===== 示例 =====
cm = [
    [392, 8, 0, 0, 0, 0],
    [0, 68, 0, 0, 0, 0],
    [0, 12, 76, 0, 0, 0],
    [0, 0, 4, 80, 0, 1],
    [0, 0, 0, 0, 80, 0],
    [0, 0, 0, 0, 0, 79],
]

class_names = [
    "Normal",
    "Lining\nErosion",
    "Lance\nBlockage",
    "Over-\nBlowing",
    "Mouth\nSlagging",
    "Cooling\nFailure"
]

plot_confusion_matrix(
    cm,
    class_names,
    title="Confusion Matrix — IAGNN\n(Row-Normalized, %)",
    save_path="confusion_matrix.png"
)