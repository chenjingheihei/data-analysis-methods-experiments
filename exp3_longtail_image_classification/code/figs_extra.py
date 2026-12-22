"""Figures that do not depend on the final model: metric theory, augmentation,
and the method pipeline."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms.v2 as T
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

FIG = r"D:\deepseek harness_workplace\cifar_longtail\figs"
DATA = r"D:\deepseek harness_workplace\cifar_longtail\data.npz"
os.makedirs(FIG, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 160


# ------------------------------------------------------------------ fig06
def fig_macro_f1_sensitivity():
    """Worst-case per-class F1 when k of n_c samples are missed (no FP)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    sizes = [8, 10, 13, 18, 24, 32, 42, 56, 75, 100]
    cmap = plt.cm.viridis(np.linspace(0.1, 0.85, len(sizes)))
    for n, col in zip(sizes, cmap):
        k = np.arange(0, min(n, 12) + 1)
        f1 = 2 * (n - k) / (2 * n - k)
        axes[0].plot(k, f1, "o-", ms=3, color=col, label=f"n={n}")
    axes[0].set_xlabel("该类被错误分类的样本数 k")
    axes[0].set_ylabel("该类 F1 的上界")
    axes[0].set_title("单个错误的代价：类越小，F1 下降越陡")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=6.5, ncol=2, loc="lower left")

    # marginal damage of one error, per class
    sizes_arr = np.array(sizes)
    drop = 1 - 2 * (sizes_arr - 1) / (2 * sizes_arr - 1)
    axes[1].bar(range(len(sizes)), drop / 10 * 100, color="#4c72b0")
    axes[1].set_xticks(range(len(sizes)))
    axes[1].set_xticklabels([str(s) for s in sizes], fontsize=8)
    axes[1].set_xlabel("该类的样本数 n")
    axes[1].set_ylabel("Macro-F1 损失（百分点）")
    axes[1].set_title("每错 1 个样本对 Macro-F1 的边际影响")
    for i, d in enumerate(drop / 10 * 100):
        axes[1].text(i, d + 0.02, f"{d:.2f}", ha="center", fontsize=7)
    axes[1].set_ylim(0, max(drop / 10 * 100) * 1.25)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig06_metric_sensitivity.png"), bbox_inches="tight")
    plt.close()


# ------------------------------------------------------------------ fig07
def fig_augmentation():
    d = np.load(DATA)
    Xtr, ytr = d["Xtr"], d["ytr"]
    idx = int(np.where(ytr == 3)[0][0])
    img = torch.from_numpy(Xtr[idx].transpose(2, 0, 1).copy())

    tf = T.Compose([
        T.RandomResizedCrop(112, scale=(0.55, 1.0), ratio=(0.85, 1.18), antialias=True),
        T.RandomHorizontalFlip(),
        T.RandAugment(num_ops=2, magnitude=9),
    ])
    torch.manual_seed(3)
    fig, axes = plt.subplots(2, 6, figsize=(9.2, 3.4))
    axes[0, 0].imshow(img.permute(1, 2, 0).numpy())
    axes[0, 0].set_title("原图 32×32", fontsize=9)
    axes[0, 0].axis("off")
    for j in range(1, 6):
        axes[0, j].imshow(tf(img).permute(1, 2, 0).numpy())
        axes[0, j].set_title(f"增广 #{j}", fontsize=9)
        axes[0, j].axis("off")
    # second row: flip / shift / zoom / erase / mixup
    from torchvision.transforms.v2 import functional as TF
    base = T.Resize((112, 112), antialias=True)(img)
    variants = [
        ("水平翻转", TF.horizontal_flip(base)),
        ("平移 +2px", TF.affine(base, angle=0, translate=[4, 4], scale=1.0, shear=[0, 0])),
        ("缩放 0.85", TF.affine(base, angle=0, translate=[0, 0], scale=0.85, shear=[0, 0])),
        ("旋转 12°", TF.affine(base, angle=12, translate=[0, 0], scale=1.0, shear=[0, 0])),
        ("随机擦除", TF.erase(base, 8, 10, 24, 26, torch.zeros(3, 1, 1))),
    ]
    axes[1, 0].axis("off")
    for j, (nm, v) in enumerate(variants, start=1):
        axes[1, j].imshow(np.clip(v.permute(1, 2, 0).numpy(), 0, 1))
        axes[1, j].set_title(nm, fontsize=9)
        axes[1, j].axis("off")
    fig.suptitle("训练期数据增广示意（单张“猫”样本）", fontsize=11, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig07_augmentation.png"), bbox_inches="tight")
    plt.close()


# ------------------------------------------------------------------ fig09
def _box(ax, x, y, w, h, text, fc, ec="#333333", fs=8.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            weight="bold" if bold else "normal", linespacing=1.45)


def _arrow(ax, p0, p1, color="#555555", ls="-", lw=1.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11,
                                 color=color, lw=lw, linestyle=ls,
                                 shrinkA=2, shrinkB=2))


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # stage labels
    stages = [(0.085, "① 特征提取"), (0.335, "② 线性探针"), (0.585, "③ 集成"),
              (0.835, "④ 转导校准")]
    for x, s in stages:
        ax.text(x, 0.965, s, ha="center", fontsize=10.5, weight="bold", color="#1f3d7a")

    _box(ax, 0.01, 0.60, 0.155, 0.28,
         "32×32 输入\n双三次上采样\n→112×112", "#e8f0fb")
    _box(ax, 0.01, 0.16, 0.155, 0.36,
         "6 视图 TTA\n原图/翻转/\n±2px 平移\n特征 L2 平均", "#e8f0fb")

    backbones = ["ResNet-18", "ResNet-34", "ResNet-50", "EfficientNet-B0",
                 "MobileNetV3-L", "DenseNet-121", "ConvNeXt-T"]
    ys = np.linspace(0.74, 0.20, len(backbones))
    for nm, y in zip(backbones, ys):
        _box(ax, 0.205, y - 0.035, 0.135, 0.07, nm, "#dcecdc", fs=7.6)

    for y in ys:
        _arrow(ax, (0.165, 0.74), (0.205, y))
    _arrow(ax, (0.165, 0.34), (0.205, 0.34), ls="--", color="#888888")

    for y in ys:
        _box(ax, 0.385, y - 0.035, 0.125, 0.07, "加权逻辑回归\n(CV 选 C)", "#fdf0d5", fs=7.2)
        _arrow(ax, (0.340, y), (0.385, y))
    _box(ax, 0.385, 0.095, 0.125, 0.09,
         "类别权重\n$w_c\\propto 1/n_c$", "#fdf0d5", fs=7.4)

    _box(ax, 0.555, 0.42, 0.115, 0.32,
         "贪心前向\n后融合\n(softmax\n概率平均)", "#efe2f6", fs=7.8)
    for y in ys[::2]:
        _arrow(ax, (0.510, y), (0.555, 0.58))
    _arrow(ax, (0.510, 0.20), (0.555, 0.46), ls="--", color="#888888")

    _box(ax, 0.715, 0.60, 0.125, 0.22,
         "类平衡伪标签\n自训练 ×2 轮", "#fbe2e2", fs=7.8)
    _box(ax, 0.715, 0.28, 0.125, 0.22,
         "Sinkhorn\n先验匹配", "#fbe2e2", fs=7.8)
    _box(ax, 0.715, 0.05, 0.125, 0.16,
         "容量约束\n匈牙利分配", "#f6f6f6", fs=7.2)
    _arrow(ax, (0.670, 0.58), (0.715, 0.71))
    _arrow(ax, (0.778, 0.60), (0.778, 0.50))
    _arrow(ax, (0.778, 0.28), (0.778, 0.21), ls="--", color="#888888")

    _box(ax, 0.875, 0.40, 0.113, 0.20,
         "submission\n.csv\n378 行", "#d8ecd8", fs=8.4, bold=True)
    _arrow(ax, (0.840, 0.50), (0.875, 0.50))
    _arrow(ax, (0.840, 0.13), (0.875, 0.40), ls="--", color="#888888")

    ax.text(0.5, 0.012,
            "虚线表示可选的离线消融分支；实线为最终提交所采用的流水线。",
            ha="center", fontsize=8, color="#666666")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig09_pipeline.png"), bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    fig_macro_f1_sensitivity()
    print("fig06 ok", flush=True)
    fig_augmentation()
    print("fig07 ok", flush=True)
    fig_pipeline()
    print("fig09 ok", flush=True)
