"""Post-hoc figures: t-SNE, per-class F1 comparison, confusion matrix, error gallery."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = r"D:\deepseek harness_workplace\cifar_longtail"
FIG = os.path.join(ROOT, "figs")
CN = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"]
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 160


def load(name, default=None):
    p = os.path.join(ROOT, "out", name)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return default if default is not None else {}


def fig_tsne():
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    d = np.load(os.path.join(ROOT, "data.npz"), allow_pickle=True)
    Xtr, ytr, Xte = d["Xtr"], d["ytr"], d["Xte"]
    ntr = len(Xtr)
    pix = np.vstack([Xtr.reshape(ntr, -1), Xte.reshape(len(Xte), -1)]).astype(np.float32) / 255.
    f = np.load(os.path.join(ROOT, "cache", "densenet121_112.npz"))
    feat = np.vstack([f["Ftr"], f["Fte"]])

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.0))
    for ax, M, title in zip(axes, [pix, feat],
                            ["像素空间（PCA-50 → t-SNE）", "DenseNet-121 迁移特征（t-SNE）"]):
        Z = PCA(n_components=50, random_state=0).fit_transform(M)
        T = TSNE(n_components=2, perplexity=28, init="pca", random_state=0,
                 learning_rate="auto").fit_transform(Z)
        cmap = plt.cm.tab10
        for c in range(10):
            m_tr = ytr == c
            ax.scatter(T[:ntr][m_tr, 0], T[:ntr][m_tr, 1], s=26, color=cmap(c),
                       edgecolor="white", linewidth=0.4, label=CN[c] if ax is axes[0] else None)
            ax.scatter(T[ntr:][m_tr, 0], T[ntr:][m_tr, 1], s=26, color=cmap(c),
                       marker="^", alpha=0.55, linewidth=0)
        ax.set_title(title, fontsize=10.5)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].legend(fontsize=6.6, ncol=2, loc="lower left", framealpha=0.85,
                   title="圆点=训练集\n三角=测试集", title_fontsize=6.4)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig08_tsne.png"), bbox_inches="tight")
    plt.close()


def fig_perclass():
    base = load("baseline_classic.json", [])
    best_base = max(base, key=lambda r: r["mean"]) if base else None
    f = np.load(os.path.join(ROOT, "cache", "densenet121_112.npz"))
    fin = load("results_final.json", {})
    pc_final = fin.get("final", {}).get("per_class_f1", [0] * 10)

    from common import macro_f1
    # per-class F1 of the densenet probe on OOF
    oof = np.load(os.path.join(ROOT, "oof", "densenet121_112.npz"))
    _, pc_den = macro_f1(oof["y"], oof["P"].argmax(1))

    x = np.arange(10)
    w = 0.27
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.bar(x - w, best_base["per_class_mean"], w, label=f"从零学习最优（{best_base['name']}）",
           color="#b0b7c3", edgecolor="white")
    ax.bar(x, pc_den, w, label="单骨干迁移（DenseNet-121）", color="#6f9fd8",
           edgecolor="white")
    ax.bar(x + w, pc_final, w, label="最终方案（融合）", color="#2e7d32", edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{CN[i]}\n(n={[56,100,42,10,24,13,18,8,75,32][i]})" for i in x],
                       fontsize=8)
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1.0)
    ax.axhline(0, color="black", lw=0.6)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("逐类 F1 对比：从零学习在“猫”“马”上完全失效，迁移与融合逐步修复", fontsize=10.5)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig10_perclass.png"), bbox_inches="tight")
    plt.close()


def fig_confusion():
    fin = load("results_final.json", {})
    cm = np.array(fin.get("final", {}).get("confusion", np.zeros((10, 10))))
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    cmap = LinearSegmentedColormap.from_list("x", ["#ffffff", "#a8c6e8", "#1f3d7a"])
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    im = ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(CN, fontsize=8.5, rotation=35)
    ax.set_yticklabels(CN, fontsize=8.5)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    for i in range(10):
        for j in range(10):
            if cm[i, j] > 0:
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, j] > 0.55 else "#333333")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("最终模型混淆矩阵（行归一化）", fontsize=10.5)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig11_confusion.png"), bbox_inches="tight")
    plt.close()


def fig_errors(n=12):
    d = np.load(os.path.join(ROOT, "data.npz"), allow_pickle=True)
    Xtr = d["Xtr"]
    fp = np.load(os.path.join(ROOT, "out", "final_probs.npz"))
    Pf, y = fp["Pf"], fp["y"]
    pred = Pf.argmax(1)
    wrong = np.where(pred != y)[0]
    conf = Pf.max(1)
    wrong = wrong[np.argsort(-conf[wrong])][:n]
    fig, axes = plt.subplots(2, n, figsize=(7.8, 2.55))
    for j, i in enumerate(wrong):
        axes[0, j].imshow(Xtr[i], interpolation="nearest")
        axes[1, j].imshow(Xtr[i], interpolation="nearest")
        axes[0, j].set_title(f"{CN[y[i]]}", fontsize=7.5, color="#1f7a1f", pad=1.5)
        axes[1, j].set_title(f"{CN[pred[i]]}\n{conf[i]:.2f}", fontsize=7.5,
                             color="#b03030", pad=1.5)
        for ax in (axes[0, j], axes[1, j]):
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
    plt.subplots_adjust(hspace=0.42, wspace=0.06, top=0.80, bottom=0.02)
    plt.savefig(os.path.join(FIG, "fig13_errors.png"), bbox_inches="tight")
    plt.close()


def fig_waterfall():
    fin = load("results_final.json", {})
    pb = fin.get("protocol_B_5folds", {})
    singles = pb.get("singles", [])
    if not singles:
        return
    probe = [s for s in singles if s["key"] != "finetune_e96"]
    ft = [s for s in singles if s["key"] == "finetune_e96"]
    s0 = max(p["mean"] for p in probe) if probe else 0.54
    s_ft = ft[0]["mean"] if ft else None
    s1 = fin.get("final", {}).get("oof_macro_f1_5f")

    labels = ["从零基线", "单骨干迁移", "多骨干融合"]
    vals = [0.2764, s0, s1]
    if s_ft:
        labels.append("端到端微调")
        vals.append(s_ft)
    fin_ = fin.get("final", {}).get("oof_macro_f1")
    labels.append("最终提交\n(全集汇总)")
    vals.append(fin_)
    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    bars = ax.bar(range(len(vals)), vals, color=["#9aa4b1", "#6f9fd8", "#4a7fb5",
                                                 "#c9a227", "#2e7d32"][:len(vals)],
                  edgecolor="white")
    for b, v in zip(bars, vals):
        if v is None:
            continue
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0, max(v for v in vals if v) * 1.22)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("性能提升的来源分解（同一 5 折协议）", fontsize=10.5)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig12_waterfall.png"), bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ROOT)
    for fn in (fig_tsne, fig_perclass, fig_confusion, fig_errors, fig_waterfall):
        try:
            fn()
            print(f"{fn.__name__} ok", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"{fn.__name__} FAILED: {e}", flush=True)
