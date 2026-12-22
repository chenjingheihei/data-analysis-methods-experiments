"""Load the long-tailed CIFAR-10 subset, cache as .npz, and dump EDA figures."""
import glob
import hashlib
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = r"D:\student_package"
OUT = r"D:\deepseek harness_workplace\cifar_longtail"
FIG = os.path.join(OUT, "figs")
os.makedirs(FIG, exist_ok=True)

CLASSES_EN = ["airplane", "automobile", "bird", "cat", "deer",
              "dog", "frog", "horse", "ship", "truck"]
CLASSES_CN = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"]

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

train = pd.read_csv(os.path.join(ROOT, "train.csv"))
sub = pd.read_csv(os.path.join(ROOT, "sample_submission.csv"))


def load(ids, split):
    X = np.zeros((len(ids), 32, 32, 3), dtype=np.uint8)
    for i, iid in enumerate(ids):
        X[i] = np.asarray(Image.open(os.path.join(ROOT, split, iid + ".png")).convert("RGB"))
    return X


Xtr = load(train["image_id"].values, "train")
ytr = train["label"].values.astype(np.int64)
Xte = load(sub["image_id"].values, "test")

np.savez_compressed(os.path.join(OUT, "data.npz"), Xtr=Xtr, ytr=ytr, Xte=Xte,
                    te_ids=sub["image_id"].values)

counts = np.bincount(ytr, minlength=10)

# ---------------- duplicate check ----------------
h_tr = {hashlib.md5(x.tobytes()).hexdigest() for x in Xtr}
h_te = [hashlib.md5(x.tobytes()).hexdigest() for x in Xte]
overlap = len(h_tr & set(h_te))
# intra-train duplicates
uniq = len({hashlib.md5(x.tobytes()).hexdigest() for x in Xtr})

# ---------------- pixel statistics ----------------
stats = {}
for c in range(10):
    Xc = Xtr[ytr == c].astype(np.float32)
    stats[c] = {
        "n": int(counts[c]),
        "mean_rgb": Xc.mean(axis=(0, 1, 2)).round(2).tolist(),
        "std_rgb": Xc.std(axis=(0, 1, 2)).round(2).tolist(),
        "gray_mean": float(Xc.mean()),
    }

# global intensity histogram per split
gtr = Xtr.astype(np.float32).mean(axis=3).ravel()
gte = Xte.astype(np.float32).mean(axis=3).ravel()


def js_div(p, q, bins=64):
    hp, _ = np.histogram(p, bins=bins, range=(0, 256), density=True)
    hq, _ = np.histogram(q, bins=bins, range=(0, 256), density=True)
    hp = hp / (hp.sum() + 1e-12)
    hq = hq / (hq.sum() + 1e-12)
    m = 0.5 * (hp + hq)

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / (b[mask] + 1e-12))))

    return 0.5 * kl(hp, m) + 0.5 * kl(hq, m)


js_val = js_div(gtr, gte)

# ---------------- figure 1: class distribution ----------------
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.35, 1]})
colors = plt.cm.viridis(np.linspace(0.15, 0.85, 10))
bars = axes[0].bar(range(10), counts, color=colors, edgecolor="black", linewidth=0.5)
axes[0].set_xticks(range(10))
axes[0].set_xticklabels([f"{i}\n{CLASSES_CN[i]}" for i in range(10)], fontsize=8.5)
axes[0].set_ylabel("样本数")
axes[0].set_ylim(0, 112)
axes[0].axhline(counts.mean(), color="crimson", ls="--", lw=1, label=f"均值 {counts.mean():.1f}")
for b, c in zip(bars, counts):
    axes[0].text(b.get_x() + b.get_width() / 2, c + 2, str(c), ha="center", fontsize=8.5)
axes[0].set_title("训练集各类别样本数（共 378 张，最大/最小 = %.1f）" % (counts.max() / counts.min()))
axes[0].legend(fontsize=8)

s = np.sort(counts)[::-1]
axes[1].plot(range(1, 11), s, "o-", color="#1f77b4", ms=5)
axes[1].fill_between(range(1, 11), s, color="#1f77b4", alpha=0.18)
axes[1].set_yscale("log")
axes[1].set_xlabel("类别排序（按样本数降序）")
axes[1].set_ylabel("样本数（对数）")
axes[1].set_title("长尾分布：头类 100 张 vs 尾类 8 张")
axes[1].grid(alpha=0.3, which="both")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig01_distribution.png"), bbox_inches="tight")
plt.close()

# ---------------- figure 2: sample grid ----------------
fig, axes = plt.subplots(10, 6, figsize=(7.6, 12.4))
for c in range(10):
    idx = np.where(ytr == c)[0]
    pick = idx[np.linspace(0, len(idx) - 1, 6).astype(int)]
    for j, k in enumerate(pick):
        ax = axes[c, j]
        ax.imshow(Xtr[k])
        ax.set_xticks([])
        ax.set_yticks([])
        if j == 0:
            ax.set_ylabel(f"{CLASSES_CN[c]}\n({counts[c]})", fontsize=10)
    for j in range(6):
        for sp in axes[c, j].spines.values():
            sp.set_visible(False)
fig.suptitle("训练集各类别样例（32×32 RGB，括号内为样本数）", fontsize=13, y=0.995)
plt.tight_layout(rect=[0, 0, 1, 0.985])
plt.savefig(os.path.join(FIG, "fig02_samples.png"), bbox_inches="tight")
plt.close()

# ---------------- figure 3: class prototypes (mean image) and dispersion ----------------
proto = np.stack([Xtr[ytr == c].astype(np.float32).mean(0) for c in range(10)])
disp = np.stack([Xtr[ytr == c].astype(np.float32).std(0).mean(-1) for c in range(10)])

fig, axes = plt.subplots(2, 10, figsize=(11.2, 3.0))
for c in range(10):
    axes[0, c].imshow(proto[c].round().astype(np.uint8))
    axes[1, c].imshow(disp[c], cmap="magma")
    for r in range(2):
        axes[r, c].set_xticks([])
        axes[r, c].set_yticks([])
        for sp in axes[r, c].spines.values():
            sp.set_visible(False)
    axes[1, c].set_xlabel(CLASSES_CN[c], fontsize=9)
axes[0, 0].set_ylabel("类均值图\n(prototype)", fontsize=9)
axes[1, 0].set_ylabel("类内标准差图", fontsize=9)
fig.suptitle("类别原型与类内离散度：原型退化为灰绿色团块，像素空间判别力弱",
             fontsize=10.5, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig03_prototype.png"), bbox_inches="tight")
plt.close()

# ---------------- figure 3b: long-tail profile fit ----------------
k = np.arange(10)
fit = 100 * 0.75 ** k
order = np.argsort(-counts)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.3))
axes[0].bar(k, counts[order], color="#4c72b0", alpha=0.8, label="实际样本数")
axes[0].plot(k, fit, "o--", color="crimson", ms=6,
             label=r"拟合 $n_k=\mathrm{round}(100\times0.75^{k})$")
axes[0].set_xticks(k)
axes[0].set_xticklabels([f"#{i+1}\n{CLASSES_CN[order[i]]}" for i in k], fontsize=7.8)
axes[0].set_ylabel("样本数")
axes[0].set_title("按样本数排序后：严格服从 ρ = 0.75 的指数衰减（最大/最小 = 12.5）")
axes[0].legend(fontsize=8, loc="upper right")

s = np.sort(counts)[::-1]
axes[1].semilogy(k + 1, s, "o-", color="#1f77b4", ms=5, label="实际样本数")
axes[1].semilogy(k + 1, fit, "s--", color="crimson", ms=4, label=r"$100\times0.75^{k}$")
axes[1].set_xlabel("类别排序（样本数降序）")
axes[1].set_ylabel("样本数（对数刻度）")
axes[1].set_title("对数坐标下为直线 → 指数型长尾")
axes[1].grid(alpha=0.3, which="both")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig05_longtail_fit.png"), bbox_inches="tight")
plt.close()

# ---------------- figure 4: intensity hist train vs test ----------------
fig, ax = plt.subplots(figsize=(5.6, 3.2))
ax.hist(gtr, bins=64, range=(0, 256), density=True, alpha=0.6, label="训练集", color="#1f77b4")
ax.hist(gte, bins=64, range=(0, 256), density=True, alpha=0.55, label="测试集", color="#ff7f0e")
ax.set_xlabel("灰度值")
ax.set_ylabel("概率密度")
ax.set_title(f"训练/测试亮度分布对比（JS 散度 = {js_val:.4f}）")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig04_hist.png"), bbox_inches="tight")
plt.close()

summary = {
    "n_train": int(len(Xtr)),
    "n_test": int(len(Xte)),
    "counts": counts.tolist(),
    "imbalance_ratio": float(counts.max() / counts.min()),
    "imbalance_std": float(counts.std()),
    "gini": float(1 - np.sum((np.sort(counts) / counts.sum()) ** 2) * 10 / 9),
    "dup_overlap_train_test": int(overlap),
    "train_unique": int(uniq),
    "js_divergence": float(js_val),
    "train_gray_mean": float(gtr.mean()),
    "test_gray_mean": float(gte.mean()),
    "train_gray_std": float(gtr.std()),
    "test_gray_std": float(gte.std()),
    "per_class": {str(k): v for k, v in stats.items()},
    "effective_number": float(sum((1 - 0.9999 ** c) / (1 - 0.9999) for c in counts) / 10),
}
with open(os.path.join(OUT, "eda_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print(json.dumps({k: v for k, v in summary.items() if k != "per_class"},
                 ensure_ascii=False, indent=2))
