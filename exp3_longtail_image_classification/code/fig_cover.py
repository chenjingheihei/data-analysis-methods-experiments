"""Compact cover artwork for the report."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = r"D:\deepseek harness_workplace\cifar_longtail"
FIG = os.path.join(ROOT, "figs")
CN = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"]
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

d = np.load(os.path.join(ROOT, "data.npz"), allow_pickle=True)
Xtr, ytr = d["Xtr"], d["ytr"]
counts = np.bincount(ytr, minlength=10)

fig, axes = plt.subplots(2, 5, figsize=(9.0, 3.9))
for c in range(10):
    ax = axes[c // 5, c % 5]
    idx = np.where(ytr == c)[0]
    pick = idx[len(idx) // 2]
    ax.imshow(Xtr[pick], interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#cccccc")
        sp.set_linewidth(0.8)
    ax.set_title(f"{CN[c]}  n={counts[c]}", fontsize=9, pad=3)
fig.text(0.5, -0.03, "10 类 · 378 张训练图 · 32×32 RGB · 不平衡比 12.5",
         ha="center", fontsize=9, color="#555555")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig00_cover.png"), bbox_inches="tight", dpi=200)
plt.close()
print("cover ok")
