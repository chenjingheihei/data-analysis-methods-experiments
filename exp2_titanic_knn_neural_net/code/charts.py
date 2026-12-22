# -*- coding: utf-8 -*-
"""用 Pillow 绘制实验报告图表（无 matplotlib 环境下的矢量风格绘图）。

所有图先以 2 倍尺寸绘制，再用 LANCZOS 下采样，得到抗锯齿效果。
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

S = 2
FONT_PATH = next(p for p in [r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\msyh.ttc",
                             r"C:\Windows\Fonts\Deng.ttf"] if os.path.exists(p))

INK = (34, 38, 43)
GRID = (223, 227, 231)
AXIS = (95, 101, 109)
BLUE = (47, 93, 138)
RED = (176, 74, 66)
GREEN = (66, 128, 92)
GOLD = (176, 132, 42)
GRAY = (128, 134, 140)
LIGHTBLUE = (170, 190, 208)


def F(size):
    return ImageFont.truetype(FONT_PATH, int(size * S))


def new_canvas(w, h):
    return Image.new("RGB", (int(w * S), int(h * S)), "white")


def text(draw, xy, s, size=14, color=INK, anchor="la"):
    draw.text((xy[0] * S, xy[1] * S), s, font=F(size), fill=color, anchor=anchor)


def text_v(img, xy, s, size=14, color=INK):
    """竖排（逆时针旋转 90°）文字，用于 y 轴标题。"""
    f = F(size)
    probe = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    b = probe.textbbox((0, 0), s, font=f, anchor="lt")
    w, h = b[2] - b[0], b[3] - b[1]
    tmp = Image.new("RGBA", (int(w) + 6, int(h) + 6), (255, 255, 255, 0))
    ImageDraw.Draw(tmp).text((3 - b[0], 3 - b[1]), s, font=f, fill=color + (255,), anchor="lt")
    tmp = tmp.rotate(90, expand=True)
    x = int(xy[0] * S - tmp.width / 2)
    y = int(xy[1] * S - tmp.height / 2)
    img.paste(tmp, (x, y), tmp)


def tw(draw, s, size=14):
    b = draw.textbbox((0, 0), s, font=F(size))
    return (b[2] - b[0]) / S, (b[3] - b[1]) / S


def dashed_line(draw, p1, p2, color, width=1, dash=6, gap=4):
    x1, y1 = p1
    x2, y2 = p2
    dist = np.hypot(x2 - x1, y2 - y1)
    if dist == 0:
        return
    n = int(dist // (dash + gap)) + 1
    for i in range(n):
        t0 = i * (dash + gap) / dist
        t1 = min(1.0, t0 + dash / dist)
        if t0 >= 1:
            break
        draw.line([(x1 + (x2 - x1) * t0) * S, (y1 + (y2 - y1) * t0) * S,
                   (x1 + (x2 - x1) * t1) * S, (y1 + (y2 - y1) * t1) * S],
                  fill=color, width=int(width * S))


class Panel:
    """坐标系：box=(左, 上, 右, 下)，数据范围 xlim/ylim。"""

    def __init__(self, img, box, xlim, ylim, xticks, yticks, xlabel="", ylabel="",
                 xfmt="{}", yfmt="{:.2f}", grid=True):
        self.img, self.box = img, box
        self.draw = ImageDraw.Draw(img)
        self.x0, self.y0, self.x1, self.y1 = [v * S for v in box]
        self.xlim, self.ylim = xlim, ylim
        self.xticks, self.yticks = xticks, yticks
        self.xfmt, self.yfmt = xfmt, yfmt
        self._frame(grid)
        self._ticks()
        if xlabel:
            text(self.draw, ((box[0] + box[2]) / 2, box[3] + 62), xlabel, 16, INK, "ma")
        if ylabel:
            text_v(img, (max(26, box[0] - 86), (box[1] + box[3]) / 2), ylabel, 16, INK)

    def _frame(self, grid=True):
        d = self.draw
        d.rectangle([self.x0, self.y0, self.x1, self.y1], outline=AXIS,
                    width=max(1, int(1.2 * S)))
        if grid:
            for t in self.yticks:
                dashed_line(d, (self.box[0], self.y(t) / S), (self.box[2], self.y(t) / S),
                            GRID, 0.8, 5, 4)
            for t in self.xticks:
                dashed_line(d, (self.x(t) / S, self.box[1]), (self.x(t) / S, self.box[3]),
                            GRID, 0.8, 5, 4)

    def _ticks(self):
        d = self.draw
        for t in self.yticks:
            y = self.y(t)
            d.line([self.x0 - 5 * S, y, self.x0, y], fill=AXIS, width=max(1, int(1.2 * S)))
            text(d, (self.box[0] - 10, y / S), self.yfmt.format(t), 15, INK, "rm")
        for t in self.xticks:
            x = self.x(t)
            d.line([x, self.y1, x, self.y1 + 5 * S], fill=AXIS, width=max(1, int(1.2 * S)))
            text(d, (x / S, self.box[3] + 8), self.xfmt.format(t), 15, INK, "ma")

    def x(self, v):
        a, b = self.xlim
        return self.x0 + (v - a) / (b - a) * (self.x1 - self.x0)

    def y(self, v):
        a, b = self.ylim
        return self.y1 - (v - a) / (b - a) * (self.y1 - self.y0)

    def p(self, x, y):
        return (self.x(x), self.y(y))

    def line(self, xs, ys, color, width=2):
        pts = [self.p(x, y) for x, y in zip(xs, ys)]
        self.draw.line(pts, fill=color, width=int(width * S), joint="curve")

    def marker(self, x, y, color, r=4):
        cx, cy = self.p(x, y)
        r = r * S
        self.draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill="white", outline=color,
                          width=int(1.6 * S))

    def bar(self, x, y, w, color):
        cx = self.x(x)
        ww = abs(self.x(x + w) - self.x(x))
        self.draw.rectangle([cx - ww / 2, self.y(y), cx + ww / 2, self.y1],
                            fill=color, outline=color)

    def hbar(self, v_from, v_to, yc, h, color):
        top, bot = self.y(yc + h / 2), self.y(yc - h / 2)
        self.draw.rectangle([self.x(v_from), top, self.x(v_to), bot], fill=color,
                            outline=color)

    def hline(self, y, color, width=1.2, dash=(6, 4)):
        dashed_line(self.draw, (self.box[0], self.y(y) / S), (self.box[2], self.y(y) / S),
                    color, width, dash[0], dash[1])


def legend_row(draw, items, right_x, y, size=12, gap=26):
    size = size * 1.3
    """右上角横排图例，right_x 为右边界。items: [(label, color, kind)]"""
    widths = [tw(draw, it[0], size)[0] + 48 for it in items]
    total = sum(widths) + gap * (len(items) - 1)
    x = right_x - total
    for (label, color, kind), wd in zip(items, widths):
        cy = y
        if kind == "line":
            draw.line([(x + 6) * S, cy * S, (x + 30) * S, cy * S], fill=color,
                      width=int(2 * S))
            draw.ellipse([(x + 15) * S, (cy - 3) * S, (x + 23) * S, (cy + 3) * S],
                         fill="white", outline=color, width=int(1.4 * S))
        elif kind == "dash":
            dashed_line(draw, (x + 6, cy), (x + 30, cy), color, 1.4, 5, 3)
        else:
            draw.rectangle([(x + 8) * S, (cy - 7) * S, (x + 28) * S, (cy + 7) * S], fill=color)
        text(draw, (x + 40, cy), label, size, INK, "lm")
        x += wd + gap


def save(img, name, w, h):
    img = img.resize((int(w * S), int(h * S)), Image.LANCZOS)
    path = os.path.join(FIG, name)
    img.save(path, dpi=(220, 220))
    print("saved", path)
    return path


# ---------------------------------------------------------------------------
# 图 1：不同性别 × 舱位的生存率
# ---------------------------------------------------------------------------
def fig_survival():
    tr = pd.read_csv(os.path.join(OUT, "titanic_clean_train.csv"))
    w, h = 1000, 600
    img = new_canvas(w, h)
    d = ImageDraw.Draw(img)
    groups = [(1, "female"), (1, "male"), (2, "female"), (2, "male"), (3, "female"), (3, "male")]
    labels = ["1 等·女", "1 等·男", "2 等·女", "2 等·男", "3 等·女", "3 等·男"]
    vals, ns = [], []
    for pc, sx in groups:
        sub = tr[(tr.Pclass == pc) & (tr.Sex == sx)]
        vals.append(float(sub.Survived.mean()) if len(sub) else 0.0)
        ns.append(len(sub))
    pan = Panel(img, (118, 66, w - 34, h - 132), (0, 6), (0, 1.0),
                xticks=[], yticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
                ylabel="生存率")
    for i, (v, n) in enumerate(zip(vals, ns)):
        pan.bar(i + 0.5, v, 0.62, BLUE if i % 2 == 0 else GOLD)
        cx = pan.x(i + 0.5) / S
        text(d, (cx, pan.y(v) / S - 7), f"{v:.0%}", 11.5, INK, "mb")
        text(d, (cx, h - 116), f"n={n}", 10.5, GRAY, "ma")
        text(d, (cx, h - 96), labels[i], 12, INK, "ma")
    text(d, (32, h - 50), "注：蓝色为女性、金色为男性；柱下 n 为该组训练样本数。", 10.5, GRAY, "la")
    text(d, (32, 20), "训练集：性别 × 舱位的生存率（n = 445）", 14.5, INK, "la")
    return save(img, "fig1_survival.png", w, h)


# ---------------------------------------------------------------------------
# 图 2：特征消融
# ---------------------------------------------------------------------------
CN = {"Age": "年龄", "Fare_log": "票价(对数)", "FarePerPerson_log": "人均票价",
      "FamilySize+IsAlone": "家庭规模", "Sex_male": "性别", "Pclass": "舱位",
      "Embarked": "登船港", "Deck+HasCabin": "甲板/有无舱位"}


def fig_ablation():
    a = json.load(open(os.path.join(OUT, "analysis.json"), encoding="utf-8"))["ablation"]
    rows = a["rows"][::-1]
    w, h = 1000, 560
    img = new_canvas(w, h)
    d = ImageDraw.Draw(img)
    deltas = [r["delta"] for r in rows]
    lo, hi = min(deltas + [0]) - 0.01, max(deltas + [0]) + 0.01
    ticks = [-0.07, -0.05, -0.03, -0.01, 0.01]
    pan = Panel(img, (250, 62, w - 60, h - 96), (lo, hi), (0, len(rows)),
                xticks=ticks, yticks=[], yfmt="{:.2f}", xfmt="{:+.2f}",
                xlabel="Δ 5 折交叉验证准确率（相对使用全部 15 维特征）")
    for i, r in enumerate(rows):
        yc = i + 0.5
        col = RED if r["delta"] < -0.001 else (GREEN if r["delta"] > 0.001 else GRAY)
        pan.hbar(min(0, r["delta"]), max(0, r["delta"]), yc, 0.5, col)
        text(d, (238, pan.y(yc) / S), "去掉 " + CN.get(r["group"], r["group"]), 11.5,
             INK, "rm")
        vx = pan.x(r["delta"]) / S
        if r["delta"] >= 0:
            text(d, (vx + 6, pan.y(yc) / S), f"{r['delta']:+.3f}", 10.5, INK, "lm")
        else:
            text(d, (vx - 6, pan.y(yc) / S), f"{r['delta']:+.3f}", 10.5, INK, "rm")
    pan.hline(0, AXIS, 1.2, (4, 3))
    text(d, (32, 16), f"特征消融：逐组移除后的交叉验证准确率变化（基准 {a['base_cv']:.3f}，k=7，5 折）",
         13, INK, "la")
    return save(img, "fig2_ablation.png", w, h)


# ---------------------------------------------------------------------------
# 图 3：KNN —— 准确率随 k 变化 + 预测耗时
# ---------------------------------------------------------------------------
def fig_knn():
    r = json.load(open(os.path.join(OUT, "knn_results.json"), encoding="utf-8"))
    rows = r["rows"]
    ks = [x["k"] for x in rows]
    test = [x["acc"] for x in rows]
    cv = [x["cv_mean"] for x in rows]
    tm = [x["pred_time"] * 1000 for x in rows]
    w, h = 1080, 520
    img = new_canvas(w, h)
    d = ImageDraw.Draw(img)
    left = Panel(img, (118, 92, 560, h - 96), (min(ks) - 1, max(ks) + 1), (0.74, 0.845),
                 xticks=ks, yticks=[0.74, 0.76, 0.78, 0.80, 0.82, 0.84],
                 xlabel="近邻数 k", ylabel="准确率", xfmt="k={}")
    left.line(ks, test, BLUE, 2)
    left.line(ks, cv, GREEN, 2)
    for k, v in zip(ks, test):
        left.marker(k, v, BLUE)
    for k, v in zip(ks, cv):
        left.marker(k, v, GREEN)
    for k, v in zip(ks, test):
        text(d, (left.x(k) / S, left.y(v) / S - 13), f"{v:.3f}", 10, BLUE, "mb")
    bk = r["best_k"]
    bv = dict(zip(ks, test))[bk]
    text(d, (left.x(bk) / S + 14, left.y(bv) / S + 20), "最优 k", 10, BLUE, "lm")
    right = Panel(img, (700, 92, w - 32, h - 96), (min(ks) - 1, max(ks) + 1), (0, 14),
                  xticks=ks, yticks=[0, 4, 8, 12], yfmt="{:.0f}",
                  xlabel="近邻数 k", ylabel="单次预测耗时 (ms)", xfmt="k={}")
    for k, t in zip(ks, tm):
        right.bar(k, t, 0.6, LIGHTBLUE)
        text(d, (right.x(k) / S, right.y(t) / S - 7), f"{t:.1f}", 10, INK, "mb")
    text(d, (32, 18), "KNN：准确率随 k 的变化（左）与 446 条测试样本单次预测耗时（右）", 13, INK, "la")
    legend_row(d, [("test 准确率", BLUE, "line"), ("train 5 折 CV 均值", GREEN, "line")],
               w - 40, 58, 11)
    return save(img, "fig3_knn.png", w, h)


# ---------------------------------------------------------------------------
# 图 4：四组学习率的训练损失曲线
# ---------------------------------------------------------------------------
def fig_loss():
    a = json.load(open(os.path.join(OUT, "ann_results.json"), encoding="utf-8"))
    curves = a["curves"]
    lrs = ["0.1", "0.01", "0.001", "0.0001"]
    cols = [RED, BLUE, GREEN, GOLD]
    w, h = 1020, 540
    img = new_canvas(w, h)
    d = ImageDraw.Draw(img)
    pan = Panel(img, (118, 92, w - 120, h - 104), (1, 300), (0.2, 0.78),
                xticks=[1, 50, 100, 150, 200, 250, 300],
                yticks=[0.2, 0.3, 0.4, 0.5, 0.6, 0.7], yfmt="{:.1f}",
                xlabel="训练轮次 epoch（每轮 14 个 mini-batch，batch size = 32）",
                ylabel="训练集 BCE 损失")
    pan.hline(np.log(2), GRAY, 1.2, (5, 4))
    text(d, (pan.x(246) / S, pan.y(0.655) / S), "随机猜测 ln2 ≈ 0.693", 9.5, GRAY, "lb")
    for lr, col in zip(lrs, cols):
        ys = curves[lr]["loss"]
        pan.line(list(range(1, len(ys) + 1)), ys, col, 1.8)
    for lr, col in zip(lrs, cols):
        y_end = curves[lr]["loss"][-1]
        text(d, (pan.x(300) / S + 6, pan.y(y_end) / S), f"{lr}", 9.5, col, "lm")
    text(d, (w - 112, 58), "末值", 8.5, GRAY, "rm")
    text(d, (32, 18), "四组学习率的训练损失曲线（其余设置相同、同一随机种子）", 13, INK, "la")
    legend_row(d, [(f"lr = {lr}", c, "line") for lr, c in zip(lrs, cols)], w - 40, 58, 10.5)
    return save(img, "fig4_loss.png", w, h)


# ---------------------------------------------------------------------------
# 图 5：四组学习率的训练/测试准确率
# ---------------------------------------------------------------------------
def fig_lr_acc():
    a = json.load(open(os.path.join(OUT, "ann_results.json"), encoding="utf-8"))
    rows = a["rows"]
    w, h = 980, 480
    img = new_canvas(w, h)
    d = ImageDraw.Draw(img)
    pan = Panel(img, (118, 92, w - 34, h - 108), (0, 4), (0, 1.0),
                xticks=[], yticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0], yfmt="{:.1f}",
                ylabel="准确率")
    for i, r in enumerate(rows):
        xc = i + 0.5
        for off, val, col in ((-0.15, r["train_acc"], LIGHTBLUE), (0.15, r["acc"], BLUE)):
            pan.bar(xc + off, val, 0.27, col)
            text(d, (pan.x(xc + off) / S, pan.y(val) / S - 6), f"{val:.3f}", 9.5, INK, "mb")
        text(d, (pan.x(xc) / S, h - 92), f"lr = {r['lr']}", 11, INK, "ma")
    pan.hline(0.616, RED, 1.2, (5, 4))
    text(d, (pan.x(3.94) / S, pan.y(0.602) / S), "全预测为 0 的基线 0.616", 9.5, RED, "rt")
    text(d, (32, 18), "不同学习率的训练集与测试集准确率（300 epoch 后）", 13, INK, "la")
    legend_row(d, [("训练集准确率", LIGHTBLUE, "bar"), ("测试集准确率", BLUE, "bar")],
               w - 40, 58, 10.5)
    return save(img, "fig5_lr_acc.png", w, h)


# ---------------------------------------------------------------------------
# 图 6：ROC 曲线
# ---------------------------------------------------------------------------
def fig_roc():
    r = json.load(open(os.path.join(OUT, "roc.json"), encoding="utf-8"))
    a = json.load(open(os.path.join(OUT, "analysis.json"), encoding="utf-8"))["compare"]
    w, h = 600, 580
    img = new_canvas(w, h)
    d = ImageDraw.Draw(img)
    pan = Panel(img, (118, 66, w - 40, h - 96), (0, 1), (0, 1),
                xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0], yticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
                xlabel="假正率 FPR", ylabel="真正率 TPR", xfmt="{:.1f}", yfmt="{:.1f}")
    dashed_line(d, (pan.box[0], pan.box[3]), (pan.box[2], pan.box[1]), GRID, 1.2, 6, 4)
    pan.line(r["knn"]["fpr"], r["knn"]["tpr"], BLUE, 2.2)
    pan.line(r["ann"]["fpr"], r["ann"]["tpr"], RED, 2.2)
    text(d, (32, 18), "测试集 ROC 曲线", 13.5, INK, "la")
    items = [(f"KNN k={r['knn']['k']}  AUC={a['knn']['auc']:.3f}", BLUE, "line"),
             (f"ANN lr={r['ann']['lr']}  AUC={a['ann']['auc']:.3f}", RED, "line")]
    yy = h - 150
    for label, color, kind in items:
        d.line([(pan.box[0] + 20) * S, yy * S, (pan.box[0] + 44) * S, yy * S], fill=color,
               width=int(2 * S))
        text(d, (pan.box[0] + 52, yy), label, 10.5, INK, "lm")
        yy += 24
    return save(img, "fig6_roc.png", w, h)


# ---------------------------------------------------------------------------
# 图 7：两种最优模型的混淆矩阵
# ---------------------------------------------------------------------------
def fig_confusion():
    a = json.load(open(os.path.join(OUT, "analysis.json"), encoding="utf-8"))["compare"]
    w, h = 900, 392
    img = new_canvas(w, h)
    d = ImageDraw.Draw(img)
    text(d, (32, 16), "测试集混淆矩阵（左：KNN k=7；右：ANN lr=0.01）", 13, INK, "la")
    for idx, key in enumerate(("knn", "ann")):
        m = a[key]
        mat = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], dtype=float)
        ox, oy, cell = 100 + idx * 430, 96, 118
        title = (f"KNN k=7    acc={m['acc']:.3f}" if key == "knn"
                 else f"ANN lr=0.01    acc={m['acc']:.3f}")
        text(d, (ox + cell, oy - 26), title, 11.5, INK, "ma")
        for i in range(2):
            for j in range(2):
                v = mat[i, j]
                t = v / mat.max()
                col = tuple(int(255 - (255 - c) * (0.15 + 0.85 * t)) for c in BLUE)
                x0, y0 = ox + j * cell, oy + i * cell
                d.rectangle([x0 * S, y0 * S, (x0 + cell) * S, (y0 + cell) * S],
                            fill=col, outline="white", width=int(2 * S))
                fg = "white" if t > 0.45 else INK
                text(d, (x0 + cell / 2, y0 + cell / 2 - 8), f"{int(v)}", 22, fg, "mm")
                text(d, (x0 + cell / 2, y0 + cell / 2 + 20), f"{v / mat.sum():.1%}", 10, fg, "mm")
        for j, lab in enumerate(["预测 0", "预测 1"]):
            text(d, (ox + j * cell + cell / 2, oy + 2 * cell + 12), lab, 11, INK, "ma")
        for i, lab in enumerate(["实际 0", "实际 1"]):
            text(d, (ox - 12, oy + i * cell + cell / 2), lab, 11, INK, "rm")
    return save(img, "fig7_confusion.png", w, h)


if __name__ == "__main__":
    fig_survival()
    fig_ablation()
    fig_knn()
    fig_loss()
    fig_lr_acc()
    fig_roc()
    fig_confusion()
