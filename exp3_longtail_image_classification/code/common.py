"""Shared utilities: data, CV protocol, metrics, plotting helpers."""
import os

import numpy as np
import pandas as pd

OUT = r"D:\deepseek harness_workplace\cifar_longtail"
FIG = os.path.join(OUT, "figs")
CLASSES_EN = ["airplane", "automobile", "bird", "cat", "deer",
              "dog", "frog", "horse", "ship", "truck"]
CLASSES_CN = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"]


def load_data():
    d = np.load(os.path.join(OUT, "data.npz"), allow_pickle=True)
    return d["Xtr"], d["ytr"], d["Xte"], d["te_ids"]


def macro_f1(y_true, y_pred, n_classes=10):
    """Macro-F1 identical to the official metric: mean of per-class F1, c=0..9."""
    f1s = []
    for c in range(n_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(f1s)), np.array(f1s)


def confusion(y_true, y_pred, n_classes=10):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def repeated_stratified_folds(y, n_splits=5, n_repeats=5, seed=0):
    """Yield (repeat, fold, train_idx, val_idx) with class-stratified splits.

    Tiny classes (8 samples) make a single split very noisy, so every experiment
    is evaluated over repeated stratified CV and reported as mean +- std.
    """
    from sklearn.model_selection import StratifiedKFold

    out = []
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        for f, (tr, va) in enumerate(skf.split(np.zeros(len(y)), y)):
            out.append((r, f, tr, va))
    return out


def prior_from_counts():
    """Test-set class proportions equal those of the training set (per the brief)."""
    _, ytr, _, _ = load_data()
    c = np.bincount(ytr, minlength=10).astype(np.float64)
    return c / c.sum(), c.astype(int)
