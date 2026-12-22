"""Classical baselines on hand-crafted features (no pretraining).

Purpose: establish the lower bound of "learning from 378 raw samples only",
which motivates the transfer-learning approach in the report (Sec. 5.1).
"""
import json
import os
import sys

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

sys.path.insert(0, os.path.dirname(__file__))
from common import load_data, macro_f1, repeated_stratified_folds  # noqa: E402

OUT = r"D:\deepseek harness_workplace\cifar_longtail"


# ---------------------------------------------------------------- features
def feat_raw(X):
    return X.reshape(len(X), -1).astype(np.float32) / 255.0


def feat_hog(X):
    from skimage.color import rgb2gray
    from skimage.feature import hog

    feats = []
    for x in X:
        g = rgb2gray(x.astype(np.float32) / 255.0)
        feats.append(hog(g, orientations=9, pixels_per_cell=(8, 8),
                         cells_per_block=(2, 2), feature_vector=True))
    return np.asarray(feats, dtype=np.float32)


def feat_colorhist(X):
    from skimage.color import rgb2hsv

    feats = []
    for x in X:
        f = x.reshape(-1, 3).astype(np.float32) / 255.0
        hsv = rgb2hsv(x.astype(np.float32) / 255.0).reshape(-1, 3)
        parts = []
        for ch in range(3):
            parts.append(np.histogram(f[:, ch], bins=16, range=(0, 1), density=True)[0])
        for ch in range(3):
            parts.append(np.histogram(hsv[:, ch], bins=12, range=(0, 1), density=True)[0])
        feats.append(np.concatenate(parts))
    return np.asarray(feats, dtype=np.float32)


def feat_all(X):
    return np.hstack([feat_raw(X), feat_hog(X), feat_colorhist(X)])


# ---------------------------------------------------------------- experiment
def run(name, feat_fn, clf_fn, X, y, folds):
    F = np.nan_to_num(feat_fn(X))
    scores, per_class = [], []
    for r, f, tr, va in folds:
        clf = clf_fn()
        clf.fit(F[tr], y[tr])
        p = clf.predict(F[va])
        m, pc = macro_f1(y[va], p)
        scores.append(m)
        per_class.append(pc)
    scores = np.array(scores)
    print(f"{name:40s} macro-F1 = {scores.mean():.4f} +- {scores.std():.4f} "
          f"(min {scores.min():.3f}, max {scores.max():.3f})", flush=True)
    return {"name": name, "mean": float(scores.mean()), "std": float(scores.std()),
            "min": float(scores.min()), "max": float(scores.max()),
            "per_class_mean": np.mean(per_class, axis=0).round(4).tolist()}


def lr(C=1.0, pca=None):
    steps = []
    if pca:
        steps.append(PCA(n_components=pca, whiten=True, random_state=0))
    steps += [StandardScaler(),
              LogisticRegression(max_iter=800, C=C, tol=1e-3,
                                 class_weight="balanced", n_jobs=1)]
    return make_pipeline(*steps)


def main():
    X, y, _, _ = load_data()
    folds = repeated_stratified_folds(y, n_splits=5, n_repeats=2, seed=0)

    res = []
    res.append(run("Raw pixels (3072-d) + LR", feat_raw, lambda: lr(1.0), X, y, folds))
    res.append(run("Raw pixels + PCA128 + LR", feat_raw, lambda: lr(1.0, 128), X, y, folds))
    res.append(run("HOG (324-d) + LR", feat_hog, lambda: lr(1.0), X, y, folds))
    res.append(run("HOG + RBF-SVM (balanced)", feat_hog,
                   lambda: make_pipeline(StandardScaler(),
                                         SVC(C=10, gamma="scale", kernel="rbf",
                                             class_weight="balanced")), X, y, folds))
    res.append(run("ColorHist (132-d) + LR", feat_colorhist, lambda: lr(1.0), X, y, folds))
    res.append(run("Raw+HOG+ColorHist + RBF-SVM", feat_all,
                   lambda: make_pipeline(StandardScaler(),
                                         SVC(C=10, gamma="scale", kernel="rbf",
                                             class_weight="balanced")), X, y, folds))
    res.append(run("Raw+HOG+ColorHist + LinearSVC", feat_all,
                   lambda: make_pipeline(StandardScaler(),
                                         LinearSVC(C=0.01, class_weight="balanced",
                                                   max_iter=5000)), X, y, folds))

    with open(os.path.join(OUT, "out", "baseline_classic.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
