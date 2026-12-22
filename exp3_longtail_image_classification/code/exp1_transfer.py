"""Experiment 1: single-backbone transfer features x classifier grid.

Produces the model-selection table used in the report (Sec. 5.2).
"""
import glob
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

sys.path.insert(0, os.path.dirname(__file__))
from common import load_data, macro_f1, repeated_stratified_folds  # noqa: E402
from models import CosineCentroid, SkClassifier, logit_adjust, sinkhorn_balance  # noqa: E402

OUT = r"D:\deepseek harness_workplace\cifar_longtail"
CACHE = os.path.join(OUT, "cache")


def load_feats(key):
    p = os.path.join(CACHE, key + ".npz")
    d = np.load(p)
    return d["Ftr"], d["Fte"]


def evaluate(Ftr, y, folds, make_clf, prior=None, tau=0.0, sink=False,
             return_probs=False):
    """Evaluate a classifier factory over repeated stratified folds."""
    scores, f1s = [], []
    for r, f, tr, va in folds:
        clf = make_clf().fit(Ftr[tr], y[tr])
        z = clf.decision_function(Ftr[va])
        p = _softmax(z)
        if tau:
            p = logit_adjust(p, prior if prior is not None else _prior(y[tr]), tau)
        if sink:
            pr = np.bincount(y[tr], minlength=10).astype(float)
            pr /= pr.sum()
            p = sinkhorn_balance(p, pr)
        pred = p.argmax(1)
        m, pc = macro_f1(y[va], pred)
        scores.append(m)
        f1s.append(pc)
    scores = np.array(scores)
    res = {"mean": float(scores.mean()), "std": float(scores.std()),
           "min": float(scores.min()),
           "per_class": np.mean(f1s, 0).round(3).tolist()}
    if return_probs:
        res["scores"] = scores
    return res


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def _prior(y):
    c = np.bincount(y, minlength=10).astype(float)
    return c / c.sum()


CLASSIFIERS = {
    "LR-C1-balanced": lambda: SkClassifier(
        lambda: make_pipeline(LogisticRegression(max_iter=2000, C=1.0,
                                                 class_weight="balanced"))),
    "LR-C10-balanced": lambda: SkClassifier(
        lambda: make_pipeline(LogisticRegression(max_iter=2000, C=10.0,
                                                 class_weight="balanced"))),
    "LinearSVC-C1": lambda: SkClassifier(
        lambda: make_pipeline(LinearSVC(C=1.0, class_weight="balanced",
                                        max_iter=20000))),
    "SVM-RBF-C10": lambda: SkClassifier(
        lambda: make_pipeline(SVC(C=10.0, gamma="scale", class_weight="balanced",
                                  probability=False))),
    "NCC-cosine": lambda: CosineCentroid(shrink=0.0),
    "NCC-cosine-shrink": lambda: CosineCentroid(shrink=0.3),
}


def main():
    Xtr, y, Xte, te_ids = load_data()
    folds = repeated_stratified_folds(y, n_splits=5, n_repeats=5, seed=0)
    prior = _prior(y)

    keys = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(CACHE, "*.npz")))
    rows = []
    for key in keys:
        Ftr, Fte = load_feats(key)
        for cname, mk in CLASSIFIERS.items():
            r = evaluate(Ftr, y, folds, mk)
            rows.append({"feat": key, "clf": cname, **r})
            print(f"{key:24s} {cname:18s} {r['mean']:.4f} +- {r['std']:.4f}  "
                  f"min {r['min']:.3f}", flush=True)

    rows.sort(key=lambda d: -d["mean"])
    with open(os.path.join(OUT, "out", "exp1_single.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print("\n=== TOP 12 ===")
    for d in rows[:12]:
        print(f"{d['feat']:24s} {d['clf']:18s} {d['mean']:.4f} +- {d['std']:.4f}")


if __name__ == "__main__":
    main()
