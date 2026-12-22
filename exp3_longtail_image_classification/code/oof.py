"""Compute out-of-fold probabilities for every cached feature set.

All downstream experiments (ensembling, logit adjustment, prior matching) are
plain matrix operations on these arrays, so this is the expensive-but-once step.
"""
import glob
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, os.path.dirname(__file__))
from common import load_data, macro_f1, repeated_stratified_folds  # noqa: E402

OUT = r"D:\deepseek harness_workplace\cifar_longtail"
CACHE = os.path.join(OUT, "cache")
OOF = os.path.join(OUT, "oof")
os.makedirs(OOF, exist_ok=True)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def make_lr(C=10.0, balanced=True):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, C=C,
                                            class_weight="balanced" if balanced else None))


def make_svc(C=1.0):
    return make_pipeline(StandardScaler(),
                         LinearSVC(C=C, class_weight="balanced", max_iter=20000))


def oof_for(Ftr, y, folds, make_clf):
    P = np.zeros((len(y), 10), dtype=np.float32)
    for r, f, tr, va in folds:
        clf = make_clf()
        clf.fit(Ftr[tr], y[tr])
        P[va] = softmax(clf.decision_function(Ftr[va])).astype(np.float32)
    return P


def main():
    Xtr, y, Xte, te_ids = load_data()
    folds = repeated_stratified_folds(y, n_splits=5, n_repeats=5, seed=0)
    # fold index per repeat so the ensemble uses identical splits
    rep_of = np.array([f[0] for f in folds])

    keys = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(CACHE, "*.npz")))
    keys = [k for k in keys if not k.startswith("ft_")]
    report = {}
    for key in keys:
        if os.path.exists(os.path.join(OOF, key + ".npz")) and "--force" not in sys.argv:
            d0 = np.load(os.path.join(OOF, key + ".npz"), allow_pickle=True)
            report[key] = {"clf": str(d0["clf"]),
                           "oof_macro_f1": float(np.mean([
                               macro_f1(y[folds[i][3]], d0["P"][folds[i][3]].argmax(1))[0]
                               for i in range(len(folds))]))}
            print(f"skip cached {key}: {report[key]['oof_macro_f1']:.4f}", flush=True)
            continue
        d = np.load(os.path.join(CACHE, key + ".npz"))
        Ftr, Fte = d["Ftr"], d["Fte"]
        best = None
        for cname, mk in [("lr1", lambda: make_lr(1.0)), ("lr10", lambda: make_lr(10.0)),
                          ("lr100", lambda: make_lr(100.0)), ("svc1", lambda: make_svc(1.0))]:
            P = oof_for(Ftr, y, folds, mk)
            sc = np.array([macro_f1(y[folds[i][3]], P[folds[i][3]].argmax(1))[0]
                           for i in range(len(folds))])
            print(f"{key:26s} {cname:6s} {sc.mean():.4f} +- {sc.std():.4f}", flush=True)
            if best is None or sc.mean() > best[1]:
                best = (cname, sc.mean(), P, mk)
        cname, mean, P, mk = best
        # final test prediction with the chosen classifier fitted on all data
        clf = mk()
        clf.fit(Ftr, y)
        Pte = softmax(clf.decision_function(Fte)).astype(np.float32)
        np.savez_compressed(os.path.join(OOF, key + ".npz"),
                            P=P, Pte=Pte, y=y, rep_of=rep_of, clf=cname)
        report[key] = {"clf": cname, "oof_macro_f1": float(mean)}
        print(f"  -> {key}: best={cname} {mean:.4f}\n", flush=True)

    with open(os.path.join(OUT, "out", "oof_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    # persist the exact fold structure for downstream scripts
    np.savez_compressed(
        os.path.join(OOF, "_folds.npz"),
        **{f"tr{i}": folds[i][2] for i in range(len(folds))},
        **{f"va{i}": folds[i][3] for i in range(len(folds))},
        rep=np.array([folds[i][0] for i in range(len(folds))]),
    )
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
