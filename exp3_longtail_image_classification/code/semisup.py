"""Experiment 3: transductive self-training on the unlabeled pool.

At submission time the 378 test images are available without labels, so the
model may legitimately use them (transductive / semi-supervised learning).
For every feature set we

  1. fit a class-balanced logistic probe on the labelled fold,
  2. pseudo-label the unlabeled pool (fold complement + test) with a
     class-balanced top-k rule that preserves the long-tailed prior,
  3. refit with pseudo-label weights, for R rounds.

The out-of-fold probabilities are re-saved so the fusion ladder can be re-run.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from common import load_data, macro_f1  # noqa: E402

OUT = r"D:\deepseek harness_workplace\cifar_longtail"
CACHE = os.path.join(OUT, "cache")
OOF = os.path.join(OUT, "oof")
OOFSS = os.path.join(OUT, "oof_ss")
os.makedirs(OOFSS, exist_ok=True)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def make_lr(C=10.0):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, C=C, class_weight="balanced"))


def self_train(Ftr, Fte, y, tr, unl_local, n_classes=10, rounds=2, alpha=0.5,
               w_pseudo=0.5, C=10.0, seed=0):
    """Return predicted probabilities for every sample in `unl_local`."""
    Xl, yl = Ftr[tr], y[tr]
    wl = np.ones(len(tr))

    # unlabeled pool: real train images outside the fold + all test images
    pool_tr = np.setdiff1d(np.arange(len(y)), tr)
    Xu = np.vstack([Ftr[pool_tr], Fte])
    src_is_test = np.r_[np.zeros(len(pool_tr), bool), np.ones(len(Fte), bool)]

    clf = make_lr(C)
    clf.fit(Xl, yl, logisticregression__sample_weight=wl)
    for r in range(rounds):
        Pu = clf.predict_proba(Xu)
        pred = Pu.argmax(1)
        conf = Pu.max(1)
        take = []
        n_lab = np.bincount(yl, minlength=n_classes).astype(float)
        for c in range(n_classes):
            idx = np.where(pred == c)[0]
            if len(idx) == 0:
                continue
            k = int(round(alpha * n_lab[c]))
            k = min(k, len(idx))
            if k == 0:
                continue
            order = idx[np.argsort(-conf[idx])][:k]
            take.append(order)
        if not take:
            break
        take = np.concatenate(take)
        Xa = np.vstack([Xl, Xu[take]])
        ya = np.r_[yl, pred[take]]
        wa = np.r_[wl, np.full(len(take), w_pseudo)]
        clf = make_lr(C)
        clf.fit(Xa, ya, logisticregression__sample_weight=wa)

    # predictions for every sample of interest
    Ptr = clf.predict_proba(Ftr)
    Pte = clf.predict_proba(Fte)
    out = np.zeros((len(unl_local), n_classes))
    for i, g in enumerate(unl_local):
        out[i] = Pte[g] if g >= 0 else Ptr[-g - 1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--w", type=float, default=0.5)
    ap.add_argument("--C", type=float, default=10.0)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--keys", default="")
    args = ap.parse_args()

    _, y, _, _ = load_data()
    d = np.load(os.path.join(OOF, "_folds.npz"))
    n_folds = 0
    while f"tr{n_folds}" in d:
        n_folds += 1
    reps = d["rep"]
    keep = [i for i in range(n_folds) if reps[i] < args.repeats]
    print(f"using {len(keep)} folds", flush=True)

    keys = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(CACHE, "*.npz")))
    keys = [k for k in keys if not k.startswith("ft_")]
    if args.keys:
        keys = [k for k in keys if k in args.keys.split(",")]

    rows = []
    for key in keys:
        dd = np.load(os.path.join(CACHE, key + ".npz"))
        Ftr, Fte = dd["Ftr"], dd["Fte"]
        n_test = len(Fte)
        P = np.zeros((len(y), 10), dtype=np.float32)
        for i in keep:
            tr = d[f"tr{i}"]
            va = d[f"va{i}"]
            # global indices: va -> local id -(idx+1) so they resolve to Ptr rows
            unl_local = np.r_[-(va + 1), np.arange(n_test)]
            Pout = self_train(Ftr, Fte, y, tr, unl_local, rounds=args.rounds,
                              alpha=args.alpha, w_pseudo=args.w, C=args.C)
            P[va] = Pout[:len(va)]

        sc = np.array([macro_f1(y[d[f"va{i}"]], P[d[f"va{i}"]].argmax(1))[0] for i in keep])
        # full-data model -> test probabilities
        unl_local = np.arange(n_test)
        Pte = self_train(Ftr, Fte, y, np.arange(len(y)), unl_local,
                         rounds=args.rounds, alpha=args.alpha, w_pseudo=args.w, C=args.C)
        np.savez_compressed(os.path.join(OOFSS, key + ".npz"),
                            P=P, Pte=Pte.astype(np.float32), y=y, rep_of=reps[keep])
        rows.append({"key": key, "mean": float(sc.mean()), "std": float(sc.std())})
        print(f"{key:28s} self-train {sc.mean():.4f} +- {sc.std():.4f}", flush=True)

    with open(os.path.join(OUT, "out", "exp3_selftrain.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
