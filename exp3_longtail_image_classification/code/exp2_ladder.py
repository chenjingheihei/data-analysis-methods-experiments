"""Experiment 2: fusion ladder on cached OOF probabilities.

Steps reported in the paper (Sec. 5.3):
  S0  best single backbone + linear probe
  S1  greedy late-fusion ensemble
  S2  + logit adjustment (tau)
  S3  + transductive prior matching (Sinkhorn)
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import macro_f1  # noqa: E402
from models import logit_adjust, sinkhorn_balance  # noqa: E402

OUT = r"D:\deepseek harness_workplace\cifar_longtail"
OOF = os.path.join(OUT, "oof")


def load_folds():
    d = np.load(os.path.join(OOF, "_folds.npz"))
    i = 0
    folds = []
    while f"tr{i}" in d:
        folds.append((int(d["rep"][i]), d[f"tr{i}"], d[f"va{i}"]))
        i += 1
    return folds


def fold_scores(P, y, folds, prior=None, tau=0.0, sink=False):
    """Per-fold macro-F1 after optional post-processing."""
    out = []
    for r, tr, va in folds:
        p = P[va]
        pr = prior
        if pr is None:
            pr = np.bincount(y[tr], minlength=10).astype(float)
            pr = pr / pr.sum()
        if tau:
            p = logit_adjust(p, pr, tau)
        if sink:
            p = sinkhorn_balance(p, pr)
        out.append(macro_f1(y[va], p.argmax(1))[0])
    return np.array(out)


def summary(sc):
    return f"{sc.mean():.4f} +- {sc.std():.4f} (min {sc.min():.3f})"


def main():
    from common import load_data
    _, y, _, _ = load_data()
    folds = load_folds()
    prior = np.bincount(y, minlength=10).astype(float)
    prior = prior / prior.sum()

    data = {}
    for p in sorted(glob.glob(os.path.join(OOF, "*.npz"))):
        k = os.path.basename(p)[:-4]
        if k.startswith("_"):
            continue
        d = np.load(p)
        data[k] = {"P": d["P"], "Pte": d["Pte"], "clf": str(d["clf"])}

    print(f"{len(data)} feature sets, {len(folds)} folds\n")
    singles = []
    for k, d in data.items():
        sc = fold_scores(d["P"], y, folds)
        singles.append((k, sc.mean()))
    singles.sort(key=lambda t: -t[1])
    print("=== S0 single backbone ===")
    for k, m in singles:
        print(f"  {k:28s} {m:.4f}")

    # ---- greedy forward fusion (with replacement -> weight averaging) ----
    print("\n=== S1 greedy late fusion ===")
    chosen = []
    best_mean = -1
    cur_P = np.zeros_like(data[singles[0][0]]["P"])
    cur_Pte = np.zeros_like(data[singles[0][0]]["Pte"])
    for step in range(12):
        cand_best = None
        for k in data:
            Pmix = (cur_P * len(chosen) + data[k]["P"]) / (len(chosen) + 1)
            m = fold_scores(Pmix, y, folds).mean()
            if cand_best is None or m > cand_best[1]:
                cand_best = (k, m, Pmix)
        k, m, Pmix = cand_best
        if m <= best_mean + 1e-6 and step > 0:
            print(f"  stop at {len(chosen)} members (best {best_mean:.4f})")
            break
        chosen.append(k)
        cur_P = Pmix
        best_mean = m
        print(f"  + {k:28s} -> {m:.4f}")

    print("  members:", chosen)
    cur_Pte = np.mean([data[k]["Pte"] for k in chosen], axis=0)
    ens_sc = fold_scores(cur_P, y, folds)
    print(f"  S1 ensemble: {summary(ens_sc)}")

    # ---- tau sweep ----
    print("\n=== S2 logit adjustment ===")
    tau_grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
    tau_res = []
    for tau in tau_grid:
        sc = fold_scores(cur_P, y, folds, prior, tau)
        tau_res.append((tau, sc.mean(), sc.std()))
        print(f"  tau={tau:4.2f}  {summary(sc)}")
    best_tau = max(tau_res, key=lambda t: t[1])

    # ---- sinkhorn prior matching ----
    print("\n=== S3 prior matching (Sinkhorn) ===")
    sink_res = []
    for tau in [0.0, best_tau[0]]:
        for use_sink in [False, True]:
            sc = fold_scores(cur_P, y, folds, prior, tau, sink=use_sink)
            sink_res.append({"tau": tau, "sinkhorn": use_sink,
                             "mean": float(sc.mean()), "std": float(sc.std())})
            print(f"  tau={tau:4.2f} sinkhorn={use_sink!s:5s} {summary(sc)}")

    np.savez_compressed(os.path.join(OOF, "_ensemble.npz"), P=cur_P, Pte=cur_Pte,
                        members=np.array(chosen))
    result = {
        "singles": singles,
        "ensemble_members": chosen,
        "S1": {"mean": float(ens_sc.mean()), "std": float(ens_sc.std())},
        "tau_grid": tau_res,
        "best_tau": float(best_tau[0]),
        "S3": sink_res,
    }
    with open(os.path.join(OUT, "out", "exp2_ladder.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("\nDONE")


if __name__ == "__main__":
    main()
