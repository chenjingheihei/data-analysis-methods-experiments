"""Assemble the final model, write the submission and collect report numbers.

Two evaluation protocols are used deliberately:

*  25 folds (5-fold x 5 repeats) for the feature-only ladder -- the most stable
   estimate available without retraining neural networks 25 times.
*  the 5 folds of repeat 0 for every model that involves network fine-tuning,
   so that all four paradigms are compared on exactly the same splits.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from common import load_data, macro_f1, confusion  # noqa: E402
from models import (balanced_assign, logit_adjust, sinkhorn_balance)  # noqa: E402

OUT = r"D:\deepseek harness_workplace\cifar_longtail"
OOF = os.path.join(OUT, "oof")
CACHE = os.path.join(OUT, "cache")
SUB = os.path.join(OUT, "sub")


def fold_list():
    d = np.load(os.path.join(OOF, "_folds.npz"))
    n = 0
    while f"tr{n}" in d:
        n += 1
    return [(int(d["rep"][i]), d[f"tr{i}"], d[f"va{i}"]) for i in range(n)]


def per_fold(P, y, folds, post=None):
    out = []
    for r, tr, va in folds:
        p = P[va]
        if post is not None:
            p = post(p, tr)
        out.append(macro_f1(y[va], p.argmax(1))[0])
    return np.array(out)


def sm(a):
    return f"{a.mean():.4f} +- {a.std():.4f}"


def main():
    _, y, Xte, te_ids = load_data()
    folds_all = fold_list()
    folds5 = [f for f in folds_all if f[0] == 0]
    prior = np.bincount(y, minlength=10).astype(float)
    prior = prior / prior.sum()
    counts = np.bincount(y, minlength=10)

    # ---------------- candidates ----------------
    cand = {}
    for p in sorted(glob.glob(os.path.join(OOF, "*.npz"))):
        k = os.path.basename(p)[:-4]
        if k.startswith("_"):
            continue
        d = np.load(p)
        cand[k] = {"P": d["P"], "Pte": d["Pte"]}

    ft_idx = [i for i in range(5)
              if os.path.exists(os.path.join(CACHE, f"ft_e96_f{i}_s0.npz"))]
    has_ft = len(ft_idx) >= 3
    if has_ft:
        P = np.zeros((len(y), 10), dtype=np.float32)
        Pte_list = []
        for i in ft_idx:
            d = np.load(os.path.join(CACHE, f"ft_e96_f{i}_s0.npz"), allow_pickle=True)
            P[d["va_idx"]] = d["va_probs"]
            Pte_list.append(d["te_probs"])
        full = os.path.join(CACHE, "ft_e96_fall_s0.npz")
        if os.path.exists(full):
            Pte_list.append(np.load(full, allow_pickle=True)["te_probs"])
        cand["finetune_e96"] = {"P": P,
                                "Pte": np.mean(Pte_list, 0).astype(np.float32)}
        folds5 = [f for i, f in enumerate(folds5) if i in ft_idx]
        sc5 = per_fold(P, y, folds5)
        print(f"finetune: {len(ft_idx)} folds {ft_idx}, {len(Pte_list)} test predictors, "
              f"{sm(sc5)}")

    # ================= protocol A: 25 folds, feature-only ladder =================
    feat_only = {k: v for k, v in cand.items() if k != "finetune_e96"}
    singles25 = sorted(((k, per_fold(v["P"], y, folds_all).mean())
                        for k, v in feat_only.items()), key=lambda t: -t[1])
    print("\n=== A. 25-fold single backbones ===")
    for k, m in singles25:
        print(f"  {k:26s} {m:.4f}")

    def greedy(pool, folds, steps=10, verbose=True):
        chosen, best, cur = [], -1.0, None
        for _ in range(steps):
            cb = None
            for k in pool:
                Pn = (cand[k]["P"] if cur is None
                      else (cur * len(chosen) + cand[k]["P"]) / (len(chosen) + 1))
                m = per_fold(Pn, y, folds).mean()
                if cb is None or m > cb[1]:
                    cb = (k, m, Pn)
            if cb[1] <= best + 1e-6 and chosen:
                break
            chosen.append(cb[0])
            cur, best = cb[2], cb[1]
            if verbose:
                print(f"  + {cb[0]:24s} -> {cb[1]:.4f}")
        return chosen, cur

    print("\n=== A. greedy fusion (25 folds) ===")
    members25, P25 = greedy(list(feat_only.keys()), folds_all)
    Pte25 = np.mean([feat_only[k]["Pte"] for k in members25], 0)
    sc25 = per_fold(P25, y, folds_all)
    print(f"  S1 {sm(sc25)}  members={members25}")

    # post-processing on the 25-fold ensemble
    postA = {}
    postA["plain"] = (per_fold(P25, y, folds_all), P25, Pte25)
    for tau in [0.25, 0.5]:
        f = lambda p, tr, tau=tau: logit_adjust(p, prior, tau)
        postA[f"tau{tau}"] = (per_fold(P25, y, folds_all, f),
                              f(P25, None), logit_adjust(Pte25, prior, tau))
    sink = lambda p, tr: sinkhorn_balance(p, prior)
    postA["sinkhorn"] = (per_fold(P25, y, folds_all, sink),
                         sink(P25, None), sinkhorn_balance(Pte25, prior))
    print("\n=== A. post-processing (25 folds) ===")
    for k, (sc, _, _) in postA.items():
        print(f"  {k:10s} {sm(sc)}")

    # ================= protocol B: 5 folds, all paradigms =================
    print("\n=== B. 5-fold common protocol ===")
    singles5 = sorted(((k, per_fold(v["P"], y, folds5).mean())
                       for k, v in cand.items()), key=lambda t: -t[1])
    for k, m in singles5:
        print(f"  {k:26s} {m:.4f}")

    # the model selected on the 25-fold protocol
    P5 = P25
    Pte5 = Pte25
    sc5 = per_fold(P5, y, folds5)
    print(f"  A-selected ensemble on 5 folds {sm(sc5)}  members={members25}")

    # does the fine-tuned branch add anything? explicit blend sweep
    blend = {}
    if has_ft:
        Pft = cand["finetune_e96"]["P"]
        for w in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]:
            Pb = (1 - w) * P5 + w * Pft
            blend[w] = float(per_fold(Pb, y, folds5).mean())
            print(f"  blend w_ft={w:.1f} -> {blend[w]:.4f}")

    # also report the 5-fold greedy (what a naive selection would pick)
    members5, P5g = greedy(list(cand.keys()), folds5, verbose=False)
    print(f"  5-fold greedy {sm(per_fold(P5g, y, folds5))} members={members5}")

    postB = {}
    postB["plain"] = (sc5, P5, Pte5)
    for tau in [0.25, 0.5]:
        f = lambda p, tr, tau=tau: logit_adjust(p, prior, tau)
        postB[f"tau{tau}"] = (per_fold(P5, y, folds5, f), f(P5, None),
                              logit_adjust(Pte5, prior, tau))
    postB["sinkhorn"] = (per_fold(P5, y, folds5, sink), sink(P5, None),
                         sinkhorn_balance(Pte5, prior))

    def hung(p, tr):
        q = np.zeros_like(p)
        q[np.arange(len(p)), balanced_assign(p, counts)] = 1.0
        return q
    postB["hungarian"] = (per_fold(P5, y, folds5, hung), hung(P5, None),
                          hung(Pte5, None))
    for k, (sc, _, _) in postB.items():
        print(f"  post {k:10s} {sm(sc)}")

    # model selection is driven by protocol A (25 folds); protocol B only
    # confirms it, because 5 folds are too noisy to pick among near-ties.
    best_key = "plain"
    print(f"\nfinal recipe = membersA + {best_key}  "
          f"(25-fold {sm(sc25)} / 5-fold {sm(postB[best_key][0])})")
    sc_f, Pf, Pte_f = postB[best_key]

    # ---------------- submission ----------------
    pred = Pte_f.argmax(1)
    sub = pd.DataFrame({"image_id": te_ids, "label": pred.astype(int)})
    os.makedirs(SUB, exist_ok=True)
    sp = os.path.join(SUB, "submission.csv")
    sub.to_csv(sp, index=False)
    np.savez_compressed(os.path.join(OUT, "out", "final_probs.npz"),
                        Pf=Pf, Pte=Pte_f, y=y)
    print(f"\nwrote {sp} ({len(sub)} rows)")
    print("pred dist", np.bincount(pred, minlength=10).tolist())
    print("true dist", counts.tolist())

    # ---------------- numbers for the report ----------------
    m, pc = macro_f1(y, Pf.argmax(1))
    cm = confusion(y, Pf.argmax(1))
    conf = Pf.max(1)
    correct = Pf.argmax(1) == y

    res = {
        "protocol_A_25folds": {
            "singles": [{"key": k, "mean": float(v)} for k, v in singles25],
            "members": members25,
            "ensemble": {"mean": float(sc25.mean()), "std": float(sc25.std())},
            "post": {k: {"mean": float(v[0].mean()), "std": float(v[0].std())}
                     for k, v in postA.items()},
        },
        "protocol_B_5folds": {
            "singles": [{"key": k, "mean": float(v)} for k, v in singles5],
            "members": members5,
            "ensemble": {"mean": float(sc5.mean()), "std": float(sc5.std())},
            "greedy5": {"mean": float(per_fold(P5g, y, folds5).mean()),
                        "members": members5},
            "blend_finetune": {str(k): v for k, v in blend.items()},
            "post": {k: {"mean": float(v[0].mean()), "std": float(v[0].std())}
                     for k, v in postB.items()},
        },
        "best_recipe": best_key,
        "final": {
            "protocol": "选中于 25 折，5 折复核",
            "oof_macro_f1": float(m),
            "oof_acc": float(correct.mean()),
            "oof_macro_f1_25f": float(sc25.mean()),
            "oof_macro_f1_5f": float(postB[best_key][0].mean()),
            "per_class_f1": pc.round(4).tolist(),
            "confusion": cm.tolist(),
            "counts": counts.tolist(),
            "pred_dist": np.bincount(pred, minlength=10).tolist(),
            "confidence_correct": float(conf[correct].mean()),
            "confidence_wrong": float(conf[~correct].mean()) if (~correct).any() else None,
            "fold_scores": np.round(sc_f, 4).tolist(),
        },
    }
    with open(os.path.join(OUT, "out", "results_final.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("\nDONE")


if __name__ == "__main__":
    main()
