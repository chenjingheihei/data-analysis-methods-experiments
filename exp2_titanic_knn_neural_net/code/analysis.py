# -*- coding: utf-8 -*-
"""补充分析：特征消融、描述统计、两种模型的差异检验。"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
NUMERIC = {"Age", "Fare_log", "FamilySize", "FarePerPerson_log"}


def build():
    d = C.make_dataset()
    names = d["feature_names"]
    A = d["Xtr"] * d["scaler"].std + d["scaler"].mean
    B = d["Xte"] * d["scaler"].std + d["scaler"].mean
    num_idx = [i for i, c in enumerate(names) if c in NUMERIC]
    mu, sd = A[:, num_idx].mean(0), A[:, num_idx].std(0)
    sd[sd < 1e-12] = 1
    A[:, num_idx] = (A[:, num_idx] - mu) / sd
    B[:, num_idx] = (B[:, num_idx] - mu) / sd
    return d, names, A, B


def main():
    d, names, A, B = build()
    ytr, yte = d["ytr"], d["yte"]
    tr = d["tr"].copy()
    tr["FamilySize"] = tr["SibSp"] + tr["Parch"] + 1
    tr["HasCabin"] = (tr["Deck"] != "U").astype(int)
    res = {}

    # ---------- 1. 描述统计：不同分组的生存率 ----------
    def rate(col, bins=None, labels=None):
        s = tr[col] if bins is None else pd.cut(tr[col], bins=bins, labels=labels)
        g = tr.groupby(s, observed=True)["Survived"].agg(["mean", "size"])
        return {str(k): [round(float(r["mean"]), 4), int(r["size"])] for k, r in g.iterrows()}

    res["descriptive"] = {
        "sex": rate("Sex"),
        "pclass": rate("Pclass"),
        "embarked": rate("Embarked"),
        "deck": rate("Deck"),
        "family": rate("FamilySize", bins=[0, 1, 4, 7, 20], labels=["1", "2-4", "5-7", "8+"]),
        "age": rate("Age", bins=[0, 10, 20, 40, 60, 100], labels=["0-10", "11-20", "21-40", "41-60", "60+"]),
        "has_cabin": rate("HasCabin") if "HasCabin" in tr.columns else None,
    }

    # ---------- 2. 特征消融（5 折 CV，k=7） ----------
    groups = {
        "Age": ["Age"],
        "Fare_log": ["Fare_log"],
        "FarePerPerson_log": ["FarePerPerson_log"],
        "FamilySize+IsAlone": ["FamilySize", "IsAlone"],
        "Sex_male": ["Sex_male"],
        "Pclass": ["Pclass_1", "Pclass_2", "Pclass_3"],
        "Embarked": ["Embarked_C", "Embarked_Q"],
        "Deck+HasCabin": ["HasCabin", "Deck_ABC", "Deck_DE", "Deck_FG"],
    }
    base_cols = [c for c in names]
    base_cv, base_std, _ = C.cv_accuracy(lambda: C.KNN(7), A, ytr)
    abl = []
    for gname, cols in groups.items():
        keep = [c for c in base_cols if c not in cols]
        idx = [names.index(c) for c in keep]
        cv, std, _ = C.cv_accuracy(lambda: C.KNN(7), A[:, idx], ytr)
        abl.append(dict(group=gname, n_features=len(keep), cv=round(cv, 4),
                        delta=round(cv - base_cv, 4)))
        print(f"[ABL] -{gname:<22} CV={cv:.4f} ({cv-base_cv:+.4f})")
    res["ablation"] = dict(base_cv=round(base_cv, 4), base_std=round(base_std, 4), rows=abl,
                           k=7, n_folds=5)

    # ---------- 3. 两种模型对比：混淆矩阵、McNemar、Bootstrap ----------
    knn = C.KNN(7).fit(A, ytr)
    pk, prob_k = knn.predict(B)
    net = C.MLP(A.shape[1], hidden=(16, 8), lr=0.01, seed=C.RANDOM_SEED)
    net.fit(A, ytr, epochs=300, batch_size=32, seed=C.RANDOM_SEED)
    pa, prob_a = net.predict(B), net.predict_proba(B)

    n01 = int(((pk == yte) & (pa != yte)).sum())   # KNN 对、ANN 错
    n10 = int(((pk != yte) & (pa == yte)).sum())   # KNN 错、ANN 对
    # 精确二项检验（原假设 p=0.5）
    from math import comb
    n = n01 + n10
    p_val = min(1.0, 2 * sum(comb(n, i) for i in range(0, min(n01, n10) + 1)) / (2 ** n)) if n else 1.0

    rng = np.random.default_rng(C.RANDOM_SEED)
    diffs = []
    for _ in range(2000):
        idx = rng.integers(0, len(yte), len(yte))
        diffs.append(((pa[idx] == yte[idx]).mean() - (pk[idx] == yte[idx]).mean()))
    lo, hi = np.percentile(diffs, [2.5, 97.5])

    res["compare"] = dict(
        knn=dict(k=7, **{kk: (round(v, 4) if isinstance(v, float) else v)
                         for kk, v in C.metrics(yte, pk, prob_k).items()}),
        ann=dict(lr=0.01, **{kk: (round(v, 4) if isinstance(v, float) else v)
                             for kk, v in C.metrics(yte, pa, prob_a).items()}),
        mcnemar=dict(knn_only_correct=n01, ann_only_correct=n10, p_value=round(p_val, 4)),
        bootstrap=dict(mean_diff=round(float(np.mean(diffs)), 4),
                       ci_low=round(float(lo), 4), ci_high=round(float(hi), 4), n=2000),
        agreement=round(float((pk == pa).mean()), 4),
        # 阈值敏感性：ANN 概率在 0.4–0.6 间的样本数
        ann_prob_mid=int(((prob_a > 0.4) & (prob_a < 0.6)).sum()),
    )
    print("[CMP]", res["compare"]["mcnemar"], res["compare"]["bootstrap"])

    C.save_json(os.path.join(OUT, "analysis.json"), res)
    print("saved analysis.json")


if __name__ == "__main__":
    main()
