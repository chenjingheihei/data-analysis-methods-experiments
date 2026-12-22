# -*- coding: utf-8 -*-
"""对比两种标准化方案（全特征 z-score vs 仅数值列 z-score），结果写入 outputs/scaling.json。"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
NUMERIC = {"Age", "Fare_log", "FamilySize", "FarePerPerson_log"}


def main():
    d = C.make_dataset()
    names = d["feature_names"]
    A = d["Xtr"] * d["scaler"].std + d["scaler"].mean
    B = d["Xte"] * d["scaler"].std + d["scaler"].mean
    num_idx = [i for i, c in enumerate(names) if c in NUMERIC]

    full_A = (A - A.mean(0)) / np.where(A.std(0) < 1e-12, 1, A.std(0))
    full_B = (B - A.mean(0)) / np.where(A.std(0) < 1e-12, 1, A.std(0))
    num_A, num_B = A.copy(), B.copy()
    mu, sd = A[:, num_idx].mean(0), A[:, num_idx].std(0)
    num_A[:, num_idx] = (A[:, num_idx] - mu) / sd
    num_B[:, num_idx] = (B[:, num_idx] - mu) / sd

    out = {}
    for tag, (Xa, Xb) in {"full": (full_A, full_B), "numeric": (num_A, num_B)}.items():
        rows = []
        for k in (3, 5, 7, 11):
            cv, cvstd, _ = C.cv_accuracy(lambda k=k: C.KNN(k), Xa, d["ytr"])
            m = C.KNN(k).fit(Xa, d["ytr"])
            pred, prob = m.predict(Xb)
            mt = C.metrics(d["yte"], pred, prob)
            rows.append(dict(k=k, cv=round(cv, 4), cv_std=round(cvstd, 4),
                             acc=round(mt["acc"], 4), auc=round(mt["auc"], 4)))
        out[tag] = rows
        print(tag, rows)
    C.save_json(os.path.join(OUT, "scaling.json"), out)


if __name__ == "__main__":
    main()
