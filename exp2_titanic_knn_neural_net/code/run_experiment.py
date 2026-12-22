# -*- coding: utf-8 -*-
"""实验二主流程：清洗 → 特征 → KNN(4 组 k) → 神经网络(4 组学习率) → 结果落盘。

运行：python run_experiment.py
产物：outputs/*.json, outputs/*.csv
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
os.makedirs(OUT, exist_ok=True)

K_LIST = [3, 5, 7, 11]
LR_LIST = [0.1, 0.01, 0.001, 0.0001]
NUMERIC = {"Age", "Fare_log", "FamilySize", "FarePerPerson_log"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def numeric_only_scale(Xtr_raw, Xte_raw, names):
    """数值列 z-score，0/1 列保持 0/1（避免稀有哑变量被放大）。"""
    num_idx = [i for i, c in enumerate(names) if c in NUMERIC]
    mu = Xtr_raw[:, num_idx].mean(axis=0)
    sd = Xtr_raw[:, num_idx].std(axis=0, ddof=0)
    sd[sd < 1e-12] = 1.0
    A, B = Xtr_raw.copy(), Xte_raw.copy()
    A[:, num_idx] = (A[:, num_idx] - mu) / sd
    B[:, num_idx] = (B[:, num_idx] - mu) / sd
    return A, B, dict(features=[names[i] for i in num_idx],
                      mean=[round(float(v), 6) for v in mu],
                      std=[round(float(v), 6) for v in sd])


def main():
    t_start = time.time()
    d = C.make_dataset()
    names = d["feature_names"]
    # 还原未标准化的特征矩阵，再统一按"数值列标准化"方案处理
    Xtr_raw = d["Xtr"] * d["scaler"].std + d["scaler"].mean
    Xte_raw = d["Xte"] * d["scaler"].std + d["scaler"].mean
    Xtr, Xte, scale_info = numeric_only_scale(Xtr_raw, Xte_raw, names)
    ytr, yte = d["ytr"], d["yte"]
    tr, te = d["tr"], d["te"]

    # ---------------- 数据概况与清洗前后对照 ----------------
    clean_stats = {
        "rows": {"train_raw": int(len(d["raw_tr"])), "train_clean": int(len(tr)),
                 "test_raw": int(len(d["raw_te"])), "test_clean": int(len(te))},
        "missing_before": {"train": {k: int(v) for k, v in d["raw_tr"].isna().sum().items()},
                           "test": {k: int(v) for k, v in d["raw_te"].isna().sum().items()}},
        "missing_after": {"train": {k: int(v) for k, v in tr.isna().sum().items()},
                          "test": {k: int(v) for k, v in te.isna().sum().items()}},
        "nunique_before": {"train": {k: int(d["raw_tr"][k].nunique(dropna=True)) for k in d["raw_tr"].columns},
                           "test": {k: int(d["raw_te"][k].nunique(dropna=True)) for k in d["raw_te"].columns}},
        "nunique_after": {"train": {k: int(tr[k].nunique(dropna=True)) for k in tr.columns},
                          "test": {k: int(te[k].nunique(dropna=True)) for k in te.columns}},
        "issues": d["issues"],
        "rules": {k: {"rule": v[0], "why": v[1]} for k, v in C.RULES.items()},
        "fill_params": {k: v for k, v in d["fill"].items() if k != "age_group_median"},
        "features": [{"name": n, "kind": k, "build": b, "why": w} for n, k, b, w in C.FEATURE_DOC],
        "n_features": int(len(names)),
        "feature_names": list(names),
        "scale": scale_info,
        "label_rate": {"train": float(ytr.mean()), "test": float(yte.mean())},
    }
    C.save_json(os.path.join(OUT, "clean_stats.json"), clean_stats)
    tr.to_csv(os.path.join(OUT, "titanic_clean_train.csv"), index=False, encoding="utf-8-sig")
    te.to_csv(os.path.join(OUT, "titanic_clean_test.csv"), index=False, encoding="utf-8-sig")

    # ---------------- KNN：4 组 k ----------------
    knn_rows, knn_preds = [], {}
    for k in K_LIST:
        # (a) train 上 5 折分层交叉验证，仅用于对照
        cv_mean, cv_std, cv_folds = C.cv_accuracy(lambda k=k: C.KNN(k), Xtr, ytr)
        # (b) 全量 train 拟合
        m = C.KNN(k)
        t0 = time.perf_counter()
        m.fit(Xtr, ytr)
        fit_t = time.perf_counter() - t0
        # (c) 测试集预测耗时：预热 5 次后重复 200 次取中位数，降低计时噪声
        for _ in range(5):
            m.predict(Xte)
        reps = 200
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            pred, prob = m.predict(Xte)
            times.append(time.perf_counter() - t0)
        times = np.array(times)
        pred_t = float(np.median(times))
        pred_t_min = float(times.min())
        mt = C.metrics(yte, pred, prob)
        mtr = m.predict(Xtr)
        mt_train = C.metrics(ytr, mtr[0], mtr[1])
        knn_preds[k] = pred
        knn_rows.append(dict(k=k, cv_mean=round(cv_mean, 4), cv_std=round(cv_std, 4),
                             cv_folds=[round(v, 4) for v in cv_folds],
                             fit_time=fit_t, pred_time=pred_t, pred_time_min=pred_t_min,
                             train_acc=mt_train["acc"],
                             **{kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in mt.items()}))
        print(f"[KNN] k={k:2d} CV={cv_mean:.4f}±{cv_std:.4f} test_acc={mt['acc']:.4f} "
              f"auc={mt['auc']:.4f} pred={pred_t*1e3:.3f}ms")

    best_k = max(knn_rows, key=lambda r: (r["acc"], -r["pred_time"]))["k"]
    knn_res = dict(rows=knn_rows, best_k=best_k,
                   preds={str(k): [int(v) for v in p] for k, p in knn_preds.items()})
    C.save_json(os.path.join(OUT, "knn_results.json"), knn_res)
    pd.DataFrame({"k": [r["k"] for r in knn_rows],
                  "test_acc": [r["acc"] for r in knn_rows],
                  "cv_mean": [r["cv_mean"] for r in knn_rows]}).to_csv(
        os.path.join(OUT, "knn_summary.csv"), index=False, encoding="utf-8-sig")

    # 保存最佳 k 的测试集预测
    m_best = C.KNN(best_k).fit(Xtr, ytr)
    p_best, pr_best = m_best.predict(Xte)
    pd.DataFrame({"row_id": np.arange(len(te)), "Survived_pred": p_best,
                  "Survived_prob": np.round(pr_best, 6)}).to_csv(
        os.path.join(OUT, "pred_knn_test.csv"), index=False, encoding="utf-8-sig")

    # ---------------- 神经网络：4 组学习率 ----------------
    HIDDEN = (16, 8)
    EPOCHS, BATCH = 300, 32
    ann_rows, curves = [], {}
    for lr in LR_LIST:
        net = C.MLP(Xtr.shape[1], hidden=HIDDEN, lr=lr, seed=C.RANDOM_SEED)
        t0 = time.perf_counter()
        net.fit(Xtr, ytr, epochs=EPOCHS, batch_size=BATCH, seed=C.RANDOM_SEED)
        train_t = time.perf_counter() - t0
        prob = net.predict_proba(Xte)
        pred = (prob >= 0.5).astype(int)
        mt = C.metrics(yte, pred, prob)
        p_tr = net.predict_proba(Xtr)
        acc_tr = float(((p_tr >= 0.5).astype(int) == ytr).mean())
        curves[str(lr)] = dict(loss=[round(v, 5) for v in net.history["loss"]],
                               train_acc=[round(v, 4) for v in net.history["train_acc"]])
        ann_rows.append(dict(lr=lr, hidden=list(HIDDEN), epochs=EPOCHS, batch=BATCH,
                             train_time=train_t, train_loss=round(net.history["loss"][-1], 4),
                             train_acc=round(acc_tr, 4),
                             **{kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in mt.items()}))
        ann_rows[-1]["test_loss"] = round(float(-np.mean(
            yte * np.log(np.clip(prob, 1e-9, 1 - 1e-9)) +
            (1 - yte) * np.log(np.clip(1 - prob, 1e-9, 1 - 1e-9)))), 4)
        print(f"[ANN] lr={lr:<7} loss={net.history['loss'][-1]:.4f} train_acc={acc_tr:.4f} "
              f"test_acc={mt['acc']:.4f} auc={mt['auc']:.4f} ({train_t:.2f}s)")

    best_lr = max(ann_rows, key=lambda r: r["acc"])["lr"]
    ann_res = dict(rows=ann_rows, curves=curves, best_lr=best_lr,
                   config=dict(hidden=list(HIDDEN), epochs=EPOCHS, batch=BATCH,
                               activation="ReLU", output="Sigmoid", loss="BCE",
                               init="He normal", seed=C.RANDOM_SEED))
    C.save_json(os.path.join(OUT, "ann_results.json"), ann_res)

    net = C.MLP(Xtr.shape[1], hidden=HIDDEN, lr=best_lr, seed=C.RANDOM_SEED)
    net.fit(Xtr, ytr, epochs=EPOCHS, batch_size=BATCH, seed=C.RANDOM_SEED)
    pd.DataFrame({"row_id": np.arange(len(te)), "Survived_pred": net.predict(Xte),
                  "Survived_prob": np.round(net.predict_proba(Xte), 6)}).to_csv(
        os.path.join(OUT, "pred_ann_test.csv"), index=False, encoding="utf-8-sig")

    # ---------------- ROC 曲线数据 ----------------
    def roc(prob, y):
        order = np.argsort(-prob)
        yy = y[order]
        tpr = np.concatenate([[0], np.cumsum(yy) / yy.sum()])
        fpr = np.concatenate([[0], np.cumsum(1 - yy) / (1 - yy).sum()])
        return np.round(fpr, 5).tolist(), np.round(tpr, 5).tolist()

    fpr_k, tpr_k = roc(m_best.predict(Xte)[1], yte)
    fpr_a, tpr_a = roc(net.predict_proba(Xte), yte)

    # ---------------- 环境与复现信息 ----------------
    env = dict(
        generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        python=sys.version.split()[0],
        numpy=np.__version__, pandas=pd.__version__,
        platform=f"{platform.system()} {platform.release()}",
        cpu=platform.processor() or platform.machine(),
        seed=C.RANDOM_SEED,
        data={os.path.basename(p): sha256(p) for p in (C.TRAIN_CSV, C.TEST_CSV, C.GT_CSV)},
        runtime_seconds=round(time.time() - t_start, 2),
    )
    C.save_json(os.path.join(OUT, "env.json"), env)
    C.save_json(os.path.join(OUT, "roc.json"),
                dict(knn=dict(fpr=fpr_k, tpr=tpr_k, k=best_k),
                     ann=dict(fpr=fpr_a, tpr=tpr_a, lr=best_lr)))
    print(f"done in {env['runtime_seconds']}s; best k={best_k}, best lr={best_lr}")


if __name__ == "__main__":
    main()
