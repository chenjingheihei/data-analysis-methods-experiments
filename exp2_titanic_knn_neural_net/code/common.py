# -*- coding: utf-8 -*-
"""实验二公共模块：数据读取、逐列清洗、特征工程、KNN 与 MLP 工具函数。

设计原则
--------
1. 所有"清洗参数"（填充值、标准化均值方差）只在 train 上拟合，再原样套用到 test，
   避免测试集信息泄漏。
2. 每一个被判定为"不合理"的取值都先被 detect_issues() 登记统计，再由 clean_split()
   按统一规则修复，两份记录供报告引用。
3. 除 numpy / pandas 外不依赖任何机器学习库；KNN 与神经网络均为手写实现。
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DATA_DIR = r"D:\周一数据分析"
TRAIN_CSV = DATA_DIR + r"\titanic_student_train_polluted.csv"
TEST_CSV = DATA_DIR + r"\titanic_student_test_polluted.csv"
GT_CSV = DATA_DIR + r"\titanic_teacher_test_ground_truth.csv"

RANDOM_SEED = 42

# 合理取值区间（依据 Titanic 原始数据字典与常识设定，报告中逐条给出理由）
AGE_MIN, AGE_MAX = 0.0, 100.0      # 原始数据最小 0.42 岁、最大 80 岁
FARE_MAX = 600.0                    # 原始数据最高票价 512.33 英镑
SIBSP_MAX = 8                       # 原始数据最大 8
PARCH_MAX = 6                       # 原始数据最大 6

SEX_MAP = {
    "male": "male", "m": "male", "man": "male", "boy": "male",
    "female": "female", "f": "female", "woman": "female", "girl": "female",
}
EMBARK_MAP = {
    "s": "S", "southampton": "S",
    "c": "C", "cherbourg": "C",
    "q": "Q", "queenstown": "Q",
}
PCLASS_MAP = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3}


def _norm_text(s: pd.Series) -> pd.Series:
    """去首尾空格、压缩内部空白、统一小写。"""
    return (s.astype("string")
             .str.replace(r"\s+", " ", regex=True)
             .str.strip()
             .str.lower())


# --------------------------------------------------------------------------
# 1. 异常检测（只统计，不修改）
# --------------------------------------------------------------------------
def detect_issues(df: pd.DataFrame) -> dict:
    """逐列统计"非标准写法"与"非法取值"的条数。"""
    rep = {}
    pc = _norm_text(df["Pclass"])
    pc_ok = pc.isin(["1", "2", "3"])
    pc_word = pc.isin(PCLASS_MAP.keys())
    rep["Pclass"] = dict(weird=int((~pc_ok & pc_word).sum()),
                         invalid=int((~pc_ok & ~pc_word).sum()),
                         missing=0)
    sex = _norm_text(df["Sex"])
    rep["Sex"] = dict(weird=int((~sex.isin(["male", "female"]) & sex.map(SEX_MAP).notna()).sum()),
                      invalid=int(sex.map(SEX_MAP).isna().sum()), missing=0)
    age = pd.to_numeric(df["Age"], errors="coerce")
    rep["Age"] = dict(weird=0, invalid=int(((age <= AGE_MIN) | (age > AGE_MAX)).sum()),
                      missing=int(age.isna().sum()))
    for col, hi in (("SibSp", SIBSP_MAX), ("Parch", PARCH_MAX)):
        v = pd.to_numeric(df[col], errors="coerce")
        rep[col] = dict(weird=0, invalid=int(((v < 0) | (v > hi)).sum()), missing=int(v.isna().sum()))
    fare = pd.to_numeric(df["Fare"], errors="coerce")
    rep["Fare"] = dict(weird=0, invalid=int(((fare < 0) | (fare > FARE_MAX)).sum()),
                       missing=int(fare.isna().sum()))
    cab = df["Cabin"].astype("string").str.strip().str.upper()
    deck = cab.str.extract(r"^([A-G])\s*\d")[0].fillna(cab.str.extract(r"^([A-G])\b")[0])
    rep["Cabin"] = dict(weird=int((cab.notna() & deck.isna()).sum()),
                        invalid=0, missing=int(cab.isna().sum()))
    emb = _norm_text(df["Embarked"])
    rep["Embarked"] = dict(weird=int((emb.map(EMBARK_MAP).notna() & ~emb.isin(["s", "c", "q"])).sum()),
                           invalid=int(emb.map(EMBARK_MAP).isna().sum()),
                           missing=int(emb.isna().sum()))
    if "Survived" in df.columns:
        rep["Survived"] = dict(weird=0, invalid=int((~df["Survived"].isin([0, 1])).sum()), missing=0)
    return rep


# 清洗规则说明（报告"逐列清洗表"直接引用）
RULES = {
    "Pclass": ("文字写法 First/Third 映射为 1/3；0、4 属舱位代码之外，判为非法→缺失→按 train 众数 3 填补",
               "舱位是等级变量，1/2/3 之外的取值无法与任何舱位对应；众数填补不引入虚假的中间等级"),
    "Sex": ("统一小写、去空格，man/woman/M/F 等同义词归并为 male/female",
            "性别是强预测特征，别名写法必须在编码前合并，否则 one-hot 会撕裂同一类别"),
    "Age": ("仅保留 (0,100] 岁；负值、999、150 判为非法→缺失；缺失按 Pclass×Sex 组内中位数填补，"
            "组内仍缺用全局中位数",
            "负年龄与 150/999 岁不可能存在；年龄缺失与舱位强相关，故按舱位×性别分组填补，"
            "比全局均值更贴近真实分布"),
    "SibSp": ("仅保留 0–8；-1、20、99 判为非法→缺失→按 train 中位数 0 填补",
              "原始数据最大同胞数 8；越界值更像占位符而非真实家庭规模"),
    "Parch": ("仅保留 0–6；-1、20、99 判为非法→缺失→按 train 中位数 0 填补",
              "原始数据父母/子女数最大 6；99 明显是占位符"),
    "Fare": ("仅保留 [0,600]；负值与 9999 判为非法→缺失→按 Pclass 组内中位数填补；0 票价保留",
             "票价非负，512.33 为历史最高；0 在原始数据中存在（免票/随行），不应删除"),
    "Cabin": ("提取首字母得到甲板层 A–G；'UNKNOWN'、'T' 等非法值→缺失→统一记为 U；多舱位取首个",
              "舱位号过细（89 个取值）无法直接编码，甲板层更能反映社会阶层；缺失本身有信息量，"
              "保留为独立类别 U 而不是删列"),
    "Embarked": ("统一小写与全称(Southampton/Cherbourg/Queenstown)→S/C/Q；'X' 判为非法→缺失→"
                 "按 train 众数 S 填补",
                 "登船港只有三个，全称与小写是录入不一致；X 无法对应任何港口"),
    "Survived": ("只允许 0/1；本数据无异常", "标签列，不做任何改动"),
}


# --------------------------------------------------------------------------
# 2. 清洗
# --------------------------------------------------------------------------
def fit_fill_params(tr: pd.DataFrame) -> dict:
    """所有填充参数只在 train 上估计。"""
    age = pd.to_numeric(tr["Age"], errors="coerce")
    age = age.where((age > AGE_MIN) & (age <= AGE_MAX))
    pc = pd.to_numeric(_norm_text(tr["Pclass"]), errors="coerce")
    pc = pc.where(pc.isin([1, 2, 3])).fillna(_norm_text(tr["Pclass"]).map(PCLASS_MAP))
    tmp = pd.DataFrame({"Pclass": pc, "Sex": _norm_text(tr["Sex"]).map(SEX_MAP), "Age": age})
    grp = tmp.groupby(["Pclass", "Sex"], dropna=True)["Age"].median()
    fare = pd.to_numeric(tr["Fare"], errors="coerce")
    fare = fare.where((fare >= 0) & (fare <= FARE_MAX))
    fare_by_pc = fare.groupby(pc).median()
    return {
        "Pclass": int(pc.mode().iloc[0]),
        "Sex": "male",
        "age_median": float(age.median()),
        "age_group_median": {f"{int(k[0])}|{k[1]}": float(v) for k, v in grp.items()},
        "SibSp": 0,
        "Parch": 0,
        "fare_median": float(fare.median()),
        "fare_pclass_median": {int(k): float(v) for k, v in fare_by_pc.items()},
        "Embarked": "S",
    }


def clean_split(df: pd.DataFrame, fill: dict) -> pd.DataFrame:
    """按统一规则清洗一份数据；fill 为 train 上估计出的填充参数。"""
    out = df.copy()

    pc = _norm_text(out["Pclass"])
    pc_num = pd.to_numeric(pc, errors="coerce").where(lambda s: s.isin([1, 2, 3]))
    pc_num = pc_num.fillna(pc.map(PCLASS_MAP))
    out["Pclass"] = pc_num.fillna(fill["Pclass"]).astype(int)

    out["Sex"] = _norm_text(out["Sex"]).map(SEX_MAP).fillna(fill["Sex"])

    age = pd.to_numeric(out["Age"], errors="coerce")
    age = age.where((age > AGE_MIN) & (age <= AGE_MAX))
    grp_key = out["Pclass"].astype(str) + "|" + out["Sex"]
    age = age.fillna(grp_key.map(fill["age_group_median"])).fillna(fill["age_median"])
    out["Age"] = age.astype(float)

    for col, hi in (("SibSp", SIBSP_MAX), ("Parch", PARCH_MAX)):
        v = pd.to_numeric(out[col], errors="coerce")
        out[col] = v.where((v >= 0) & (v <= hi)).fillna(fill[col]).astype(int)

    fare = pd.to_numeric(out["Fare"], errors="coerce")
    fare = fare.where((fare >= 0) & (fare <= FARE_MAX))
    fare = fare.fillna(out["Pclass"].map(fill["fare_pclass_median"])).fillna(fill["fare_median"])
    out["Fare"] = fare.astype(float)

    cab = out["Cabin"].astype("string").str.strip().str.upper()
    deck = cab.str.extract(r"^([A-G])\s*\d")[0].fillna(cab.str.extract(r"^([A-G])\b")[0])
    out["Deck"] = deck.fillna("U")

    out["Embarked"] = _norm_text(out["Embarked"]).map(EMBARK_MAP).fillna(fill["Embarked"])
    return out


# --------------------------------------------------------------------------
# 3. 特征工程
# --------------------------------------------------------------------------
DECK_GROUP = {"A": "ABC", "B": "ABC", "C": "ABC", "D": "DE", "E": "DE",
              "F": "FG", "G": "FG", "U": "U"}

FEATURE_DOC = [
    ("Age", "数值", "分组中位数填补后直接入模，标准化后使用", "生存率与年龄呈非线性关系（儿童与老人更高）"),
    ("Fare_log", "数值", "log1p(Fare) 压缩长尾", "票价右偏严重（0–512），取对数后 KNN 的欧氏距离才不被极端值主导"),
    ("FamilySize", "数值", "SibSp + Parch + 1", "家庭规模是已知的强特征：1 人、2–4 人、5 人以上生存率差异大"),
    ("IsAlone", "0/1", "FamilySize == 1", "独行乘客与家庭乘客的逃生行为不同，单独给出可增强可分性"),
    ("FarePerPerson_log", "数值", "log1p(Fare / FamilySize)", "票价是整张票的价格，按人数摊薄后更接近个人消费能力"),
    ("Sex_male", "0/1", "Sex == male", "女性优先登救生艇，是单个信息量最大的特征"),
    ("Pclass_1/2/3", "one-hot", "三个舱位各一列（全 one-hot，不丢参照）", "舱位是名义变量，1/2/3 的数值大小虽有等级含义，但 one-hot 让 KNN 的距离更可控"),
    ("Embarked_C/Q", "one-hot", "以 S 为参照，保留 C、Q 两列", "登船港与舱位高度相关，保留两列可避免共线冗余"),
    ("HasCabin", "0/1", "Deck != 'U'", "是否有舱位记录本身就是阶层/票种的代理变量"),
    ("Deck_ABC/DE/FG", "one-hot", "甲板层按上/中/下三组归并，U 为参照", "A/B/C 为上等舱区，D/E 中等，F/G 下等；细分到单个字母会导致样本过少"),
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """由清洗后的原始列构造模型输入矩阵（未标准化）。"""
    f = pd.DataFrame(index=df.index)
    f["Age"] = df["Age"]
    f["Fare_log"] = np.log1p(df["Fare"])
    family = df["SibSp"] + df["Parch"] + 1
    f["FamilySize"] = family
    f["IsAlone"] = (family == 1).astype(int)
    f["FarePerPerson_log"] = np.log1p(df["Fare"] / family)
    f["Sex_male"] = (df["Sex"] == "male").astype(int)
    for c in (1, 2, 3):
        f[f"Pclass_{c}"] = (df["Pclass"] == c).astype(int)
    for c in ("C", "Q"):
        f[f"Embarked_{c}"] = (df["Embarked"] == c).astype(int)
    f["HasCabin"] = (df["Deck"] != "U").astype(int)
    deck_g = df["Deck"].map(DECK_GROUP)
    for c in ("ABC", "DE", "FG"):
        f[f"Deck_{c}"] = (deck_g == c).astype(int)
    return f


@dataclass
class Standardizer:
    mean: np.ndarray = field(default=None)
    std: np.ndarray = field(default=None)

    def fit(self, X: np.ndarray) -> "Standardizer":
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0, ddof=0)
        self.std[self.std < 1e-12] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std


def load_raw():
    tr = pd.read_csv(TRAIN_CSV)
    te = pd.read_csv(TEST_CSV)
    gt = pd.read_csv(GT_CSV)
    return tr, te, gt


def make_dataset():
    """完整流程：读取 → 检测 → 清洗 → 特征 → 标准化（train 拟合）。"""
    tr_raw, te_raw, gt = load_raw()
    fill = fit_fill_params(tr_raw)
    tr = clean_split(tr_raw, fill)
    te = clean_split(te_raw, fill)

    Ftr = build_features(tr)
    Fte = build_features(te)
    scaler = Standardizer().fit(Ftr.to_numpy(float))
    Xtr, Xte = scaler.transform(Ftr.to_numpy(float)), scaler.transform(Fte.to_numpy(float))
    ytr = tr["Survived"].to_numpy(int)
    yte = gt["Survived"].to_numpy(int)
    assert len(te) == len(yte) == 446, (len(te), len(yte))
    return dict(tr=tr, te=te, Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte,
                feature_names=list(Ftr.columns), scaler=scaler, fill=fill,
                raw_tr=tr_raw, raw_te=te_raw,
                issues=dict(train=detect_issues(tr_raw), test=detect_issues(te_raw)))


# --------------------------------------------------------------------------
# 4. 手写 KNN
# --------------------------------------------------------------------------
class KNN:
    """暴力搜索 KNN：欧氏距离、多数投票、按距离加权打破平票。"""

    def __init__(self, k: int = 5):
        self.k = k

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.X_ = np.ascontiguousarray(X, dtype=np.float64)
        self.y_ = np.asarray(y, dtype=np.int64)
        self.xx_ = (self.X_ ** 2).sum(axis=1)
        return self

    def predict(self, Xq: np.ndarray):
        Q = np.ascontiguousarray(Xq, dtype=np.float64)
        qq = (Q ** 2).sum(axis=1)[:, None]
        d2 = qq + self.xx_[None, :] - 2.0 * (Q @ self.X_.T)
        np.maximum(d2, 0.0, out=d2)
        idx = np.argpartition(d2, self.k - 1, axis=1)[:, : self.k]
        rows = np.arange(Q.shape[0])[:, None]
        dk = d2[rows, idx]
        order = np.argsort(dk, axis=1)
        idx = np.take_along_axis(idx, order, axis=1)
        votes = self.y_[idx]
        prob = votes.mean(axis=1)
        return (prob >= 0.5).astype(int), prob


# --------------------------------------------------------------------------
# 5. 手写 MLP（numpy）
# --------------------------------------------------------------------------
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


class MLP:
    """全连接网络：输入 → [ReLU 隐藏层...] → 1 个 Sigmoid 输出，二元交叉熵损失。"""

    def __init__(self, n_in: int, hidden=(16,), lr=0.01, seed=RANDOM_SEED):
        rng = np.random.default_rng(seed)
        dims = [n_in, *hidden, 1]
        self.W, self.b = [], []
        for i in range(len(dims) - 1):
            scale = np.sqrt(2.0 / dims[i])          # He 初始化，适配 ReLU
            self.W.append(rng.normal(0.0, scale, size=(dims[i], dims[i + 1])))
            self.b.append(np.zeros(dims[i + 1]))
        self.lr = lr
        self.history = {"loss": [], "train_acc": []}

    def forward(self, X):
        acts = [X]
        a = X
        for i in range(len(self.W) - 1):
            a = np.maximum(0.0, a @ self.W[i] + self.b[i])   # ReLU
            acts.append(a)
        p = sigmoid(a @ self.W[-1] + self.b[-1])
        acts.append(p)
        return p, acts

    def loss(self, X, y):
        p = np.clip(self.forward(X)[0], 1e-9, 1 - 1e-9)
        yy = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        return float(-np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p)))

    def _backward(self, X, y):
        p, acts = self.forward(X)
        n = X.shape[0]
        delta = (p - y[:, None]) / n            # dL/dlogit：BCE + Sigmoid 化简
        gW = [None] * len(self.W)
        gb = [None] * len(self.b)
        for layer in range(len(self.W) - 1, -1, -1):
            gW[layer] = acts[layer].T @ delta
            gb[layer] = delta.sum(axis=0)
            if layer > 0:
                delta = (delta @ self.W[layer].T) * (acts[layer] > 0)   # ReLU 导数
        return gW, gb

    def fit(self, X, y, epochs=300, batch_size=32, seed=RANDOM_SEED, verbose=False):
        rng = np.random.default_rng(seed)
        n = X.shape[0]
        for ep in range(epochs):
            order = rng.permutation(n)
            for s in range(0, n, batch_size):
                idx = order[s:s + batch_size]
                gW, gb = self._backward(X[idx], y[idx])
                for l in range(len(self.W)):
                    self.W[l] -= self.lr * gW[l]
                    self.b[l] -= self.lr * gb[l]
            p = self.forward(X)[0]
            pc = np.clip(p, 1e-9, 1 - 1e-9)
            yy = np.asarray(y, dtype=np.float64).reshape(-1, 1)
            loss = float(-np.mean(yy * np.log(pc) + (1 - yy) * np.log(1 - pc)))
            self.history["loss"].append(loss)
            self.history["train_acc"].append(float((((p >= 0.5).astype(int)) == yy).mean()))
            if verbose and (ep + 1) % 50 == 0:
                print(f"  epoch {ep+1:3d}  loss={loss:.4f}  train_acc={self.history['train_acc'][-1]:.4f}")
        return self

    def predict_proba(self, X):
        return self.forward(X)[0].ravel()

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


# --------------------------------------------------------------------------
# 6. 评价指标与交叉验证
# --------------------------------------------------------------------------
def confusion(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return tn, fp, fn, tp


def metrics(y, pred, prob):
    tn, fp, fn, tp = confusion(y, pred)
    acc = (tp + tn) / len(y)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    order = np.argsort(-prob)
    yy = y[order]
    tp_c = np.cumsum(yy)
    fp_c = np.cumsum(1 - yy)
    tpr = np.concatenate([[0], tp_c / max(yy.sum(), 1)])
    fpr = np.concatenate([[0], fp_c / max((1 - yy).sum(), 1)])
    auc = float(np.trapezoid(tpr, fpr))
    return dict(acc=float(acc), precision=float(prec), recall=float(rec), f1=float(f1),
                auc=auc, tn=tn, fp=fp, fn=fn, tp=tp)


def stratified_folds(y, n_folds=5, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(n_folds)]
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        for i, j in enumerate(idx):
            folds[i % n_folds].append(j)
    return [np.array(sorted(f)) for f in folds]


def cv_accuracy(make_model, X, y, n_folds=5, seed=RANDOM_SEED):
    folds = stratified_folds(y, n_folds, seed)
    accs = []
    for f in folds:
        mask = np.ones(len(y), dtype=bool)
        mask[f] = False
        m = make_model()
        m.fit(X[mask], y[mask])
        out = m.predict(X[f])
        pred = out[0] if isinstance(out, tuple) else out
        accs.append(float((pred == y[f]).mean()))
    return float(np.mean(accs)), float(np.std(accs)), accs


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")
