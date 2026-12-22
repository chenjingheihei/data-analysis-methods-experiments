"""Fine-tune an ImageNet-pretrained ResNet on the 378-image long-tailed subset.

CPU-friendly recipe: 128 px bicubic upsampling, RandAugment + RandomResizedCrop +
flip + random erasing, label smoothing, mixup, class-balanced loss weights,
AdamW with layer-wise LR decay and a cosine schedule.

    python finetune.py --arch resnet18 --res 128 --epochs 70 --fold 0
    python finetune.py --arch resnet18 --res 128 --epochs 70 --fold all   # full data
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as M
import torchvision.transforms.v2 as T
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(__file__))
from common import load_data  # noqa: E402

OUT = r"D:\deepseek harness_workplace\cifar_longtail"
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
torch.set_num_threads(8)

ARCHS = {
    "resnet18": (M.resnet18, M.ResNet18_Weights.IMAGENET1K_V1),
    "resnet34": (M.resnet34, M.ResNet34_Weights.IMAGENET1K_V1),
    "efficientnet_b0": (M.efficientnet_b0, M.EfficientNet_B0_Weights.IMAGENET1K_V1),
}


class ImgDS(Dataset):
    def __init__(self, X, y, res, train):
        self.X, self.y = X, y
        self.train = train
        if train:
            self.tf = T.Compose([
                T.RandomResizedCrop(res, scale=(0.55, 1.0), ratio=(0.85, 1.18),
                                    antialias=True),
                T.RandomHorizontalFlip(),
                T.RandAugment(num_ops=2, magnitude=9),
                T.ToDtype(torch.float32, scale=True),
                T.Normalize(MEAN, STD),
                T.RandomErasing(p=0.25, scale=(0.02, 0.2)),
            ])
        else:
            self.tf = T.Compose([
                T.Resize((res, res), antialias=True),
                T.ToDtype(torch.float32, scale=True),
                T.Normalize(MEAN, STD),
            ])

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = torch.from_numpy(self.X[i].transpose(2, 0, 1).copy())
        return self.tf(x), int(self.y[i])


def build(arch):
    fn, w = ARCHS[arch]
    m = fn(weights=w)
    d = m.fc.in_features if hasattr(m, "fc") else m.classifier[-1].in_features
    if hasattr(m, "fc"):
        m.fc = nn.Linear(d, 10)
    else:
        m.classifier[-1] = nn.Linear(d, 10)
    return m


@torch.no_grad()
def predict(model, X, res, bs=64, tta=True):
    model.eval()
    ds = ImgDS(X, np.zeros(len(X), dtype=int), res, train=False)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
    out = []
    for xb, _ in dl:
        p = torch.softmax(model(xb), 1)
        if tta:
            p = 0.5 * (p + torch.softmax(model(torch.flip(xb, dims=[3])), 1))
        out.append(p.numpy())
    return np.concatenate(out, 0)


def class_weights(y, beta):
    c = np.bincount(y, minlength=10).astype(np.float64)
    w = (1.0 / np.maximum(c, 1)) ** beta
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=70)
    ap.add_argument("--fold", default="0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--wbeta", type=float, default=0.5)
    ap.add_argument("--mixup", type=float, default=0.2)
    ap.add_argument("--ls", type=float, default=0.1)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    Xtr, y, Xte, te_ids = load_data()
    from sklearn.model_selection import StratifiedKFold
    if args.fold == "all":
        tr_idx = np.arange(len(y))
        va_idx = np.array([], dtype=int)
    else:
        f = int(args.fold)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        tr_idx, va_idx = list(skf.split(np.zeros(len(y)), y))[f]

    torch.manual_seed(args.seed + 100 * (0 if args.fold == "all" else int(args.fold)))
    np.random.seed(args.seed)

    ds = ImgDS(Xtr[tr_idx], y[tr_idx], args.res, train=True)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=0, drop_last=True)

    model = build(args.arch)
    w = class_weights(y[tr_idx], args.wbeta)

    # layer-wise LR: backbone gets lr*0.1, head gets lr
    head_params = list(model.fc.parameters()) if hasattr(model, "fc") else \
        list(model.classifier[-1].parameters())
    head_ids = {id(p) for p in head_params}
    groups = [
        {"params": [p for p in model.parameters() if id(p) not in head_ids],
         "lr": args.lr * 0.1},
        {"params": head_params, "lr": args.lr},
    ]
    opt = torch.optim.AdamW(groups, weight_decay=args.wd)
    steps = max(1, len(dl)) * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[args.lr * 0.1, args.lr], total_steps=steps, pct_start=0.15)

    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=args.ls)

    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        tot, nb = 0.0, 0
        for xb, yb in dl:
            if args.mixup > 0 and np.random.rand() < 0.5:
                lam = float(np.random.beta(args.mixup, args.mixup))
                perm = torch.randperm(xb.size(0))
                xb2, yb2 = xb[perm], yb[perm]
                out = model(torch.cat([xb, xb2], 0))
                loss = (lam * crit(out[:xb.size(0)], yb)
                        + (1 - lam) * crit(out[xb.size(0):], yb2))
            else:
                out = model(xb)
                loss = crit(out, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += float(loss.detach())
            nb += 1
        if (ep + 1) % 10 == 0 or ep == args.epochs - 1:
            msg = f"[{args.arch} f{args.fold} ep{ep+1}/{args.epochs}] loss={tot/nb:.4f} " \
                  f"{time.time()-t0:.0f}s"
            if len(va_idx):
                p = predict(model, Xtr[va_idx], args.res).argmax(1)
                msg += f" val_acc={(p == y[va_idx]).mean():.3f}"
            print(msg, flush=True)
        else:
            print(f"  ep{ep+1} loss={tot/nb:.3f}", end="\r", flush=True)

    res = {"arch": args.arch, "res": args.res, "fold": str(args.fold),
           "seed": args.seed, "epochs": args.epochs}
    if len(va_idx):
        pv = predict(model, Xtr[va_idx], args.res)
        res["va_idx"] = va_idx
        res["va_probs"] = pv
        p = pv.argmax(1)
        print(f"FINAL val_acc={(p == y[va_idx]).mean():.4f}", flush=True)
    pt = predict(model, Xte, args.res)
    res["te_probs"] = pt
    tag = args.tag or f"{args.arch}_{args.res}"
    np.savez_compressed(os.path.join(OUT, "cache", f"ft_{tag}_f{args.fold}_s{args.seed}.npz"),
                        **{k: v for k, v in res.items()})
    print(json.dumps({k: v for k, v in res.items()
                      if not isinstance(v, np.ndarray)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
