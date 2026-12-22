"""Extract transfer features from ImageNet-pretrained backbones.

32x32 images are bicubic-upsampled to the backbone's working resolution.
Features are global-average-pooled penultimate activations, averaged over a
small TTA ensemble (identity / hflip / shifts / zooms) after per-view L2
normalisation.  Results are cached per (backbone, resolution).

Usage:  python extract.py resnet18 128
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.models as M

sys.path.insert(0, os.path.dirname(__file__))
from common import load_data  # noqa: E402

OUT = r"D:\deepseek harness_workplace\cifar_longtail"
CACHE = os.path.join(OUT, "cache")
os.makedirs(CACHE, exist_ok=True)
torch.set_num_threads(8)

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build(name):
    table = {
        "resnet18": (M.resnet18, M.ResNet18_Weights.IMAGENET1K_V1),
        "resnet34": (M.resnet34, M.ResNet34_Weights.IMAGENET1K_V1),
        "resnet50": (M.resnet50, M.ResNet50_Weights.IMAGENET1K_V2),
        "efficientnet_b0": (M.efficientnet_b0, M.EfficientNet_B0_Weights.IMAGENET1K_V1),
        "mobilenet_v3_large": (M.mobilenet_v3_large,
                               M.MobileNet_V3_Large_Weights.IMAGENET1K_V2),
        "densenet121": (M.densenet121, M.DenseNet121_Weights.IMAGENET1K_V1),
        "convnext_tiny": (M.convnext_tiny, M.ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
        "vit_b_16": (M.vit_b_16, M.ViT_B_16_Weights.IMAGENET1K_V1),
        "swin_t": (M.swin_t, M.Swin_T_Weights.IMAGENET1K_V1),
    }
    fn, w = table[name]
    m = fn(weights=w)
    m.eval()
    return m


def forward_features(model, name, x):
    """Return the pre-logits feature map / vector, flattened per image."""
    if name.startswith("resnet"):
        f = model.conv1(x)
        f = model.bn1(f)
        f = model.relu(f)
        f = model.maxpool(f)
        f = model.layer1(f)
        f = model.layer2(f)
        f = model.layer3(f)
        f = model.layer4(f)
        return F.adaptive_avg_pool2d(f, 1).flatten(1)
    if name.startswith("efficientnet") or name.startswith("mobilenet"):
        f = model.features(x)
        return F.adaptive_avg_pool2d(f, 1).flatten(1)
    if name.startswith("densenet"):
        f = model.features(x)
        f = F.relu(f, inplace=True)
        return F.adaptive_avg_pool2d(f, 1).flatten(1)
    if name == "convnext_tiny":
        f = model.features(x)
        return F.adaptive_avg_pool2d(f, 1).flatten(1)
    if name == "vit_b_16":
        f = model._process_input(x)
        n = f.shape[0]
        f = torch.cat([model.class_token.expand(n, -1, -1), f], dim=1)
        f = model.encoder(f)
        return f[:, 0]
    if name == "swin_t":
        f = model.features(x)
        f = model.norm(f)
        f = f.mean(dim=1)
        return f
    raise ValueError(name)


def make_views(X, res):
    """Build the TTA view list as float tensors of shape (N,3,res,res)."""
    t = torch.from_numpy(X.transpose(0, 3, 1, 2).copy()).float().div_(255.0)
    views = []

    def prep(z):
        z = F.interpolate(z, size=(res, res), mode="bicubic",
                          align_corners=False, antialias=True)
        return z.clamp(0, 1)

    base = prep(t)
    views.append(("id", base))
    views.append(("flip", torch.flip(base, dims=[3])))
    # translation TTA: reflect-pad 4 px at native res, then crop the requested
    # window; done in native resolution so the shift is a true 2-pixel offset.
    pad = F.pad(t, (4, 4, 4, 4), mode="reflect")
    for dx, dy in [(2, 2), (-2, -2)]:
        crop = pad[:, :, 4 + dy:4 + dy + 32, 4 + dx:4 + dx + 32]
        views.append((f"shift{dx}_{dy}", prep(crop)))
        views.append((f"shift{dx}_{dy}_f", torch.flip(prep(crop), dims=[3])))
    return views


@torch.inference_mode()
def extract(model, name, X, res, bs=64):
    feats = None
    views = make_views(X, res)
    t0 = time.time()
    for vname, v in views:
        out = []
        for i in range(0, len(v), bs):
            xb = (v[i:i + bs] - MEAN) / STD
            f = forward_features(model, name, xb)
            f = F.normalize(f, dim=1)
            out.append(f.numpy())
        fv = np.concatenate(out, 0)
        feats = fv if feats is None else feats + fv
        print(f"    view {vname:14s} done  ({time.time()-t0:.0f}s)", flush=True)
    feats /= len(views)
    feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)
    return feats.astype(np.float32)


def main():
    name = sys.argv[1]
    res = int(sys.argv[2])
    path = os.path.join(CACHE, f"{name}_{res}.npz")
    if os.path.exists(path):
        print("cached:", path)
        return
    Xtr, ytr, Xte, te_ids = load_data()
    model = build(name)
    t0 = time.time()
    print(f"[{name} @ {res}] train", flush=True)
    Ftr = extract(model, name, Xtr, res)
    print(f"[{name} @ {res}] test", flush=True)
    Fte = extract(model, name, Xte, res)
    np.savez_compressed(path, Ftr=Ftr, Fte=Fte, ytr=ytr)
    print(f"saved {path}  dim={Ftr.shape[1]}  {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
