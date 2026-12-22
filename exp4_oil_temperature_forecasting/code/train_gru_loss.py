import os, time, json, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

parser = argparse.ArgumentParser()
parser.add_argument('--epochs', type=int, default=30)
parser.add_argument('--hidden', type=int, default=128)
parser.add_argument('--layers', type=int, default=2)
parser.add_argument('--batch', type=int, default=256)
parser.add_argument('--lr', type=float, default=2e-3)
parser.add_argument('--wd', type=float, default=1e-4)
parser.add_argument('--dropout', type=float, default=0.1)
parser.add_argument('--patience', type=int, default=8)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--threads', type=int, default=12)
parser.add_argument('--loss', choices=['l1', 'l2', 'whiten_l2', 'whiten_l1'], default='l2')
parser.add_argument('--phi', type=float, default=0.8466)
parser.add_argument('--save', type=str, required=True)
args = parser.parse_args()
torch.set_num_threads(args.threads)
torch.manual_seed(args.seed); np.random.seed(args.seed)

tx = np.load(r'D:\学生包\train_x.npy').astype(np.float32)
ty = np.load(r'D:\学生包\train_y.npy').astype(np.float32)
n = len(tx)

def cum_mode(X):
    m = np.ones((X.shape[0], X.shape[1]), dtype=np.float32)
    m[:, 0] = np.where(X[:, 0, 4] != 0, X[:, 0, 4], 1)
    for t in range(1, X.shape[1]):
        m[:, t] = np.where(X[:, t, 4] != 0, X[:, t, 4], m[:, t - 1])
    return m

def features(X):
    raw = X.astype(np.float32); M = cum_mode(X)[..., None]
    v1 = raw[..., 0:1]; v2 = raw[..., 1:2]; v3 = raw[..., 2:3]; v4 = raw[..., 3:4]; v6 = raw[..., 5:6]
    t = np.broadcast_to(np.linspace(-1, 1, X.shape[1], dtype=np.float32)[None, :, None],
                        (X.shape[0], X.shape[1], 1))
    fut = np.broadcast_to((np.arange(X.shape[1]) >= 72).astype(np.float32)[None, :, None],
                          (X.shape[0], X.shape[1], 1))
    return np.concatenate([raw, M, v1*(1.0+v3), v1+v3, v1*M, v6*M, v2*v4, t, fut], axis=2)

X = features(tx); C = X.shape[2]
itr, iva = train_test_split(np.arange(n), test_size=0.2, random_state=42)
mu = X[itr].reshape(-1, C).mean(0); sd = X[itr].reshape(-1, C).std(0) + 1e-6
X = (X - mu) / sd
ymu = float(ty[itr].mean()); ysd = float(ty[itr].std())
Xtr = torch.from_numpy(X[itr]); Xva = torch.from_numpy(X[iva])
Ytr = torch.from_numpy(((ty[itr] - ymu) / ysd).astype(np.float32))
Yva = torch.from_numpy(((ty[iva] - ymu) / ysd).astype(np.float32))
print('features', X.shape, 'target', ymu, ysd, 'loss', args.loss, flush=True)

class Net(nn.Module):
    def __init__(self, c, hidden, layers, dropout, bidir=False):
        super().__init__(); self.bidir = bidir
        self.gru = nn.GRU(c, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0, bidirectional=bidir)
        hd = hidden * (2 if bidir else 1)
        self.head = nn.Sequential(nn.Linear(hd+c, hd), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hd, 1))
    def forward(self, x):
        h, _ = self.gru(x)
        return self.head(torch.cat([h[:, 72:, :], x[:, 72:, :]], dim=-1)).squeeze(-1)

model = Net(C, args.hidden, args.layers, args.dropout, False)
print('params', sum(p.numel() for p in model.parameters()), flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
spe = (len(Xtr) + args.batch - 1) // args.batch
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                           steps_per_epoch=spe, pct_start=0.15,
                                           div_factor=10, final_div_factor=50)
best = float('inf'); best_epoch = -1; best_state = None; hist = []; t0 = time.time()
for epoch in range(1, args.epochs + 1):
    model.train(); perm = torch.randperm(len(Xtr)); tot = 0.0
    for i in range(0, len(perm), args.batch):
        b = perm[i:i+args.batch]
        opt.zero_grad(set_to_none=True)
        pred = model(Xtr[b]); yb = Ytr[b]; r = pred - yb
        if args.loss == 'l1':
            loss = r.abs().mean()
        elif args.loss == 'l2':
            loss = (r * r).mean()
        elif args.loss == 'whiten_l2':
            u = r[:, 1:] - args.phi * r[:, :-1]
            loss = (u * u).mean()
        elif args.loss == 'whiten_l1':
            u = r[:, 1:] - args.phi * r[:, :-1]
            loss = u.abs().mean()
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); tot += float(loss.item()) * len(b)
    model.eval()
    with torch.no_grad():
        pv = []
        for i in range(0, len(Xva), 512): pv.append(model(Xva[i:i+512]))
        pv = torch.cat(pv); mae = float((pv - Yva).abs().mean().item()) * ysd
    hist.append(dict(epoch=epoch, loss=tot/len(Xtr), val_mae=mae))
    print(f'epoch {epoch:3d} train {tot/len(Xtr):.5f} valMAE {mae:.5f} lr {sched.get_last_lr()[0]:.2e} time {time.time()-t0:.0f}s', flush=True)
    if mae < best:
        best = mae; best_epoch = epoch
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        torch.save({'state': best_state, 'args': vars(args), 'mu': mu, 'sd': sd,
                    'ymu': ymu, 'ysd': ysd, 'C': C, 'best_mae': best,
                    'best_epoch': best_epoch, 'val_indices': iva, 'hist': hist}, args.save)
    if epoch - best_epoch >= args.patience:
        print('early stop', flush=True); break
print('BEST', best, 'epoch', best_epoch, 'time', time.time()-t0, flush=True)
with open(args.save + '.json', 'w') as f:
    json.dump(hist, f, indent=1)
