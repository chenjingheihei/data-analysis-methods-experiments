import os, sys, time, json, argparse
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
parser.add_argument('--bidir', action='store_true')
parser.add_argument('--save', type=str, default='gru_best.pt')
args = parser.parse_args()

torch.set_num_threads(args.threads)
torch.manual_seed(args.seed)
np.random.seed(args.seed)

DATA = r'D:\学生包'
tx = np.load(os.path.join(DATA, 'train_x.npy')).astype(np.float32)
ty = np.load(os.path.join(DATA, 'train_y.npy')).astype(np.float32)
vx = np.load(os.path.join(DATA, 'test_x.npy')).astype(np.float32)
print('loaded', tx.shape, ty.shape, vx.shape, flush=True)

def cum_mode(X):
    m = np.ones((X.shape[0], X.shape[1]), dtype=np.float32)
    m[:, 0] = np.where(X[:, 0, 4] != 0, X[:, 0, 4], 1)
    for t in range(1, X.shape[1]):
        m[:, t] = np.where(X[:, t, 4] != 0, X[:, t, 4], m[:, t - 1])
    return m

def features(X):
    raw = X.astype(np.float32)
    M = cum_mode(X)[..., None]
    v1 = raw[..., 0:1]
    v2 = raw[..., 1:2]
    v3 = raw[..., 2:3]
    v4 = raw[..., 3:4]
    v6 = raw[..., 5:6]
    # deterministic physics-inspired interactions only from that sample's inputs
    eff_load_mult = v1 * (1.0 + v3)
    eff_load_add = v1 + v3
    load_mode = v1 * M
    aux_mode = v6 * M
    cool_amb = v2 * v4
    t = np.broadcast_to(np.linspace(-1, 1, X.shape[1], dtype=np.float32)[None, :, None],
                        (X.shape[0], X.shape[1], 1))
    fut = np.broadcast_to((np.arange(X.shape[1]) >= 72).astype(np.float32)[None, :, None],
                          (X.shape[0], X.shape[1], 1))
    return np.concatenate([raw, M, eff_load_mult, eff_load_add, load_mode,
                           aux_mode, cool_amb, t, fut], axis=2)

X = features(tx)
VX = features(vx)
n, T, C = X.shape
print('features', X.shape, VX.shape, flush=True)

itr, iva = train_test_split(np.arange(n), test_size=0.2, random_state=42)
mu = X[itr].reshape(-1, C).mean(0)
sd = X[itr].reshape(-1, C).std(0) + 1e-6
X = (X - mu) / sd
VX = (VX - mu) / sd
ymu = float(ty[itr].mean())
ysd = float(ty[itr].std())
print('target mean/std', ymu, ysd, flush=True)

Xtr = torch.from_numpy(X[itr])
Xva = torch.from_numpy(X[iva])
Ytr = torch.from_numpy(((ty[itr] - ymu) / ysd).astype(np.float32))
Yva = torch.from_numpy(((ty[iva] - ymu) / ysd).astype(np.float32))

class Net(nn.Module):
    def __init__(self, c, hidden, layers, dropout, bidir=False):
        super().__init__()
        self.bidir = bidir
        self.gru = nn.GRU(c, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0,
                          bidirectional=bidir)
        hdim = hidden * (2 if bidir else 1)
        self.head = nn.Sequential(
            nn.Linear(hdim + c, hdim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hdim, 1),
        )

    def forward(self, x):
        h, _ = self.gru(x)
        hf = h[:, 72:, :]
        xf = x[:, 72:, :]
        out = self.head(torch.cat([hf, xf], dim=-1)).squeeze(-1)
        return out

model = Net(C, args.hidden, args.layers, args.dropout, args.bidir)
nparams = sum(p.numel() for p in model.parameters())
print('params', nparams, flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
steps_per_epoch = (len(itr) + args.batch - 1) // args.batch
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                           steps_per_epoch=steps_per_epoch, pct_start=0.15,
                                           div_factor=10, final_div_factor=50)
best = float('inf')
best_epoch = -1
best_state = None
hist = []
t0 = time.time()
for epoch in range(1, args.epochs + 1):
    model.train()
    perm = torch.randperm(len(itr))
    total_loss = 0.0
    for i in range(0, len(perm), args.batch):
        b = perm[i:i + args.batch]
        xb = Xtr[b]
        yb = Ytr[b]
        opt.zero_grad(set_to_none=True)
        pred = model(xb)
        loss = F.l1_loss(pred, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        total_loss += float(loss.item()) * len(b)
    model.eval()
    with torch.no_grad():
        pv = []
        for i in range(0, len(iva), 512):
            pv.append(model(Xva[i:i + 512]))
        pv = torch.cat(pv, dim=0)
        mae_norm = float((pv - Yva).abs().mean().item())
        mae = mae_norm * ysd
        rmse = float(torch.sqrt(((pv - Yva) ** 2).mean()).item()) * ysd
    hist.append(dict(epoch=epoch, loss=total_loss / len(itr), val_mae=mae, val_rmse=rmse))
    print(f'epoch {epoch:3d} trainL1norm {total_loss/len(itr):.4f} valMAE {mae:.4f} '
          f'valRMSE {rmse:.4f} lr {sched.get_last_lr()[0]:.2e} time {time.time()-t0:.0f}s', flush=True)
    if mae < best:
        best = mae
        best_epoch = epoch
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        torch.save({'state': best_state, 'args': vars(args), 'mu': mu, 'sd': sd,
                    'ymu': ymu, 'ysd': ysd, 'C': C, 'best_mae': best,
                    'best_epoch': best_epoch, 'val_indices': iva,
                    'hist': hist}, args.save)
    if epoch - best_epoch >= args.patience:
        print('early stop', flush=True)
        break

print('BEST', best, 'epoch', best_epoch, 'total time', time.time() - t0, flush=True)
with open(args.save + '.json', 'w') as f:
    json.dump(hist, f, indent=1)
