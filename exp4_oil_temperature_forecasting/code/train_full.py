import os, time, json, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

parser = argparse.ArgumentParser()
parser.add_argument('--epochs', type=int, default=30)
parser.add_argument('--hidden', type=int, default=128)
parser.add_argument('--layers', type=int, default=2)
parser.add_argument('--batch', type=int, default=256)
parser.add_argument('--lr', type=float, default=2e-3)
parser.add_argument('--wd', type=float, default=1e-4)
parser.add_argument('--dropout', type=float, default=0.1)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--threads', type=int, default=12)
parser.add_argument('--save', type=str, default=r'D:\deepseek harness_workplace\gru_full.pt')
args = parser.parse_args()
torch.set_num_threads(args.threads)
torch.manual_seed(args.seed); np.random.seed(args.seed)

DATA = r'D:\学生包'
tx = np.load(os.path.join(DATA, 'train_x.npy')).astype(np.float32)
ty = np.load(os.path.join(DATA, 'train_y.npy')).astype(np.float32)
print('loaded', tx.shape, ty.shape, flush=True)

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
mu = X.reshape(-1, C).mean(0); sd = X.reshape(-1, C).std(0) + 1e-6
X = (X - mu) / sd
ymu = float(ty.mean()); ysd = float(ty.std())
print('features', X.shape, 'target mean/std', ymu, ysd, flush=True)

Xt = torch.from_numpy(X); Yt = torch.from_numpy(((ty - ymu) / ysd).astype(np.float32))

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
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
spe = (len(Xt) + args.batch - 1) // args.batch
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                           steps_per_epoch=spe, pct_start=0.15,
                                           div_factor=10, final_div_factor=50)
t0 = time.time(); hist = []
for epoch in range(1, args.epochs + 1):
    model.train(); perm = torch.randperm(len(Xt)); tot = 0.0
    for i in range(0, len(perm), args.batch):
        b = perm[i:i+args.batch]
        opt.zero_grad(set_to_none=True)
        loss = F.l1_loss(model(Xt[b]), Yt[b])
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        tot += float(loss.item()) * len(b)
    hist.append(dict(epoch=epoch, loss=tot/len(Xt)))
    print(f'epoch {epoch:3d} trainL1norm {tot/len(Xt):.5f} lr {sched.get_last_lr()[0]:.2e} time {time.time()-t0:.0f}s', flush=True)

state = {k: v.detach().clone() for k, v in model.state_dict().items()}
torch.save({'state': state, 'args': vars(args), 'mu': mu, 'sd': sd,
            'ymu': ymu, 'ysd': ysd, 'C': C, 'hist': hist, 'all_data': True}, args.save)
print('saved', args.save, 'time', time.time()-t0, flush=True)
with open(args.save + '.json', 'w') as f:
    json.dump(hist, f, indent=1)
