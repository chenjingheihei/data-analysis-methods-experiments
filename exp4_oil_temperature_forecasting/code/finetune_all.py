import os, time, argparse, json
import numpy as np
import torch
import torch.nn as nn

parser = argparse.ArgumentParser()
parser.add_argument('--ckpt', required=True)
parser.add_argument('--loss', choices=['l1', 'l2', 'whiten_l2', 'whiten_l1'], default='l1')
parser.add_argument('--phi', type=float, default=0.8466)
parser.add_argument('--epochs', type=int, default=5)
parser.add_argument('--lr', type=float, default=1e-4)
parser.add_argument('--wd', type=float, default=1e-4)
parser.add_argument('--batch', type=int, default=256)
parser.add_argument('--threads', type=int, default=8)
parser.add_argument('--save', required=True)
parser.add_argument('--seed', type=int, default=0)
args = parser.parse_args()
torch.set_num_threads(args.threads)
torch.manual_seed(args.seed); np.random.seed(args.seed)

ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
a = ck['args']; mu = np.asarray(ck['mu'], dtype=np.float32); sd = np.asarray(ck['sd'], dtype=np.float32)
ymu = float(ck['ymu']); ysd = float(ck['ysd']); C = int(ck['C'])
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

X = (features(tx) - mu) / sd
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

model = Net(C, a['hidden'], a['layers'], a['dropout'], a.get('bidir', False))
model.load_state_dict(ck['state'])
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
spe = (n + args.batch - 1) // args.batch
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                           steps_per_epoch=spe, pct_start=0.15,
                                           div_factor=10, final_div_factor=50)
t0 = time.time(); hist = []
for epoch in range(1, args.epochs + 1):
    model.train(); perm = torch.randperm(n); tot = 0.0
    for i in range(0, len(perm), args.batch):
        b = perm[i:i+args.batch]
        opt.zero_grad(set_to_none=True)
        pred = model(Xt[b]); yb = Yt[b]; r = pred - yb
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
    hist.append(dict(epoch=epoch, train_loss=tot/n))
    print(f'epoch {epoch:3d} train {tot/n:.5f} lr {sched.get_last_lr()[0]:.2e} time {time.time()-t0:.0f}s', flush=True)

state = {k: v.detach().clone() for k, v in model.state_dict().items()}
torch.save({'state': state, 'args': dict(dict(a), **{'finetune_all_loss': args.loss, 'finetune_all_epochs': args.epochs,
                                                      'finetune_all_phi': args.phi}),
            'mu': mu, 'sd': sd, 'ymu': ymu, 'ysd': ysd, 'C': C,
            'hist': hist, 'all_data': True, 'base_ckpt': args.ckpt}, args.save)
print('saved', args.save, 'time', time.time()-t0, flush=True)
