import argparse, csv, os, sys
import numpy as np
import torch
import torch.nn as nn

p = argparse.ArgumentParser()
p.add_argument('--ckpt', nargs='+', required=True)
p.add_argument('--out_csv', default=r'D:\deepseek harness_workplace\sample_submission_gru.csv')
p.add_argument('--out_npy', default=r'D:\deepseek harness_workplace\gru_test_pred.npy')
p.add_argument('--threads', type=int, default=8)
args = p.parse_args()
torch.set_num_threads(args.threads)

DATA = r'D:\学生包'
vx_raw = np.load(os.path.join(DATA, 'test_x.npy')).astype(np.float32)
print('test_x', vx_raw.shape, flush=True)

def cum_mode(X):
    m = np.ones((X.shape[0], X.shape[1]), dtype=np.float32)
    m[:, 0] = np.where(X[:, 0, 4] != 0, X[:, 0, 4], 1)
    for t in range(1, X.shape[1]):
        m[:, t] = np.where(X[:, t, 4] != 0, X[:, t, 4], m[:, t - 1])
    return m

def features(X):
    raw = X.astype(np.float32)
    M = cum_mode(X)[..., None]
    v1 = raw[..., 0:1]; v2 = raw[..., 1:2]; v3 = raw[..., 2:3]; v4 = raw[..., 3:4]; v6 = raw[..., 5:6]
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

class Net(nn.Module):
    def __init__(self, c, hidden, layers, dropout, bidir=False):
        super().__init__()
        self.bidir = bidir
        self.gru = nn.GRU(c, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0,
                          bidirectional=bidir)
        hdim = hidden * (2 if bidir else 1)
        self.head = nn.Sequential(
            nn.Linear(hdim + c, hdim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hdim, 1))
    def forward(self, x):
        h, _ = self.gru(x)
        return self.head(torch.cat([h[:, 72:, :], x[:, 72:, :]], dim=-1)).squeeze(-1)

FEAT_TEST = features(vx_raw)
pred_list = []
for ckpt_path in args.ckpt:
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    a = ck['args']
    mu = np.asarray(ck['mu'], dtype=np.float32)
    sd = np.asarray(ck['sd'], dtype=np.float32)
    ymu = float(ck['ymu']); ysd = float(ck['ysd']); C = int(ck['C'])
    bidir = bool(a.get('bidir', False))
    net = Net(C, a['hidden'], a['layers'], a['dropout'], bidir)
    net.load_state_dict(ck['state'])
    net.eval()
    X = (FEAT_TEST - mu) / sd
    with torch.no_grad():
        ps = []
        for i in range(0, len(X), 256):
            xb = torch.from_numpy(X[i:i + 256])
            ps.append(net(xb).numpy())
    pr = np.concatenate(ps, axis=0) * ysd + ymu
    print('checkpoint', ckpt_path, 'best val', ck.get('best_mae'), 'pred range', float(pr.min()), float(pr.max()), flush=True)
    pred_list.append(pr)

pred = np.mean(pred_list, axis=0)
assert pred.shape == (3389, 96), pred.shape
assert np.isfinite(pred).all()
np.save(args.out_npy, pred)
header = ['sample_id'] + [f'y_step_{i}' for i in range(1, 97)]
with open(args.out_csv, 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(header)
    for i in range(3389):
        w.writerow([i] + [f'{v:.6f}' for v in pred[i]])
print('wrote', args.out_csv, 'mean', float(pred.mean()), 'min', float(pred.min()), 'max', float(pred.max()))
print('CSV rows/cols verified: 3389 x 97')
