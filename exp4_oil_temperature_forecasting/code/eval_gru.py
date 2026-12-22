import argparse, torch, torch.nn as nn, numpy as np, json, time, os

p = argparse.ArgumentParser()
p.add_argument('--ckpt', default=r'D:\deepseek harness_workplace\gru_h128.pt')
p.add_argument('--threads', type=int, default=8)
args = p.parse_args()
torch.set_num_threads(args.threads)

ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
a = ck['args']
mu = np.asarray(ck['mu'], dtype=np.float32)
sd = np.asarray(ck['sd'], dtype=np.float32)
ymu = float(ck['ymu']); ysd = float(ck['ysd']); C = int(ck['C'])

DATA = r'D:\学生包'
tx = np.load(os.path.join(DATA, 'train_x.npy')).astype(np.float32)
ty = np.load(os.path.join(DATA, 'train_y.npy')).astype(np.float32)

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
    def __init__(self, c, hidden, layers, dropout):
        super().__init__()
        self.gru = nn.GRU(c, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden + c, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
    def forward(self, x):
        h, _ = self.gru(x)
        return self.head(torch.cat([h[:, 72:, :], x[:, 72:, :]], dim=-1)).squeeze(-1)

model = Net(C, a['hidden'], a['layers'], a['dropout'])
model.load_state_dict(ck['state'])
model.eval()

iva = ck['val_indices']
X = (features(tx[iva]) - mu) / sd
Y = ty[iva]
with torch.no_grad():
    preds = []
    for i in range(0, len(X), 256):
        xb = torch.from_numpy(X[i:i+256].astype(np.float32))
        preds.append(model(xb).numpy())
pred = np.concatenate(preds, axis=0) * ysd + ymu
res = pred - Y
print('val MAE', np.abs(res).mean(), 'RMSE', np.sqrt((res**2).mean()))
print('per-horizon MAE (first 10, then every 10):')
print(np.round(np.abs(res).mean(0)[:10], 4))
print(np.round(np.abs(res).mean(0)[10::10], 4))
print('min/max per-step mae', np.abs(res).mean(0).min(), np.abs(res).mean(0).max())
per_sample = np.abs(res).mean(1)
print('per-sample MAE mean/std/percentiles', per_sample.mean(), per_sample.std(),
      np.percentile(per_sample, [1, 5, 25, 50, 75, 95, 99]))
# error correlation with y level / step
print('error by sample y mean decile:')
qn = np.quantile(Y.mean(1), np.linspace(0,1,11))
for k in range(10):
    lo, hi = qn[k], qn[k+1]
    if k == 9: mask = (Y.mean(1) >= lo) & (Y.mean(1) <= hi)
    else: mask = (Y.mean(1) >= lo) & (Y.mean(1) < hi)
    print(k, round(lo,2), round(hi,2), round(float(np.abs(res[mask]).mean()),4), int(mask.sum()))
# residual autocorrelation along horizon
for lag in [1,2,3,5,10,20,50]:
    print('resid autocorr', lag, float(np.corrcoef(res[:,:-lag].ravel(), res[:,lag:].ravel())[0,1]))
# check target noise scale: second difference std, etc.
d1 = np.diff(Y, axis=1)
d2 = np.diff(Y, n=2, axis=1)
print('target diff1 mean/std', d1.mean(), d1.std(), 'diff2', d2.mean(), d2.std())
print('pred range', pred.min(), pred.max(), 'target range', Y.min(), Y.max())
np.save(args.ckpt + '.valpred.npy', pred)
