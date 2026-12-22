import argparse, numpy as np

p = argparse.ArgumentParser()
p.add_argument('preds', nargs='+')
p.add_argument('--bootstrap', type=int, default=2000)
args = p.parse_args()
ty = np.load(r'D:\学生包\train_y.npy').astype(np.float64)
from sklearn.model_selection import train_test_split
_, iva = train_test_split(np.arange(len(ty)), test_size=0.2, random_state=42)
Y = ty[iva]
P = []
for f in args.preds:
    a = np.load(f).astype(np.float64)
    assert a.shape == Y.shape, (f, a.shape, Y.shape)
    P.append(a)
    print(f, 'MAE', np.abs(a - Y).mean(), 'RMSE', np.sqrt(((a-Y)**2).mean()))
P = np.stack(P)
ens = P.mean(0)
print('ensemble mean MAE', np.abs(ens - Y).mean(), 'RMSE', np.sqrt(((ens-Y)**2).mean()))
# pairwise ensemble tests
for i in range(len(P)):
    for j in range(i+1, len(P)):
        e = P[[i,j]].mean(0)
        print(f'pair {i}+{j} MAE', np.abs(e - Y).mean())
# per-sample MAE arrays and paired bootstrap
base = np.abs(P[0] - Y).mean(1)
for k in range(1, len(P)):
    alt = np.abs(P[k] - Y).mean(1)
    print(f'model {k} per-sample MAE mean', alt.mean())
ens_sample = np.abs(ens - Y).mean(1)
# bootstrap difference ensemble - model 0
rng = np.random.default_rng(0)
n = len(base)
diffs = []
for b in range(args.bootstrap):
    idx = rng.integers(0, n, n)
    diffs.append(ens_sample[idx].mean() - base[idx].mean())
diffs = np.array(diffs)
print('bootstrap ens - model0: mean', diffs.mean(), 'std', diffs.std(), 'p(improve)', (diffs < 0).mean(),
      '95% CI', np.percentile(diffs, [2.5, 97.5]))
# per-model paired diff for model k
for k in range(1, len(P)):
    alt_sample = np.abs(P[k] - Y).mean(1)
    diffs2 = []
    for b in range(args.bootstrap):
        idx = rng.integers(0, n, n)
        diffs2.append(ens_sample[idx].mean() - alt_sample[idx].mean())
    diffs2 = np.array(diffs2)
    print(f'bootstrap ens - model{k}: mean', diffs2.mean(), 'p(improve)', (diffs2 < 0).mean(),
          '95% CI', np.percentile(diffs2, [2.5, 97.5]))
