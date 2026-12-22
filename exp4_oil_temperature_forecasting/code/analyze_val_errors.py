import numpy as np

val = np.load(r'D:\deepseek harness_workplace\gru_h128.pt.valpred.npy')
ty = np.load(r'D:\学生包\train_y.npy').astype(np.float32)
tx = np.load(r'D:\学生包\train_x.npy').astype(np.float32)
from sklearn.model_selection import train_test_split
_, iva = train_test_split(np.arange(len(ty)), test_size=0.2, random_state=42)
Y = ty[iva]
E = val - Y
print('overall MAE', np.abs(E).mean())
bias = E.mean(1, keepdims=True)
print('per-sample bias std', bias.std(), 'mean abs bias', np.abs(bias).mean())
E2 = E - bias
print('MAE after removing per-sample mean bias (oracle)', np.abs(E2).mean())
# remove per-sample linear trend
A = np.c_[np.ones(96), np.linspace(-1,1,96)]
coef = np.linalg.lstsq(A, E.T, rcond=None)[0]  # (2,ns)
E3 = E.T - A @ coef
print('MAE after per-sample linear correction (oracle)', np.abs(E3).mean())
# residual autocorr after removing per-sample mean
for lag in [1,2,3,5,10]:
    print('autocorr after bias removal lag', lag, float(np.corrcoef(E2[:,:-lag].ravel(), E2[:,lag:].ravel())[0,1]))
# std of error across samples at each step
print('per-step residual std avg', E.std(0).mean())
# check if bias correlates with level
print('corr bias with Y mean', np.corrcoef(bias[:,0], Y.mean(1))[0,1])
# input summaries
X = tx[iva]
M = np.ones((len(X),168), dtype=np.float32)
M[:,0] = np.where(X[:,0,4]!=0, X[:,0,4], 1)
for t in range(1,168):
    M[:,t] = np.where(X[:,t,4]!=0, X[:,t,4], M[:,t-1])
summary = {
    'initial_mode': M[:,0],
    'mean_mode': M.mean(1),
    'load_mean': X[:,:,0].mean(1),
    'load_last72': X[:,72:,:].mean(1),
    'aux_mean': X[:,:,5].mean(1),
    'amb_mean': X[:,:,3].mean(1),
    'cool_mean': X[:,:,1].mean(1),
}
print('correlations of per-sample bias with features:')
for k,v in summary.items():
    if v.ndim>1:
        for j in range(v.shape[1]):
            print(' ', k, j, np.corrcoef(bias[:,0], v[:,j])[0,1])
    else:
        print(' ', k, np.corrcoef(bias[:,0], v)[0,1])
# distribution of per-sample bias
print('bias percentiles', np.percentile(bias, [1,5,25,50,75,95,99]))
