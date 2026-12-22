import numpy as np
from sklearn.model_selection import KFold
from scipy.ndimage import uniform_filter1d

val = np.load(r'D:\deepseek harness_workplace\gru_h128.pt.valpred.npy').astype(np.float64)
ty = np.load(r'D:\学生包\train_y.npy').astype(np.float64)
from sklearn.model_selection import train_test_split
_, iva = train_test_split(np.arange(len(ty)), test_size=0.2, random_state=42)
Y = ty[iva]
print('base MAE', np.abs(val - Y).mean(), 'RMSE', np.sqrt(((val - Y) ** 2).mean()))
print('global bias', (val - Y).mean())
# per-step bias stats
print('per-step bias mean/std/min/max', (val - Y).mean(0).mean(), (val - Y).mean(0).std(), (val - Y).mean(0).min(), (val - Y).mean(0).max())
# calibration: linear fit per sample? Use cross-fitting over validation samples for global a,b and per-step a,b
# global linear regression y = a*pred + b
def fit_global(P, T):
    A = np.c_[P.ravel(), np.ones(P.size)]
    coef = np.linalg.lstsq(A, T.ravel(), rcond=None)[0]
    return coef
a, b = fit_global(val, Y)
print('global calibration a,b', a, b, 'in-sample MAE', np.abs(a * val + b - Y).mean())
# cross-fitted global calibration: fit on half samples, evaluate other half
kf = KFold(n_splits=5, shuffle=True, random_state=0)
pr_cal = np.zeros_like(val)
for tr, te in kf.split(val):
    aa, bb = fit_global(val[tr], Y[tr])
    pr_cal[te] = aa * val[te] + bb
print('5-fold cross-fitted global calibration MAE', np.abs(pr_cal - Y).mean())
# per-step calibration cross-fitted
pr_cal_step = np.zeros_like(val)
for tr, te in kf.split(val):
    for t in range(96):
        A = np.c_[val[tr, t], np.ones(len(tr))]
        aa, bb = np.linalg.lstsq(A, Y[tr, t], rcond=None)[0]
        pr_cal_step[te, t] = aa * val[te, t] + bb
print('5-fold cross-fitted per-step calibration MAE', np.abs(pr_cal_step - Y).mean())
# shrinkage to per-step mean, cross-fitted
pr_shrink = np.zeros_like(val)
for tr, te in kf.split(val):
    mu = val[tr].mean(0)
    # alpha = cov(pred, target)/var(pred) per step / global?
    # fit global alpha and per-step mean
    P = val[tr] - mu
    Q = Y[tr] - mu
    alpha = np.sum(P * Q) / np.sum(P * P)
    pr_shrink[te] = mu + alpha * (val[te] - mu)
print('5-fold cross-fitted shrinkage MAE', np.abs(pr_shrink - Y).mean(), 'alpha', alpha)
# smoothing filters
for w in [2, 3, 4, 5, 7, 9]:
    ps = uniform_filter1d(val, size=w, axis=1, mode='nearest')
    print('uniform smooth', w, 'MAE', np.abs(ps - Y).mean(), 'RMSE', np.sqrt(((ps-Y)**2).mean()))
# gaussian-like [1,2,1]
for kernel in [[0.5,0.5], [0.25,0.5,0.25], [0.1,0.2,0.4,0.2,0.1], [0.15,0.2,0.3,0.2,0.15]]:
    k = np.array(kernel)
    # convolve with edge padding
    P = np.pad(val, ((0,0),(len(k)//2, len(k)//2)), mode='edge')
    ps = np.apply_along_axis(lambda r: np.convolve(r, k, mode='valid'), 1, P)
    print('kernel', kernel, 'MAE', np.abs(ps - Y).mean(), 'RMSE', np.sqrt(((ps-Y)**2).mean()))
# per-step calibration in-sample (for reference)
print('per-step bias removal oracle MAE', np.abs(val - (Y - (val-Y).mean(0, keepdims=True).mean(0) if False else 0)).mean())
# optimal global scale (fit on all) is above; evaluate MAE
print('a,b scale test', np.abs(a*val+b-Y).mean())
# could smoothing plus calibration improve?
for w in [2,3,5]:
    ps = uniform_filter1d(val, size=w, axis=1, mode='nearest')
    aa, bb = fit_global(ps, Y)
    print('smooth', w, '+ global cal in-sample MAE', np.abs(aa*ps+bb-Y).mean())
