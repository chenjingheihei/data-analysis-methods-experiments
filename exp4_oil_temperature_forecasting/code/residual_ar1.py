import numpy as np
from sklearn.model_selection import train_test_split

val = np.load(r'D:\deepseek harness_workplace\gru_h128.pt.valpred.npy')
ty = np.load(r'D:\学生包\train_y.npy').astype(np.float32)
tx = np.load(r'D:\学生包\train_x.npy').astype(np.float32)
_, iva = train_test_split(np.arange(len(ty)), test_size=0.2, random_state=42)
Y = ty[iva]
E = val - Y
# pooled AR(1)
a = E[:, :-1].ravel(); b = E[:, 1:].ravel()
phi = float(np.dot(a, b) / np.dot(a, a))
print('AR(1) phi', phi, 'intercept', float((E[:,1:]-phi*E[:,:-1]).mean()))
U = E[:, 1:] - phi * E[:, :-1]
print('innovation std', U.std(), 'MAE', np.abs(U).mean())
print('innovation autocorr lag1', float(np.corrcoef(U[:,:-1].ravel(), U[:,1:].ravel())[0,1]))
print('innovation excess kurtosis', float(((U-U.mean())**4).mean()/((U-U.mean())**2).mean()**2 - 3))
print('stationary residual std', E.std(), 'implied from AR innovations', U.std()/np.sqrt(1-phi**2))
# correlations of innovations with features
X = tx[iva]
summary = {
    'mean_mode': X[:,72:,4].mean(1),
    'load_mean': X[:,72:,0].mean(1),
    'amb_mean': X[:,72:,3].mean(1),
    'cool_mean': X[:,72:,1].mean(1),
    'aux_mean': X[:,72:,5].mean(1),
    'y_mean': Y.mean(1),
}
for k, v in summary.items():
    print('corr innovation mean with', k, float(np.corrcoef(U.mean(1), v)[0,1]))
# estimate conditional mean error floor: if innovations are noise, cannot reduce
# check if residual AR(1) fit shows any sample-specific long-run error
pred_mean_err = E.mean(1)
print('sample mean residual std', pred_mean_err.std(), 'expected if noise AR1', U.std()/np.sqrt(1-phi**2)/np.sqrt(96))
# Check lag autocorr of target itself (cross-sample mean already removed)
Yc = Y - Y.mean(0)
for lag in [1,2,3,5,10]:
    print('target autocorr lag',lag,float(np.corrcoef(Yc[:,:-lag].ravel(),Yc[:,lag:].ravel())[0,1]))
