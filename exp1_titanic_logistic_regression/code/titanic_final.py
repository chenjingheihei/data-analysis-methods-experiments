import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time, warnings, os
warnings.filterwarnings('ignore')
from titanic_clean import transform_clean, make_clean_table, TRAIN_PATH, TEST_PATH
from titanic_features import add_features, B_NUM, B_CAT, make_pre

OUT_SUBMISSION = r'D:\titanic_submission.txt'
OUT_CLEAN_TRAIN = r'D:\titanic_student_train_cleaned.csv'
OUT_CLEAN_TEST = r'D:\titanic_student_test_cleaned.csv'
OUT_CURVES = r'D:\titanic_loss_curves.png'

tr = pd.read_csv(TRAIN_PATH); te = pd.read_csv(TEST_PATH)
dtr, dte, _ = transform_clean(tr, te, fit=True)
# Save cleaned tables with the same columns/order as the originals
make_clean_table(dtr).to_csv(OUT_CLEAN_TRAIN, index=False)
make_clean_table(dte).to_csv(OUT_CLEAN_TEST, index=False)
print('saved cleaned tables', OUT_CLEAN_TRAIN, OUT_CLEAN_TEST)

Xtr_df = add_features(dtr); Xte_df = add_features(dte)
y = dtr['Survived'].astype(int).values
pre = make_pre(B_NUM, B_CAT)
X = pre.fit_transform(Xtr_df); Xte = pre.transform(Xte_df)
C = 3.0; n = len(y); lam = 1.0 / (C * n)
print('features', X.shape, Xte.shape, 'lambda', lam)

def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))

def full_loss(w, b):
    z = X @ w + b; p = sigmoid(z); eps = 1e-15
    return float(-np.mean(y*np.log(p+eps) + (1-y)*np.log(1-p+eps)) + 0.5*lam*np.dot(w, w))

def full_acc(w, b):
    return float(((sigmoid(X @ w + b) >= 0.5).astype(int) == y).mean())

def train_bgd(lr=1.0, epochs=5000):
    w = np.zeros(X.shape[1]); b = 0.0
    hist = [full_loss(w, b)]
    for ep in range(1, epochs+1):
        p = sigmoid(X @ w + b)
        gw = X.T @ (p - y) / n + lam * w
        gb = np.mean(p - y)
        w -= lr * gw; b -= lr * gb
        hist.append(full_loss(w, b))
    return w, b, np.array(hist)

def train_sgd(lr0=0.02, decay=0.01, epochs=200, seed=42):
    rng = np.random.default_rng(seed)
    w = np.zeros(X.shape[1]); b = 0.0
    hist = [full_loss(w, b)]
    for ep in range(epochs):
        lr = lr0 / (1.0 + decay*ep)
        order = rng.permutation(n)
        for i in order:
            xi = X[i]; yi = y[i]
            p = sigmoid(xi @ w + b)
            w -= lr * ((p - yi) * xi + lam * w)
            b -= lr * (p - yi)
        hist.append(full_loss(w, b))
    return w, b, np.array(hist)

def train_minibatch(lr0=0.5, decay=0.01, epochs=200, bs=32, seed=42):
    rng = np.random.default_rng(seed)
    w = np.zeros(X.shape[1]); b = 0.0
    hist = [full_loss(w, b)]
    for ep in range(epochs):
        lr = lr0 / (1.0 + decay*ep)
        order = rng.permutation(n)
        for start in range(0, n, bs):
            idx = order[start:start+bs]
            xb = X[idx]; yb = y[idx]
            p = sigmoid(xb @ w + b)
            w -= lr * (xb.T @ (p - yb) / len(idx) + lam * w)
            b -= lr * np.mean(p - yb)
        hist.append(full_loss(w, b))
    return w, b, np.array(hist)

t0 = time.time()
w_bgd, b_bgd, h_bgd = train_bgd()
w_sgd, b_sgd, h_sgd = train_sgd()
w_mb, b_mb, h_mb = train_minibatch()
print('training time', time.time()-t0)
for name, w, b, h in [('BGD',w_bgd,b_bgd,h_bgd),('SGD',w_sgd,b_sgd,h_sgd),('Mini-batch',w_mb,b_mb,h_mb)]:
    print(name, 'final loss', h[-1], 'training acc', full_acc(w,b), 'epochs', len(h)-1)

# Loss curves: separate panels and a common 200-epoch overlay
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, title, h in zip(axes, ['BGD', 'SGD', 'Mini-batch GD'], [h_bgd, h_sgd, h_mb]):
    ax.plot(np.arange(len(h)), h)
    ax.set_title(title); ax.set_xlabel('Epoch'); ax.set_ylabel('Training loss')
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_CURVES, dpi=300, bbox_inches='tight')
plt.close(fig)
# optional combined overlay for first 200 epochs
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(np.arange(min(201, len(h_bgd))), h_bgd[:201], label='BGD')
ax.plot(np.arange(min(201, len(h_sgd))), h_sgd[:201], label='SGD')
ax.plot(np.arange(min(201, len(h_mb))), h_mb[:201], label='Mini-batch GD')
ax.set_xlabel('Epoch'); ax.set_ylabel('Training loss'); ax.set_title('Loss convergence (first 200 epochs)')
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(r'D:\titanic_loss_curves_combined.png', dpi=300, bbox_inches='tight')
plt.close(fig)
# vertical version with larger labels for the report
fig, axes = plt.subplots(3, 1, figsize=(7.5, 10))
for ax, title, h in zip(axes, ['BGD', 'SGD', 'Mini-batch GD'], [h_bgd, h_sgd, h_mb]):
    ax.plot(np.arange(len(h)), h, linewidth=1.5)
    ax.set_title(title, fontsize=14); ax.set_xlabel('Epoch', fontsize=12); ax.set_ylabel('Training loss', fontsize=12)
    ax.tick_params(labelsize=10); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(r'D:\titanic_loss_curves_vertical.png', dpi=300, bbox_inches='tight')
plt.close(fig)
np.savez(r'D:\deepseek harness_workplace\titanic_loss_histories.npz', bgd=h_bgd, sgd=h_sgd, mb=h_mb)

# Final predictions with the BGD model
prob = sigmoid(Xte @ w_bgd + b_bgd)
pred = (prob >= 0.5).astype(int)
with open(OUT_SUBMISSION, 'w', encoding='utf-8') as f:
    for v in pred:
        f.write(f'{int(v)}\n')
np.save(r'D:\deepseek harness_workplace\titanic_test_probs.npy', prob)
print('saved submission', OUT_SUBMISSION, 'rows', len(pred), 'positive', int(pred.sum()), 'positive rate', pred.mean())
print('test prob mean', prob.mean(), 'range', prob.min(), prob.max())
for th in [0.35, 0.375, 0.4, 0.425, 0.45, 0.475, 0.5, 0.525, 0.55, 0.575, 0.6]:
    print('threshold', th, 'positive', int((prob >= th).sum()), 'rate', float((prob >= th).mean()))
# Optional alternative submissions for the teacher's 3 attempts (threshold diversity)
for name, th in [('alt1', 0.45), ('alt2', 0.4)]:
    alt = (prob >= th).astype(int)
    with open(rf'D:\titanic_submission_{name}.txt', 'w', encoding='utf-8') as f:
        for v in alt:
            f.write(f'{int(v)}\n')
    print('saved', name, 'threshold', th, 'positive', int(alt.sum()))
# Save model coefficients for reference
np.savez(r'D:\deepseek harness_workplace\titanic_final_model.npz', w=w_bgd, b=b_bgd, C=C,
         y_mean=0.0, n=n)
# Verify files
for p in [OUT_SUBMISSION, OUT_CLEAN_TRAIN, OUT_CLEAN_TEST, OUT_CURVES]:
    print('file', p, 'exists', os.path.exists(p), 'size', os.path.getsize(p))
print('ids lines', sum(1 for _ in open(OUT_SUBMISSION, encoding='utf-8')))
