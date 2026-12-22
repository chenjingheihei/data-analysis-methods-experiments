import numpy as np, pandas as pd, warnings, time
warnings.filterwarnings('ignore')
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from titanic_clean import transform_clean, TRAIN_PATH, TEST_PATH
from titanic_features import add_features, B_NUM, B_CAT, make_pre

tr=pd.read_csv(TRAIN_PATH); te=pd.read_csv(TEST_PATH)
dtr,dte,_=transform_clean(tr,te,fit=True)
Xtr=add_features(dtr); Xte=add_features(dte); y=dtr['Survived'].astype(int).values
pre=make_pre(B_NUM,B_CAT)
X=pre.fit_transform(Xtr); Xtest=pre.transform(Xte)
print('transformed',X.shape,Xtest.shape)
C=3.0; n=len(y); lam=1.0/(C*n)
print('lam',lam)

def sigmoid(z):
    z=np.clip(z,-500,500); return 1.0/(1.0+np.exp(-z))
def loss_grad(w,b):
    z=X@w+b; p=sigmoid(z); eps=1e-15
    loss=-np.mean(y*np.log(p+eps)+(1-y)*np.log(1-p+eps))+0.5*lam*np.dot(w,w)
    gw=X.T@(p-y)/n+lam*w; gb=np.mean(p-y)
    return loss,gw,gb

for lr in [0.5,1.0,2.0]:
    w=np.zeros(X.shape[1]); b=0.0
    t0=time.time()
    for epoch in range(5000):
        loss,gw,gb=loss_grad(w,b)
        w-=lr*gw; b-=lr*gb
    z=X@w+b; p=sigmoid(z)
    acc=((p>=0.5).astype(int)==y).mean()
    print('BGD lr',lr,'loss',loss,'train acc',acc,'b',b,'time',round(time.time()-t0,2))
    print('  coef norm',np.linalg.norm(w),'max',np.abs(w).max())

# sklearn reference
clf=LogisticRegression(C=C,solver='liblinear',max_iter=5000).fit(X,y)
ps=clf.predict_proba(Xtest)[:,1]
print('sklearn coef norm',np.linalg.norm(clf.coef_),'intercept',clf.intercept_,'train acc',clf.score(X,y),'test posrate',(ps>=0.5).mean())
# compare BGD lr 1 with sklearn test predictions
w=np.zeros(X.shape[1]); b=0.0
for epoch in range(5000):
    loss,gw,gb=loss_grad(w,b); w-=1.0*gw; b-=1.0*gb
pt=sigmoid(Xtest@w+b)
print('BGD test posrate',(pt>=0.5).mean(),'agree with sklearn',((pt>=0.5)==(ps>=0.5)).mean(),'coef diff norm',np.linalg.norm(w-clf.coef_.ravel()),'b diff',b-clf.intercept_[0])
