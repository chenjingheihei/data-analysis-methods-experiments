import numpy as np, torch, torch.nn as nn, os
from sklearn.model_selection import train_test_split

TS = r'D:\deepseek harness_workplace\gru_h128.pt'
ck = torch.load(TS, map_location='cpu', weights_only=False)
a = ck['args']; mu=ck['mu']; sd=ck['sd']; ymu=ck['ymu']; ysd=ck['ysd']; C=ck['C']
tx = np.load(r'D:\学生包\train_x.npy').astype(np.float32)
ty = np.load(r'D:\学生包\train_y.npy').astype(np.float32)
def cum_mode(X):
    m=np.ones((X.shape[0],X.shape[1]),dtype=np.float32); m[:,0]=np.where(X[:,0,4]!=0,X[:,0,4],1)
    for t in range(1,X.shape[1]): m[:,t]=np.where(X[:,t,4]!=0,X[:,t,4],m[:,t-1])
    return m
def features(X):
    raw=X.astype(np.float32); M=cum_mode(X)[...,None]
    v1=raw[...,0:1]; v2=raw[...,1:2]; v3=raw[...,2:3]; v4=raw[...,3:4]; v6=raw[...,5:6]
    t=np.broadcast_to(np.linspace(-1,1,X.shape[1],dtype=np.float32)[None,:,None],(X.shape[0],X.shape[1],1))
    fut=np.broadcast_to((np.arange(X.shape[1])>=72).astype(np.float32)[None,:,None],(X.shape[0],X.shape[1],1))
    return np.concatenate([raw,M,v1*(1+v3),v1+v3,v1*M,v6*M,v2*v4,t,fut],axis=2)
class Net(nn.Module):
    def __init__(self,c,h,l,d):
        super().__init__(); self.gru=nn.GRU(c,h,num_layers=l,batch_first=True,dropout=d if l>1 else 0.0)
        self.head=nn.Sequential(nn.Linear(h+c,h),nn.ReLU(),nn.Dropout(d),nn.Linear(h,1))
    def forward(self,x):
        h,_=self.gru(x); return self.head(torch.cat([h[:,72:,:],x[:,72:,:]],dim=-1)).squeeze(-1)
m=Net(C,a['hidden'],a['layers'],a['dropout']); m.load_state_dict(ck['state']); m.eval()
itr,iva=train_test_split(np.arange(len(ty)),test_size=0.2,random_state=42)
for name, idx in [('train',itr[:2000]),('val',iva)]:
    X=(features(tx[idx])-mu)/sd; Y=ty[idx]
    with torch.no_grad():
        ps=[]
        for i in range(0,len(X),256): ps.append(m(torch.from_numpy(X[i:i+256])).numpy())
    p=np.concatenate(ps)*ysd+ymu; e=p-Y
    print(name,'n',len(idx),'MAE',np.abs(e).mean(),'RMSE',np.sqrt((e**2).mean()))
    for lag in [1,2,5,10]:
        print(' ',name,'autocorr',lag,float(np.corrcoef(e[:,:-lag].ravel(),e[:,lag:].ravel())[0,1]))
    print(' per-sample bias std', e.mean(1).std(), 'after bias MAE', np.abs(e-e.mean(1,keepdims=True)).mean())
