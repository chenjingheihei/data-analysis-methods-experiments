import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import accuracy_score
from titanic_clean import transform_clean, TRAIN_PATH, TEST_PATH

tr=pd.read_csv(TRAIN_PATH); te=pd.read_csv(TEST_PATH)
dtr,dte,_=transform_clean(tr,te,fit=True)

def add_features(d):
    x=d.copy()
    x['FamilySize']=x['SibSp_num']+x['Parch_num']+1
    x['IsAlone']=(x['FamilySize']==1).astype(int)
    x['FarePerPerson']=x['Fare_num']/x['FamilySize']
    x['LogFare']=np.log1p(x['Fare_num'])
    x['LogFarePerPerson']=np.log1p(x['FarePerPerson'])
    x['IsChild']=(x['Age_num']<=12).astype(int)
    x['AgeGroup']=pd.cut(x['Age_num'],bins=[-1,12,19,39,59,100],labels=['child','teen','adult','middle','senior'])
    x['FamilyGroup']=pd.cut(x['FamilySize'],bins=[0,1,2,4,100],labels=['alone','small','medium','large'])
    x['SexPclass']=x['Sex_clean']+'_'+x['Pclass'].astype(str)
    x['SexAge']=np.where(x['Sex_clean']=='female',x['Age_num'],0.0)
    x['SexFarePP']=np.where(x['Sex_clean']=='female',x['LogFarePerPerson'],0.0)
    # extra interactions
    x['SexFamily']=np.where(x['Sex_clean']=='female',x['FamilySize'],0.0)
    x['SexIsChild']=((x['Sex_clean']=='female') & (x['IsChild']==1)).astype(int)
    x['IsMother']=((x['Sex_clean']=='female') & (x['Parch_num']>0) & (x['Age_num']>=18)).astype(int)
    x['PclassIsChild']=x['Pclass'].astype(str)+'_'+x['IsChild'].astype(str)
    x['EmbarkedPclass']=x['Embarked_clean']+'_'+x['Pclass'].astype(str)
    # fare ratio to class median (computed from training clean data)
    med={1: float(d['Fare_num'][d['Pclass']==1].median()),2: float(d['Fare_num'][d['Pclass']==2].median()),3: float(d['Fare_num'][d['Pclass']==3].median())}
    x['FareRatio']=x['Fare_num']/x['Pclass'].map(med)
    return x
Xtr=add_features(dtr); Xte=add_features(dte)
y=dtr['Survived'].astype(int).values

B_num=['Age_num','SibSp_num','Parch_num','Fare_num','FamilySize','IsAlone','FarePerPerson','LogFare','LogFarePerPerson','IsChild','AgeMissing','CabinCount','SexAge','SexFarePP']
B_cat=['Pclass','Sex_clean','Embarked_clean','Deck','HasCabin','AgeGroup','FamilyGroup','SexPclass']
E_num=B_num+['SexFamily','SexIsChild','IsMother','FareRatio']
E_cat=B_cat+['PclassIsChild','EmbarkedPclass']
sets={'B':(B_num,B_cat),'E':(E_num,E_cat)}
cv=RepeatedStratifiedKFold(n_splits=5,n_repeats=5,random_state=42)
for name,(num,cat) in sets.items():
    pre=ColumnTransformer([('num',StandardScaler(),num),('cat',OneHotEncoder(handle_unknown='ignore'),cat)])
    for C in [0.3,1.0,3.0]:
        pipe=Pipeline([('pre',pre),('clf',LogisticRegression(C=C,solver='liblinear',max_iter=5000))])
        thresholds=[round(float(x),3) for x in np.arange(0.30,0.601,0.025)]
        scores={th:[] for th in thresholds}
        for tr_idx,va_idx in cv.split(Xtr,y):
            pipe.fit(Xtr.iloc[tr_idx],y[tr_idx])
            prob=pipe.predict_proba(Xtr.iloc[va_idx])[:,1]
            for th in thresholds:
                scores[th].append(accuracy_score(y[va_idx],(prob>=th).astype(int)))
        means={th:float(np.mean(v)) for th,v in scores.items()}
        best_th=max(means,key=means.get)
        print(f'\nSET {name} C={C}: mean over {cv.get_n_splits()} folds')
        print('  best th',round(best_th,3),'acc',round(means[best_th],4))
        for th in [0.375,0.4,0.425,0.45,0.475,0.5]:
            print(f'   th {th:.3f} acc {means[th]:.4f}')
