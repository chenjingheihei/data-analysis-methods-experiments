import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

B_NUM = ['Age_num','SibSp_num','Parch_num','Fare_num','FamilySize','IsAlone',
         'FarePerPerson','LogFare','LogFarePerPerson','IsChild','AgeMissing',
         'CabinCount','SexAge','SexFarePP']
B_CAT = ['Pclass','Sex_clean','Embarked_clean','Deck','HasCabin',
         'AgeGroup','FamilyGroup','SexPclass']
ALL_NUM = B_NUM + ['SexFamily','SexIsChild','IsMother','FareRatio']
ALL_CAT = B_CAT + ['PclassIsChild','EmbarkedPclass']

def add_features(d):
    x = d.copy()
    x['FamilySize'] = x['SibSp_num'] + x['Parch_num'] + 1
    x['IsAlone'] = (x['FamilySize'] == 1).astype(int)
    x['FarePerPerson'] = x['Fare_num'] / x['FamilySize']
    x['LogFare'] = np.log1p(x['Fare_num'])
    x['LogFarePerPerson'] = np.log1p(x['FarePerPerson'])
    x['IsChild'] = (x['Age_num'] <= 12).astype(int)
    x['AgeGroup'] = pd.cut(x['Age_num'], bins=[-1,12,19,39,59,100],
                           labels=['child','teen','adult','middle','senior'])
    x['FamilyGroup'] = pd.cut(x['FamilySize'], bins=[0,1,2,4,100],
                              labels=['alone','small','medium','large'])
    x['SexPclass'] = x['Sex_clean'] + '_' + x['Pclass'].astype(str)
    x['SexAge'] = np.where(x['Sex_clean'] == 'female', x['Age_num'], 0.0)
    x['SexFarePP'] = np.where(x['Sex_clean'] == 'female', x['LogFarePerPerson'], 0.0)
    x['SexFamily'] = np.where(x['Sex_clean'] == 'female', x['FamilySize'], 0.0)
    x['SexIsChild'] = ((x['Sex_clean'] == 'female') & (x['IsChild'] == 1)).astype(int)
    x['IsMother'] = ((x['Sex_clean'] == 'female') & (x['Parch_num'] > 0) & (x['Age_num'] >= 18)).astype(int)
    x['PclassIsChild'] = x['Pclass'].astype(str) + '_' + x['IsChild'].astype(str)
    x['EmbarkedPclass'] = x['Embarked_clean'] + '_' + x['Pclass'].astype(str)
    med = {1: float(d['Fare_num'][d['Pclass']==1].median()),
           2: float(d['Fare_num'][d['Pclass']==2].median()),
           3: float(d['Fare_num'][d['Pclass']==3].median())}
    x['FareRatio'] = x['Fare_num'] / x['Pclass'].map(med)
    return x

def make_pre(num, cat):
    return ColumnTransformer([
        ('num', StandardScaler(), num),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat),
    ])
