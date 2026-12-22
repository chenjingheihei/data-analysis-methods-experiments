import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

TRAIN_PATH = r'D:\titanic_student_train_polluted.csv'
TEST_PATH = r'D:\titanic_student_test_polluted.csv'

def base_clean(df):
    d = df.copy()
    # --- Pclass syntax ---
    raw_pc = d['Pclass'].astype(str).str.strip()
    d['Pclass_original'] = raw_pc
    # Standard numeric class values are trusted; words and 0/4 are treated as missing.
    d['Pclass_standard'] = raw_pc.isin(['1', '2', '3'])
    d['Pclass_num'] = pd.to_numeric(raw_pc, errors='coerce')
    d.loc[~d['Pclass_standard'], 'Pclass_num'] = np.nan
    d['Pclass_nonstandard'] = ~raw_pc.isin(['1', '2', '3'])

    # --- Sex ---
    sx = d['Sex'].astype(str).str.strip().str.lower().replace({
        'm': 'male', 'man': 'male', 'male': 'male',
        'f': 'female', 'woman': 'female', 'female': 'female'
    })
    d['Sex_clean'] = sx.where(sx.isin(['male', 'female']))

    # --- numeric columns: convert and treat impossible values as missing ---
    d['Age_num_raw'] = pd.to_numeric(d['Age'], errors='coerce')
    d['SibSp_num_raw'] = pd.to_numeric(d['SibSp'], errors='coerce')
    d['Parch_num_raw'] = pd.to_numeric(d['Parch'], errors='coerce')
    d['Fare_num_raw'] = pd.to_numeric(d['Fare'], errors='coerce')
    d['Age_num'] = d['Age_num_raw'].where((d['Age_num_raw'] >= 0) & (d['Age_num_raw'] <= 80))
    d['SibSp_num'] = d['SibSp_num_raw'].where((d['SibSp_num_raw'] >= 0) & (d['SibSp_num_raw'] <= 8))
    d['Parch_num'] = d['Parch_num_raw'].where((d['Parch_num_raw'] >= 0) & (d['Parch_num_raw'] <= 6))
    d['Fare_num'] = d['Fare_num_raw'].where((d['Fare_num_raw'] >= 0) & (d['Fare_num_raw'] <= 600))

    # flags computed from the original values (before imputation)
    d['AgeMissing'] = d['Age_num_raw'].isna() | (d['Age_num'] != d['Age_num_raw'])
    d['FareMissing'] = d['Fare_num_raw'].isna() | (d['Fare_num'] != d['Fare_num_raw'])
    d['FamilyMissing'] = (d['SibSp_num'] != d['SibSp_num_raw']) | (d['Parch_num'] != d['Parch_num_raw'])

    # --- Embarked ---
    em = d['Embarked'].astype(str).str.strip().str.lower().replace({
        'southampton': 's', 's': 's', 'c': 'c', 'cherbourg': 'c',
        'q': 'q', 'queenstown': 'q'
    })
    d['Embarked_clean'] = em.where(em.isin(['s', 'c', 'q'])).str.upper()

    # --- Cabin ---
    cab = d['Cabin'].astype(str).str.strip()
    cab = cab.replace({'nan': np.nan, 'UNKNOWN': np.nan, 'unknown': np.nan,
                       '': np.nan, '?': np.nan})
    d['Cabin_clean'] = cab
    d['HasCabin'] = cab.notna().astype(int)

    def _deck(x):
        if pd.isna(x):
            return 'U'
        tok = str(x).split()[0]
        if tok and tok[0].upper() in list('ABCDEFGT'):
            return tok[0].upper()
        return 'U'
    d['Deck'] = cab.map(_deck)
    d['CabinCount'] = cab.apply(lambda x: 0 if pd.isna(x) else len(str(x).split()))
    return d


def prelim_features(d, medians, modes):
    X = pd.DataFrame(index=d.index)
    X['Sex'] = d['Sex_clean'].fillna(modes['Sex'])
    for col in ['Age_num', 'SibSp_num', 'Parch_num', 'Fare_num']:
        X[col] = d[col].fillna(medians[col])
    X['Fare_log'] = np.log1p(X['Fare_num'])
    X['Embarked'] = d['Embarked_clean'].fillna(modes['Embarked'])
    X['Deck'] = d['Deck'].fillna('U')
    X['HasCabin'] = d['HasCabin'].astype(float)
    return X


def fit_cleaner(train_df):
    d = base_clean(train_df)
    medians = {}
    modes = {}
    for col in ['Age_num', 'SibSp_num', 'Parch_num', 'Fare_num']:
        medians[col] = float(d[col].median())
    modes['Sex'] = d['Sex_clean'].mode(dropna=True)[0]
    modes['Embarked'] = d['Embarked_clean'].mode(dropna=True)[0]

    Xpre = prelim_features(d, medians, modes)
    num = ['Age_num', 'SibSp_num', 'Parch_num', 'Fare_log', 'HasCabin']
    cat = ['Sex', 'Embarked', 'Deck']
    pre = ColumnTransformer([
        ('num', StandardScaler(), num),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat),
    ])
    valid = d['Pclass_standard']
    Xv = pre.fit_transform(Xpre.loc[valid])
    yv = d.loc[valid, 'Pclass_num'].astype(int)
    clf = RandomForestClassifier(n_estimators=500, max_depth=5,
                                 random_state=42, n_jobs=1)
    clf.fit(Xv, yv)

    # fare-value -> class mapping from standard rows only, only if pure
    fare_map = {}
    g = d.loc[valid].copy()
    g['Fare_round'] = g['Fare_num'].round(4)
    for fare, grp in g.groupby('Fare_round'):
        classes = grp['Pclass_num'].dropna().unique()
        if len(classes) == 1:
            fare_map[float(fare)] = int(classes[0])

    params = dict(medians=medians, modes=modes, pre=pre, clf=clf, fare_map=fare_map)
    return params


def transform_clean(train_df, test_df, params=None, fit=True):
    if fit:
        params = fit_cleaner(train_df)
    dtr = base_clean(train_df)
    dte = base_clean(test_df)
    medians = params['medians']; modes = params['modes']
    pre = params['pre']; clf = params['clf']; fare_map = params['fare_map']

    for d in (dtr, dte):
        # fill Pclass for nonstandard rows
        nonstd = ~d['Pclass_standard']
        if nonstd.any():
            Xp = prelim_features(d, medians, modes)
            proba = clf.predict_proba(pre.transform(Xp.loc[nonstd]))
            pred = clf.classes_[proba.argmax(axis=1)].astype(float)
            # exact fare match has priority
            fares = d.loc[nonstd, 'Fare_num'].round(4)
            fare_pred = fares.map(fare_map)
            use_fare = fare_pred.notna().to_numpy()
            pred[use_fare] = fare_pred.to_numpy()[use_fare]
            d.loc[nonstd, 'Pclass_num'] = pred
        d['Pclass'] = d['Pclass_num'].round(0).astype(int)

        # Age: median by Pclass and Sex, fit from the training part
        if d is dtr:
            age_med = dtr.dropna(subset=['Age_num']).groupby(['Pclass', 'Sex_clean'])['Age_num'].median()
            age_med_pc = dtr.dropna(subset=['Age_num']).groupby('Pclass')['Age_num'].median()
            age_med_all = float(dtr['Age_num'].median())
            fare_med = dtr.dropna(subset=['Fare_num']).groupby(['Pclass', 'Embarked_clean'])['Fare_num'].median()
            fare_med_pc = dtr.dropna(subset=['Fare_num']).groupby('Pclass')['Fare_num'].median()
            fare_med_all = float(dtr['Fare_num'].median())
            sib_med = dtr.dropna(subset=['SibSp_num']).groupby(['Pclass', 'Sex_clean'])['SibSp_num'].median()
            sib_med_pc = dtr.dropna(subset=['SibSp_num']).groupby('Pclass')['SibSp_num'].median()
            sib_med_all = float(dtr['SibSp_num'].median())
            par_med = dtr.dropna(subset=['Parch_num']).groupby(['Pclass', 'Sex_clean'])['Parch_num'].median()
            par_med_pc = dtr.dropna(subset=['Parch_num']).groupby('Pclass')['Parch_num'].median()
            par_med_all = float(dtr['Parch_num'].median())
            emb_mode_pc = dtr['Embarked_clean'].mode(dropna=True)[0]
            sex_mode = dtr['Sex_clean'].mode(dropna=True)[0]

        def _impute(d, col, group_cols, group_med, pc_med, all_med):
            mask = d[col].isna()
            if mask.any():
                vals = []
                for idx, row in d.loc[mask].iterrows():
                    key = tuple(row[c] for c in group_cols)
                    v = group_med.get(key, np.nan)
                    if pd.isna(v):
                        v = pc_med.get(row['Pclass'], np.nan)
                    if pd.isna(v):
                        v = all_med
                    vals.append(v)
                d.loc[mask, col] = vals

        _impute(d, 'Age_num', ['Pclass', 'Sex_clean'], age_med, age_med_pc, age_med_all)
        _impute(d, 'Fare_num', ['Pclass', 'Embarked_clean'], fare_med, fare_med_pc, fare_med_all)
        _impute(d, 'SibSp_num', ['Pclass', 'Sex_clean'], sib_med, sib_med_pc, sib_med_all)
        _impute(d, 'Parch_num', ['Pclass', 'Sex_clean'], par_med, par_med_pc, par_med_all)

        d['Embarked_clean'] = d['Embarked_clean'].fillna(emb_mode_pc)
        d['Sex_clean'] = d['Sex_clean'].fillna(sex_mode)
        d['Cabin_clean'] = d['Cabin_clean'].fillna('Unknown')

    return dtr, dte, params


def make_clean_table(d):
    out = pd.DataFrame(index=d.index)
    if 'Survived' in d.columns:
        out['Survived'] = d['Survived'].astype(int)
    out['Pclass'] = d['Pclass'].astype(int)
    out['Sex'] = d['Sex_clean']
    out['Age'] = d['Age_num'].round(2)
    out['SibSp'] = d['SibSp_num'].round(0).astype(int)
    out['Parch'] = d['Parch_num'].round(0).astype(int)
    out['Fare'] = d['Fare_num'].round(4)
    out['Cabin'] = d['Cabin_clean']
    out['Embarked'] = d['Embarked_clean']
    return out

if __name__ == '__main__':
    tr = pd.read_csv(TRAIN_PATH)
    te = pd.read_csv(TEST_PATH)
    dtr, dte, params = transform_clean(tr, te, fit=True)
    print('train cleaned shape', make_clean_table(dtr).shape, 'test', make_clean_table(dte).shape)
    print('remaining missing train', make_clean_table(dtr).isna().sum().to_dict())
    print('remaining missing test', make_clean_table(dte).isna().sum().to_dict())
    print('\nPclass corrections:')
    for name, d in [('train', dtr), ('test', dte)]:
        m = d['Pclass_nonstandard']
        print(name, m.sum())
        print(d.loc[m, ['Pclass_original', 'Pclass', 'Sex_clean', 'Age_num', 'Fare_num', 'Cabin_clean', 'Embarked_clean']].to_string())
    print('\nCleaned train head:')
    print(make_clean_table(dtr).head(10).to_string())
