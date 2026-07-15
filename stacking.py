import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
import lightgbm as lgb
import xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import OrdinalEncoder
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler
import kagglehub

SEED = 42

path = kagglehub.competition_download('home-data-for-ml-course')
print(f'Data path: {path}')

train = pd.read_csv(f'{path}/train.csv')
test = pd.read_csv(f'{path}/test.csv')

test_ids = test['Id'].copy()
train.drop('Id', axis=1, inplace=True)
test.drop('Id', axis=1, inplace=True)

y = np.log1p(train['SalePrice'])
X = train.drop('SalePrice', axis=1)

def add_features(df):
    df['HouseAge'] = 2010 - df['YearBuilt']
    df['RemodelAge'] = 2010 - df['YearRemodAdd']
    df['WasRemodeled'] = (df['YearRemodAdd'] != df['YearBuilt']).astype(int)
    df['TotalSF'] = df['TotalBsmtSF'] + df['1stFlrSF'] + df['2ndFlrSF']
    df['TotalBath'] = (df['FullBath'] + 0.5 * df['HalfBath']
                       + df['BsmtFullBath'] + 0.5 * df['BsmtHalfBath'])
    df['TotalPorchSF'] = (df['OpenPorchSF'] + df['EnclosedPorch']
                          + df['3SsnPorch'] + df['ScreenPorch'])
    df['HasBasement'] = (df['TotalBsmtSF'] > 0).astype(int)
    df['HasGarage'] = (df['GarageArea'] > 0).astype(int)
    df['HasFireplace'] = (df['Fireplaces'] > 0).astype(int)
    df['HasPool'] = (df['PoolArea'] > 0).astype(int)
    df['HasWoodDeck'] = (df['WoodDeckSF'] > 0).astype(int)
    df['Qual*SF'] = df['OverallQual'] * df['GrLivArea']
    df['Qual*TotalSF'] = df['OverallQual'] * df['TotalSF']
    df['GrLivArea/Rooms'] = df['GrLivArea'] / (df['TotRmsAbvGrd'] + 1)
    df['GarageCars*Area'] = df['GarageCars'] * df['GarageArea']
    df['BsmtFinSFratio'] = df['BsmtFinSF1'] / (df['TotalBsmtSF'] + 1)
    df['LotArea/GrLivArea'] = df['LotArea'] / (df['GrLivArea'] + 1)
    df['TotalBsmtSF/GrLivArea'] = df['TotalBsmtSF'] / (df['GrLivArea'] + 1)
    df['1stFlrSF/GrLivArea'] = df['1stFlrSF'] / (df['GrLivArea'] + 1)
    df['GrLivArea/LotArea'] = df['GrLivArea'] / (df['LotArea'] + 1)
    df['YrSold'] = df['YrSold'].astype(int)
    df['MoSold'] = df['MoSold'].astype(int)
    df['MSSubClass'] = df['MSSubClass'].astype(str)
    return df

X = add_features(X)
test = add_features(test)

cat_features = X.select_dtypes(include=['object']).columns.tolist()
num_features = X.select_dtypes(exclude=['object']).columns.tolist()

X[cat_features] = X[cat_features].fillna('__MISSING__')
test[cat_features] = test[cat_features].fillna('__MISSING__')

oe = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
X[cat_features] = oe.fit_transform(X[cat_features])
test[cat_features] = oe.transform(test[cat_features])

for col in num_features:
    missing_ratio = X[col].isnull().mean()
    if missing_ratio > 0.5:
        X.drop(col, axis=1, inplace=True)
        if col in test.columns:
            test.drop(col, axis=1, inplace=True)
        print(f'  Dropped {col} (missing {missing_ratio:.1%})')
    elif missing_ratio > 0:
        fill_val = X[col].median()
        X[col] = X[col].fillna(fill_val)
        test[col] = test[col].fillna(fill_val)

fi_model = CatBoostRegressor(
    task_type='GPU', random_seed=SEED,
    iterations=500, early_stopping_rounds=50,
    eval_metric='RMSE', verbose=0,
)
fi_model.fit(X, y, eval_set=(X, y), use_best_model=True)
fi = fi_model.get_feature_importance()
keep_cols = [col for col, imp in zip(X.columns, fi) if imp > 0]
print(f'Using {len(keep_cols)} features (dropped {len(X.columns) - len(keep_cols)} zero-imp features)')
X = X[keep_cols]
test = test[keep_cols]

for col in X.columns:
    X[col] = X[col].fillna(X[col].median())
    test[col] = test[col].fillna(X[col].median())

kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
oof_preds = {'cb': np.zeros(len(X)), 'xgb': np.zeros(len(X)), 'lgb': np.zeros(len(X)), 'gb': np.zeros(len(X)), 'en': np.zeros(len(X)), 'knn': np.zeros(len(X)), 'ada': np.zeros(len(X))}
test_preds = {'cb': np.zeros(len(test)), 'xgb': np.zeros(len(test)), 'lgb': np.zeros(len(test)), 'gb': np.zeros(len(test)), 'en': np.zeros(len(test)), 'knn': np.zeros(len(test)), 'ada': np.zeros(len(test))}
models = {'cb': [], 'xgb': [], 'lgb': [], 'gb': [], 'en': [], 'knn': [], 'ada': []}

for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
    X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
    print(f'\n=== Fold {fold+1} ===')

    cb = CatBoostRegressor(
        task_type='GPU', random_seed=SEED,
        early_stopping_rounds=50, eval_metric='RMSE', verbose=0,
    )
    cb.fit(X_tr, y_tr, eval_set=(X_val, y_val), use_best_model=True)
    oof_preds['cb'][val_idx] = cb.predict(X_val)
    test_preds['cb'] += cb.predict(test) / 5
    models['cb'].append(cb)
    print(f'  CatBoost OOF RMSE: {np.sqrt(mean_squared_error(y_val, oof_preds["cb"][val_idx])):.5f}')

    xgb_m = xgb.XGBRegressor(
        device='cuda', random_state=SEED,
        early_stopping_rounds=50, eval_metric='rmse', verbosity=0,
    )
    xgb_m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)])
    oof_preds['xgb'][val_idx] = xgb_m.predict(X_val)
    test_preds['xgb'] += xgb_m.predict(test) / 5
    models['xgb'].append(xgb_m)
    print(f'  XGBoost  OOF RMSE: {np.sqrt(mean_squared_error(y_val, oof_preds["xgb"][val_idx])):.5f}')

    lgb_m = lgb.LGBMRegressor(
        device='gpu', random_state=SEED,
        early_stopping_rounds=50, metric='rmse', verbosity=-1,
    )
    lgb_m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], eval_metric='rmse')
    oof_preds['lgb'][val_idx] = lgb_m.predict(X_val)
    test_preds['lgb'] += lgb_m.predict(test) / 5
    models['lgb'].append(lgb_m)
    print(f'  LightGBM OOF RMSE: {np.sqrt(mean_squared_error(y_val, oof_preds["lgb"][val_idx])):.5f}')

    gb = HistGradientBoostingRegressor(
        max_iter=500, max_depth=5, min_samples_leaf=5,
        learning_rate=0.05, random_state=SEED,
    )
    gb.fit(X_tr, y_tr)
    oof_preds['gb'][val_idx] = gb.predict(X_val)
    test_preds['gb'] += gb.predict(test) / 5
    models['gb'].append(gb)
    print(f'  HistGBoost OOF RMSE: {np.sqrt(mean_squared_error(y_val, oof_preds["gb"][val_idx])):.5f}')

    en_scaler = StandardScaler()
    X_tr_en = en_scaler.fit_transform(X_tr)
    X_val_en = en_scaler.transform(X_val)
    test_en = en_scaler.transform(test)
    en = ElasticNet(alpha=0.001, l1_ratio=0.5, random_state=SEED, max_iter=10000)
    en.fit(X_tr_en, y_tr)
    oof_preds['en'][val_idx] = en.predict(X_val_en)
    test_preds['en'] += en.predict(test_en) / 5
    models['en'].append(en)
    print(f'  ElasticNet OOF RMSE: {np.sqrt(mean_squared_error(y_val, oof_preds["en"][val_idx])):.5f}')

    knn_scaler = StandardScaler()
    X_tr_k = knn_scaler.fit_transform(X_tr)
    X_val_k = knn_scaler.transform(X_val)
    test_k = knn_scaler.transform(test)
    knn = KNeighborsRegressor(n_neighbors=15, weights='distance', metric='minkowski')
    knn.fit(X_tr_k, y_tr)
    oof_preds['knn'][val_idx] = knn.predict(X_val_k)
    test_preds['knn'] += knn.predict(test_k) / 5
    models['knn'].append(knn)
    print(f'  KNN       OOF RMSE: {np.sqrt(mean_squared_error(y_val, oof_preds["knn"][val_idx])):.5f}')

    ada = AdaBoostRegressor(
        estimator=DecisionTreeRegressor(max_depth=3, min_samples_leaf=5),
        n_estimators=300, learning_rate=0.05, loss='linear', random_state=SEED,
    )
    ada.fit(X_tr, y_tr)
    oof_preds['ada'][val_idx] = ada.predict(X_val)
    test_preds['ada'] += ada.predict(test) / 5
    models['ada'].append(ada)
    print(f'  AdaBoost  OOF RMSE: {np.sqrt(mean_squared_error(y_val, oof_preds["ada"][val_idx])):.5f}')

for name in ['cb', 'xgb', 'lgb', 'gb', 'en', 'knn', 'ada']:
    score = np.sqrt(mean_squared_error(y, oof_preds[name]))
    score_raw = np.sqrt(mean_squared_error(np.expm1(y), np.expm1(oof_preds[name])))
    print(f'\n{name} full OOF RMSE(log): {score:.5f}, RMSE($): {score_raw:.2f}')

stack_X = np.column_stack([oof_preds['cb'], oof_preds['xgb'], oof_preds['lgb'], oof_preds['gb'], oof_preds['en'], oof_preds['knn'], oof_preds['ada']])
stack_test = np.column_stack([test_preds['cb'], test_preds['xgb'], test_preds['lgb'], test_preds['gb'], test_preds['en'], test_preds['knn'], test_preds['ada']])

meta = Ridge(alpha=1.0, random_state=SEED)
meta.fit(stack_X, y)
meta_pred = meta.predict(stack_test)
coef_names = ['cb', 'xgb', 'lgb', 'gb', 'en', 'knn', 'ada']
coef_str = ', '.join(f'{n}={c:.3f}' for n, c in zip(coef_names, meta.coef_))
print(f'\nMeta (Ridge) coefficients: {coef_str}')
print(f'Meta CV RMSE(log): {np.sqrt(mean_squared_error(y, meta.predict(stack_X))):.5f}')

final_pred = meta_pred

sub = pd.DataFrame({'Id': test_ids, 'SalePrice': np.expm1(final_pred)})
sub.to_csv('output/submission_stacking.csv', index=False)
print(f'\nSaved output/submission_stacking.csv ({len(sub)} predictions)')
