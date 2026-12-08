import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from helpers import *

import warnings
warnings.simplefilter(action='ignore')

# --- 1. VERİ HAZIRLIĞI ---
# Train ve Test setlerini birleştirip ortak bir boru hattından (pipeline) geçireceğiz
df_tr, df_ts = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
df_tr["is_train"], df_ts["is_train"] = 1, 0
df_all = pd.concat([df_tr, df_ts], axis=0, ignore_index=True)

# --- 2. VERİ ÖN İŞLEME (PREPROCESSING) ---
# Bilgi eksikliği 'Yok' anlamına gelen kategorikleri dolduralım
no_cols = ["PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu", "GarageType", "GarageFinish", "GarageQual", "GarageCond", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2", "MasVnrType"]
for col in no_cols: df_all[col] = df_all[col].fillna("No")

# LotFrontage gibi kritik numerikleri mahalle kırılımında doldurmak daha anlamlı
df_all["LotFrontage"] = df_all.groupby("Neighborhood")["LotFrontage"].transform(lambda x: x.fillna(x.median()))
df_all = quick_missing_imp(df_all)

# Aykırı değerleri traşlayalım
cat_cols, cat_but_car, num_cols = grab_col_names(df_all)
for col in num_cols: replace_with_thresholds(df_all, col)

# --- 3. ÖZELLİK MÜHENDİSLİĞİ (FEATURE ENGINEERING) ---
# Derecelendirme içeren kategorikleri numerik skorlara çevirelim (Ordinal Encoding)
qual_mapping = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "No": 0}
qual_cols = ["ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC", "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond"]
for col in qual_cols: df_all[col] = df_all[col].map(qual_mapping)

# Domain bilgisine dayalı yeni değişkenler türetelim
df_all['NEW_TotalSF'] = df_all['TotalBsmtSF'] + df_all['1stFlrSF'] + df_all['2ndFlrSF']
df_all['NEW_TotalBath'] = df_all['FullBath'] + (0.5 * df_all['HalfBath']) + df_all['BsmtFullBath'] + (0.5 * df_all['BsmtHalfBath'])
df_all['NEW_HouseAge'] = df_all['YrSold'] - df_all['YearBuilt']
df_all['NEW_IsRenovated'] = (df_all['YearRemodAdd'] - df_all['YearBuilt']).apply(lambda x: 1 if x > 0 else 0)
df_all['NEW_GarageScore'] = df_all['GarageArea'] * df_all['GarageCars']
df_all["NEW_TotalQual"] = df_all[["OverallQual", "OverallCond", "ExterQual", "ExterCond", "BsmtCond", "HeatingQC", "KitchenQual"]].sum(axis=1)

# --- 4. DEĞİŞKEN DÖNÜŞÜMLERİ (ENCODING) ---
df_all = rare_encoder(df_all, 0.01)
binary_cols = [col for col in df_all.columns if is_text_column(df_all[col]) and df_all[col].nunique() == 2]
for col in binary_cols: df_all[col] = LabelEncoder().fit_transform(df_all[col])

# One-Hot Encoding ile kategorikleri modele hazır hale getirelim
cat_cols, cat_but_car, num_cols = grab_col_names(df_all)
ohe_cols = [col for col in (cat_cols + cat_but_car) if df_all[col].nunique() > 2]
df_final = pd.get_dummies(df_all, columns=ohe_cols, drop_first=True)

# --- 5. MODELLEME VE VALIDASYON ---
train_df = df_final[df_final['is_train'] == 1]
test_df = df_final[df_final['is_train'] == 0]

# Hedef değişkenin dağılımını normalize etmek için Log dönüşümü yapıyoruz
y = np.log1p(train_df["SalePrice"])
X = train_df.drop(["SalePrice", "is_train", "Id"], axis=1)

# Tüm modelleri Base RMSE değerleri üzerinden karşılaştıralım
models = [('LR', LinearRegression()), ('Ridge', Ridge()), ('Lasso', Lasso()), ('E-Net', ElasticNet()),
          ('KNN', KNeighborsRegressor()), ('CART', DecisionTreeRegressor()), ('RF', RandomForestRegressor()),
          ('SVR', SVR()), ('GBM', GradientBoostingRegressor()), ('XGB', XGBRegressor()),
          ('LGBM', LGBMRegressor(verbosity=-1)), ('CatB', CatBoostRegressor(verbose=False, random_state=42))]

print("\n--- BASE MODELS RMSE (5-Fold CV) ---")
for name, model in models:
    rmse = np.mean(np.sqrt(-cross_val_score(model, X, y, cv=5, scoring="neg_mean_squared_error")))
    print(f"{name}: {round(rmse,4)}")

# --- 6. FİNAL TAHMİN VE SUBMISSION ---
# Kaggle için nihai modelimizi eğitelim (Log dönüşümünü geri almayı unutmadan)
final_model = CatBoostRegressor(verbose=False, random_state=42).fit(X, y)
X_test_final = test_df.drop(["SalePrice", "is_train", "Id"], axis=1)
submission = pd.DataFrame({"Id": test_df["Id"].astype(int), "SalePrice": np.expm1(final_model.predict(X_test_final))})
submission.to_csv("submission_final.csv", index=False)
print("\nTahminler 'submission_final.csv' olarak kaydedildi.")