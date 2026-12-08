import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.base import clone


def is_text_column(series):
    """
    Sütun metin içeriyor mu? pandas 2'de metin sütunları 'object', pandas 3'te 'str' tipindedir.
    Eskiden kullanılan `dtype == "O"` kontrolü pandas 3'te metin sütunlarını yakalamaz.
    """
    return pd.api.types.is_object_dtype(series.dtype) or pd.api.types.is_string_dtype(series.dtype)


def grab_col_names(dataframe, cat_th=10, car_th=20):
    """
    Veri setindeki kategorik, numerik ve kategorik fakat kardinal değişkenleri ayırır.
    """
    cat_cols = [col for col in dataframe.columns if is_text_column(dataframe[col])]
    num_but_cat = [col for col in dataframe.columns if
                   dataframe[col].nunique() < cat_th and not is_text_column(dataframe[col])]
    cat_but_car = [col for col in dataframe.columns if
                   dataframe[col].nunique() > car_th and is_text_column(dataframe[col])]

    cat_cols = cat_cols + num_but_cat
    cat_cols = [col for col in cat_cols if col not in cat_but_car]

    num_cols = [col for col in dataframe.columns if not is_text_column(dataframe[col])]
    num_cols = [col for col in num_cols if col not in (num_but_cat + ["Id", "SalePrice", "is_train"])]

    return cat_cols, cat_but_car, num_cols


def rare_analyser(dataframe, target, cat_cols):
    """
    Kategorik değişkenlerin sınıflarının frekansını ve hedef değişkenle olan ilişkisini analiz eder.
    """
    for col in cat_cols:
        print(f"{col} : {dataframe[col].nunique()} Sınıf")
        print(pd.DataFrame({"COUNT": dataframe[col].value_counts(),
                            "RATIO": dataframe[col].value_counts() / len(dataframe),
                            "TARGET_MEAN": dataframe.groupby(col)[target].mean()}), end="\n\n\n")


def rare_encoder(dataframe, rare_perc):
    """
    Belirlenen eşik değerin (rare_perc) altında kalan sınıfları 'Rare' adı altında toplar.
    """
    temp_df = dataframe.copy()
    rare_columns = [col for col in temp_df.columns if is_text_column(temp_df[col])
                    and (temp_df[col].value_counts() / len(temp_df) < rare_perc).any(axis=None)]

    for r_col in rare_columns:
        tmp = temp_df[r_col].value_counts() / len(temp_df)
        rare_labels = tmp[tmp < rare_perc].index
        temp_df[r_col] = np.where(temp_df[r_col].isin(rare_labels), "Rare", temp_df[r_col])

    return temp_df


def quick_missing_imp(dataframe, num_method="median", cat_length=20, target="SalePrice"):
    """
    Hızlıca eksik değerleri doldurur. Numerikler için median/mean, kategorikler için mod tercih edilir.
    """
    variables_with_na = [col for col in dataframe.columns if dataframe[col].isnull().sum() > 0]
    for col in variables_with_na:
        if col == target: continue
        if is_text_column(dataframe[col]) or dataframe[col].nunique() <= cat_length:
            dataframe[col] = dataframe[col].fillna(dataframe[col].mode()[0])
        elif not is_text_column(dataframe[col]):
            dataframe[col] = dataframe[col].fillna(
                dataframe[col].median() if num_method == "median" else dataframe[col].mean())
    return dataframe


def outlier_thresholds(dataframe, variable, low_quantile=0.10, upper_quantile=0.90):
    """
    Aykırı değerler için alt ve üst limitleri belirler.
    """
    quantile_one = dataframe[variable].quantile(low_quantile)
    quantile_three = dataframe[variable].quantile(upper_quantile)
    interquantile_range = quantile_three - quantile_one
    up_limit = quantile_three + 1.5 * interquantile_range
    low_limit = quantile_one - 1.5 * interquantile_range
    return low_limit, up_limit


def replace_with_thresholds(dataframe, col_name):
    """
    Aykırı değerleri belirlenen thresholdlar ile baskılar.
    """
    low_limit, up_limit = outlier_thresholds(dataframe, col_name)
    below = dataframe[col_name] < low_limit
    above = dataframe[col_name] > up_limit
    # Baskılanacak değer yoksa hiçbir şey yapma. pandas 3, maske boş olsa bile tam sayı
    # sütuna ondalık limit yazmayı reddeder.
    if not (below.any() or above.any()):
        return
    # Limitler ondalıklı olabilir, tam sayı sütunu önce float yaparız.
    if pd.api.types.is_integer_dtype(dataframe[col_name]):
        dataframe[col_name] = dataframe[col_name].astype("float64")
    dataframe.loc[below, col_name] = low_limit
    dataframe.loc[above, col_name] = up_limit


def hyperparameter_optimization(X, y, classifiers, cv=5):
    """
    Verilen model listesi üzerinden GridSearchCV ile en iyi parametreleri bulur.
    """
    best_models = {}
    for name, classifier, params in classifiers:
        print(f"Optimizing {name}...")
        grid_search = GridSearchCV(classifier, params, cv=cv, n_jobs=-1, verbose=False).fit(X, y)
        final_model = clone(classifier).set_params(**grid_search.best_params_).fit(X, y)
        best_models[name] = final_model
    return best_models


def plot_importance(model, features, num=20):
    """
    Modelin kararlarında hangi değişkenin ne kadar etkili olduğunu görselleştirir.
    """
    feature_imp = pd.DataFrame({'Value': model.feature_importances_, 'Feature': features.columns})
    plt.figure(figsize=(10, 10))
    sns.barplot(x="Value", y="Feature", data=feature_imp.sort_values(by="Value", ascending=False).head(num))
    plt.title('Feature Importance')
    plt.show()


def plot_numerical_distributions(dataframe, variables, target="SalePrice"):
    """
    Hedef değişkenin log dönüşümü öncesi ve sonrası dağılımını yan yana çizer.
    """
    plt.figure(figsize=(12, 5))

    # Normal Dağılım
    plt.subplot(1, 2, 1)
    sns.histplot(dataframe[target], kde=True, color='blue')
    plt.title(f'Original {target} Distribution')

    # Logaritmik Dağılım
    plt.subplot(1, 2, 2)
    sns.histplot(np.log1p(dataframe[target]), kde=True, color='green')
    plt.title(f'Log Transformed {target} Distribution')

    plt.tight_layout()
    plt.show()


def plot_correlation_heatmap(dataframe, cols):
    """
    Belirlenen değişkenler arasındaki korelasyonu ısı haritası olarak gösterir.
    """
    plt.figure(figsize=(12, 10))
    sns.heatmap(dataframe[cols].corr(), annot=False, cmap='RdBu_r', center=0)
    plt.title('Correlation Matrix of Numeric Features')
    plt.show()