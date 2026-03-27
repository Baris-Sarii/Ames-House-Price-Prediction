import pandas as pd
import numpy as np
from helpers import grab_col_names, rare_analyser, plot_numerical_distributions, plot_correlation_heatmap # Importlar güncellendi

# Veri setini belleğe alalım.
df_train = pd.read_csv("data/train.csv")

# Değişkenleri türlerine göre (Kategorik, Numerik, Kardinal) ayrıştıralım (işin mutfağı olan fonksiyon).
cat_cols, cat_but_car, num_cols = grab_col_names(df_train)

# 1. Hedef Değişken Dağılımı (Log Dönüşümü İhtiyacı)
plot_numerical_distributions(df_train, num_cols, target="SalePrice")

# 2. Korelasyon Analizi
plot_correlation_heatmap(df_train, num_cols)

# 3. Eksik Değer Kontrolü
# Hangi değişkende ne kadar boşluk var? En çok can sıkan 20 taneye bakalım.
print("--- Eksik Değerlerin Durumu ---")
print(df_train.isnull().sum().sort_values(ascending=False).head(20))

# 4. Rare (Nadir) Gözlem Analizi
# Sınıf frekansları çok düşük olan kategorikleri avlayalım.
# Modelin gürültüden (noise) arınması için kritik bir adım.
print("\n--- Rare Analizi ---")
rare_analyser(df_train, "SalePrice", cat_cols)

# 5. Numerik Değişken Özetleri
# Aykırı değerler veya dağılım bozuklukları hakkında ön bakışı burada atıyoruz.
print("\n--- Numerik Değişken İstatistikleri ---")
print(df_train[num_cols].describe().T)