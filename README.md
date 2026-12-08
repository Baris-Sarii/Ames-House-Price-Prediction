# 🏠 Ames House Price Prediction: End-to-End Machine Learning Pipeline

Merhaba! Ben **Barış Sarı**. Bu projede, Kaggle'ın klasikleşmiş Ames Housing veri setini kullanarak, ham veriden nihai tahmine uzanan bir makine öğrenmesi hattı (pipeline) inşa ettim. Projeyi tasarlarken sadece "yüksek doğruluk" peşinde koşmadım; aynı zamanda **Clean Code**, **Modüler Mimari** ve **Açıklanabilirlik** prensiplerini merkeze koydum.

Veri seti: [House Prices: Advanced Regression Techniques (Kaggle)](https://www.kaggle.com/c/house-prices-advanced-regression-techniques). `train.csv` ve `test.csv` dosyaları `data/` klasöründe hazır.

---

## 🚀 Proje Vizyonu & Mimari Yaklaşım

Projeyi üç ana parçaya böldüm:
* **`helpers.py`**: Tekrarlanan işlemleri (aykırı değer, encoding, görselleştirme) yöneten modüler yardımcı fonksiyonlar.
* **`eda_analysis.py`**: Veri setinin istatistiksel dağılımını ve yapısal sorunlarını analiz ettiğim keşif aşaması.
* **`house_price_pipeline.py`**: Veri hazırlığından modellemeye ve tahmin dosyası üretmeye kadar tüm süreci çalıştıran ana hat.

---

## 🔍 Keşifçi Veri Analizi (EDA) Nüansları

Veriyi incelerken **Rare Analizi** üzerinde titizlikle durdum. Çok düşük frekanslı sınıfların modelde gürültü yaratmasını engellemek için bu sınıfları bir eşikle (`0.01`) "Rare" çatısı altında topladım.

### 1. Hedef Değişken ve Normallik
Ev fiyatlarının (`SalePrice`) sağa çarpık dağılım sergilediğini saptadım. Modeli rahatlatmak için **Log1p** dönüşümü uygulayarak varyansı stabilize ettim. Tahminler üretilirken dönüşüm `expm1` ile geri alınır.

![Target Distribution](./plots/Target_Distribution_Log_Transform.png)

### 2. Özellikler Arasındaki İlişki (Heatmap)
Çoklu doğrusallık (multicollinearity) riskini gözlemlemek ve değişkenlerin birbiriyle olan ilişkisini görmek için korelasyon matrisi kullandım.

![Correlation Heatmap](./plots/Features_Correlation_Heatmap.png)

---

## 🛠️ Feature Engineering: Veriye Değer Katmak

Bir modeli "iyi" yapan şey algoritmadan ziyade veriye bakış açınızdır. Bu projede domain bilgimi kullanarak şu yeni özellikleri türettim:
* **NEW_TotalSF:** Evin toplam yaşam alanı (bodrum + 1. kat + 2. kat).
* **NEW_TotalBath:** Tam ve yarım banyoların (bodrum dahil) ağırlıklı toplamı.
* **NEW_HouseAge:** Satış yılı ile yapım yılı arasındaki fark.
* **NEW_IsRenovated:** Evin yapımından sonra yenilenip yenilenmediği (0/1).
* **NEW_GarageScore:** Garaj alanı ile araç kapasitesinin çarpımı.
* **NEW_TotalQual:** Genel kalite ve kondisyon puanlarını toplayan hibrit bir skor.

Kalite derecelerini içeren kategorik değişkenler (`Ex`, `Gd`, `TA`, ...) sıralı sayısal skorlara çevrildi, eksik değerler anlamlı yerlerde `"No"` ile ya da mahalle bazında medyanla dolduruldu.

**Sonuç:** Aşağıdaki grafikte görüleceği üzere, türettiğim değişkenler (`NEW_TotalSF` 1., `NEW_TotalQual` 3., `NEW_GarageScore` 5., `NEW_TotalBath` 6., `NEW_HouseAge` 9. sırada) final CatBoost modelinin en önemli 10 özelliği arasında yer alıyor. Grafik, güncel betikle üretilmiştir.

![Feature Importance](./plots/House_Price_Plot_Importance.png)

---

## 🏆 Model Karşılaştırması

Lineer modellerden (Linear, Ridge, Lasso, ElasticNet), KNN, SVR ve ağaç tabanlı modellere (CART, Random Forest, GBM) ve gelişmiş Boosting algoritmalarına (XGBoost, LightGBM, CatBoost) kadar **12 farklı modeli** 5-Fold Cross Validation ile `log1p(SalePrice)` üzerinde RMSE metriğiyle karşılaştırıyorum. Sonuçlar betik çalıştırıldığında konsola yazdırılır. Düşük olan daha iyidir.

| # | Model | RMSE (log) |
| :-: | :--- | :---: |
| 1 | **CatBoost** | **0.1214** |
| 2 | GBM | 0.1271 |
| 3 | LightGBM | 0.1325 |
| 4 | Ridge | 0.1415 |
| 5 | Random Forest | 0.1415 |
| 6 | XGBoost | 0.1426 |
| 7 | Linear Regression | 0.1530 |
| 8 | ElasticNet | 0.1770 |
| 9 | Lasso | 0.1839 |
| 10 | SVR | 0.1985 |
| 11 | KNN | 0.2050 |
| 12 | CART | 0.2090 |

Değerler 5-fold CV ortalamasıdır ve varsayılan parametrelerle elde edilmiştir. `random_state` verilmeyen modellerde (CART, Random Forest, GBM) tekrar çalıştırmada küçük sapmalar olabilir (örneğin CART ikinci çalıştırmada 0.2028 çıktı). CatBoost sabit tohumla çalıştığı için sonucu her seferinde aynıdır.

Final tahmin **CatBoost** ile üretilir (`random_state=42`). Model seçimi şu an koda sabit yazılmıştır, otomatik seçim yoktur.

`helpers.py` içinde `GridSearchCV` tabanlı bir `hyperparameter_optimization` fonksiyonu bulunur. Ana hat şu an modelleri varsayılan parametrelerle çalıştırır, hiperparametre ayarı bir sonraki adımdır.

---

## 🧬 Kod Kalitesi
* **DRY Prensibi:** `helpers.py` sayesinde kod tekrarı azaltıldı.
* **Modülerlik:** Keşif, yardımcı fonksiyonlar ve modelleme ayrı dosyalarda.
* **Tekrarlanabilirlik:** `requirements.txt` içindeki sürümler sabitlenmiştir. Proje Python 3.12 ve bu sürümlerle test edildi. Kod ayrıca `pandas` 3.1.2 ile de çalışır ve her iki sürümde aynı tahmin dosyasını üretir. (pandas 3, metin sütunlarını `object` yerine `str` tipinde tutar ve tam sayı sütunlara ondalık değer yazmayı reddeder. `helpers.py` bu iki farkı karşılar.)

---

## 🛠️ Kurulum ve Çalıştırma

1. Bu depoyu klonlayın.
2. Gerekli kütüphaneleri yükleyin:
   ```bash
   pip install -r requirements.txt
   ```
3. Keşifçi analizi çalıştırın (grafikler açılır, istatistikler konsola yazılır):
   ```bash
   python eda_analysis.py
   ```
4. Ana hattı çalıştırın. Model skorları konsola yazdırılır, tahminler `submission_final.csv` dosyasına kaydedilir:
   ```bash
   python house_price_pipeline.py
   ```

Depoda ayrıca daha önce üretilmiş bir tahmin dosyası (`submission_house_prices.csv`) bulunur.
