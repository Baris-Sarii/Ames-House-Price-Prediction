# 🏠 Ames House Price Prediction: End-to-End Machine Learning Pipeline

Merhaba! Ben **Barış Sarı**. Bu projede, Kaggle'ın klasikleşmiş Ames Housing veri setini kullanarak, ham veriden nihai tahmine uzanan profesyonel bir makine öğrenmesi hattı (pipeline) inşa ettim. Projeyi tasarlarken sadece "yüksek doğruluk" peşinde koşmadım; aynı zamanda **Clean Code**, **Modüler Mimari** ve **Açıklanabilirlik** prensiplerini merkeze koydum.

---

## 🚀 Proje Vizyonu & Mimari Yaklaşım

Bu repo, karmaşık bir veri bilimi probleminin nasıl disiplinli bir yazılım ürününe dönüştürüleceğini gösterir. Projeyi üç ana parçaya böldüm:
* **`helpers.py`**: Tekrarlanan işlemleri (Outlier, Encoding, Visuals) yöneten modüler yardımcı fonksiyonlar.
* **`eda_analysis.py`**: Veri setinin istatistiksel dağılımını ve yapısal sorunlarını analiz ettiğim keşif aşaması.
* **`house_price_pipeline.py`**: Tüm süreci otomatize eden ve en iyi modeli seçen ana üretim hattı.

---

## 🔍 Keşifçi Veri Analizi (EDA) Nüansları

Veriyi incelerken **Rare Analizi** üzerinde titizlikle durdum. Çok düşük frekanslı sınıfların modelde gürültü yaratmasını engellemek için bu sınıfları stratejik bir eşikle (`0.01`) "Rare" çatısı altında topladım.

### 1. Hedef Değişken ve Normallik
Ev fiyatlarının (`SalePrice`) sağa çarpık dağılım sergilediğini saptadım. Modeli matematiksel olarak rahatlatmak için **Log1p** dönüşümü uygulayarak varyansı stabilize ettim.

![Target Distribution](./plots/Target_Distribution_Log_Transform.png)

### 2. Özellikler Arasındaki İlişki (Heatmap)
Çoklu doğrusallık (multicollinearity) riskini yönetmek ve değişkenlerin birbiriyle olan ilişkisini gözlemlemek için korelasyon matrisi kullandım.

![Correlation Heatmap](./plots/Features_Correlation_Heatmap.png)

---

## 🛠️ Feature Engineering: Veriye Değer Katmak

Bir modeli "iyi" yapan şey algoritmadan ziyade veriye bakış açınızdır. Bu projede domain bilgimi kullanarak şu yeni özellikleri türettim:
* **NEW_TotalSF:** Evin toplam yaşam alanını (Bodrum + Katlar) birleştiren güçlü bir metrik.
* **NEW_TotalQual:** Genel kalite ve kondisyon puanlarını harmanlayan hibrit bir skor.
* **NEW_HouseAge:** Binanın yapım ve yenilenme tarihlerinden hesaplanan gerçek yaş.

**Sonuç:** Aşağıdaki grafikte görüleceği üzere, kendi türettiğim değişkenler modelin karar verme mekanizmasında en üst sıralarda yer alıyor.

![Feature Importance](./plots/House_Price_Plot_Importance.png)

---

## 🏆 Model Benchmarking & Sonuçlar

Lineer modellerden (Ridge, Lasso) gelişmiş Boosting algoritmalarına (XGBoost, LightGBM, CatBoost) kadar **12 farklı modeli** 5-Fold Cross Validation ile yarıştırdım. En düşük hata oranına sahip olan model seçilerek hiperparametre optimizasyonu yapılmıştır.

| Model | RMSE (Log) |
| :--- | :--- |
| **CatBoost** | **En İyi Performans** |
| LightGBM | Yüksek Başarı |
| XGBoost | Dengeli Sonuç |

---

## 🧬 Clean Code & MLOps Standartları
* **DRY Prensibi:** `helpers.py` sayesinde kod tekrarı minimize edildi.
* **Reproducibility:** `requirements.txt` ile ortamın her yerde aynı çalışması sağlandı.
* **Modülerlik:** Veri ön işleme ve modelleme adımları birbirinden izole edildi.

---

## 🛠️ Kurulum ve Çalıştırma
Projeyi kendi yerel ortamınızda çalıştırmak için:

1. Bu depoyu klonlayın.
2. Gerekli kütüphaneleri yükleyin:
   ```bash
   pip install -r requirements.txt