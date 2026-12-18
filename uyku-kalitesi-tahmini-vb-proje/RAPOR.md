# Uyku Kalitesi Tahmini — Proje Özet Raporu
**Öğrenci:** Ebubekir Eren Ulutaş — 363425003

## 1. Veri Hazırlama ve Temizleme
- Ham veri setindeki (`sleep_quality_raw.csv`) tekrar eden kayıtlar silinmiştir.
- `Blood Pressure` sütunu `Systolic_BP` ve `Diastolic_BP` olarak, `BMI` sütunu `BMI_Value` ve `BMI_Category` olarak ayrıştırılmıştır.
- Fiziksel olarak imkansız değerler (ör. negatif veya 23.5 saat uyku, 12 bpm nabız, sistolik <= diyastolik) temizlenmiş; uç değerler IQR yöntemiyle sınırlandırılmıştır.
- Eksik sayısal veriler medyan, kategorik veriler mod ile doldurulmuştur. Sonuçta **600 satır x 15 sütun** temiz veri elde edilmiştir.

## 2. Keşifsel Veri Analizi (EDA)
`grafikler/` klasöründe 5 adet grafik üretilmiştir:
1. `01_histogram.png`: Uyku kalitesi ve uyku süresi dağılımları
2. `02_boxplot.png`: Uyku bozukluğu ve BMI kategorisine göre uyku kalitesi
3. `03_heatmap.png`: Sayısal değişkenler arası korelasyon matrisi
4. `04_scatter.png`: Uyku süresi / stres düzeyi ile uyku kalitesi ilişkisi
5. `05_gercek_vs_tahmin.png`: En iyi modelin gerçek vs tahmin grafiği

## 3. Modelleme ve Değerlendirme (5-Fold CV + Data Leakage Kontrolü)
Ölçeklendirme (`StandardScaler`) ve kodlama (`OneHotEncoder`) yalnızca eğitim setine (`X_train`) fit edilecek şekilde `Pipeline` içinde kurulmuştur.

| Model | CV R² | Train R² | Test R² | Test RMSE | Test MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Linear Regression (Seçilen)** | **0.8476** | **0.8657** | **0.8458** | **0.5070** | **0.3782** |
| Decision Tree (Optimize) | — | — | 0.7071 | 0.6988 | 0.5535 |
| Decision Tree (Başlangıç) | 0.5863 | 1.0000 | 0.6236 | 0.7921 | 0.6083 |
| Polynomial Regression (deg=2) | 0.5826 | 0.9181 | 0.3101 | 1.0725 | 0.6964 |

- **Aşırı Öğrenme (Overfitting) Analizi:** Başlangıç Decision Tree modeli eğitim setini ezberlemiştir (Train R²: 1.00, Test R²: 0.6236). `GridSearchCV` ile optimize edildiğinde (`max_depth=8`, `min_samples_leaf=6`, `min_samples_split=2`) genelleme başarısı artmış ve Test R² **0.7071**'e yükselmiştir.
- **Final Karar:** En düşük hata (RMSE: 0.5070) ve en yüksek R² (0.8458) değerine sahip **Linear Regression** modeli `best_sleep_model.joblib` olarak kaydedilmiştir.

## 4. API Entegrasyonu
FastAPI ile `api.py` üzerinden `/predict` uç noktası oluşturulmuştur. Kullanıcı yaşam tarzı verilerini JSON olarak gönderip 1-10 arası tahmini uyku kalitesi ve değerlendirme ("İyi"/"Orta"/"Düşük") çıktısı alabilir.
