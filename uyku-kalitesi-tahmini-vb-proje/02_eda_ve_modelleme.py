import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Grafik klasörünü oluştur
os.makedirs("grafikler", exist_ok=True)
sns.set_theme(style="whitegrid")

# -------------------------------------------------------------------------
# 1. TEMİZ VERİNİN YÜKLENMESİ
# -------------------------------------------------------------------------
df = pd.read_csv("sleep_quality_step1_clean.csv")
print("Veri yüklendi:", df.shape)

# Person ID modelleme için anlamsızdır, çıkarıyoruz
if "Person ID" in df.columns:
    df_model = df.drop(columns=["Person ID"]).copy()
else:
    df_model = df.copy()

# -------------------------------------------------------------------------
# 2. İSTATİSTİKSEL ÖZET VE KEŞİFSEL VERİ ANALİZİ (EDA)
# -------------------------------------------------------------------------
print("\n--- Temel İstatistiksel Özet (Ortalama, Medyan, Std) ---")
num_cols = df_model.select_dtypes(include=[np.number]).columns.tolist()
stats_df = pd.DataFrame({
    "Ortalama": df_model[num_cols].mean(),
    "Medyan": df_model[num_cols].median(),
    "Std_Sapma": df_model[num_cols].std(),
    "Min": df_model[num_cols].min(),
    "Max": df_model[num_cols].max(),
}).round(2)
print(stats_df)

# GRAFİK 1: Histogram (Uyku Kalitesi ve Uyku Süresi Dağılımı)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.histplot(df_model["Quality of Sleep"], kde=True, bins=18, color="#2a9d8f", ax=axes[0])
axes[0].set_title("Uyku Kalitesi Dağılımı (Histogram)")
axes[0].set_xlabel("Quality of Sleep (1-10)")

sns.histplot(df_model["Sleep Duration"], kde=True, bins=18, color="#457b9d", ax=axes[1])
axes[1].set_title("Uyku Süresi Dağılımı (Histogram)")
axes[1].set_xlabel("Sleep Duration (Saat)")
plt.tight_layout()
plt.savefig("grafikler/01_histogram.png", dpi=150)
plt.close()

# GRAFİK 2: Boxplot (Uyku Bozukluğu ve Stres Seviyesine göre Uyku Kalitesi)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.boxplot(data=df_model, x="Sleep Disorder", y="Quality of Sleep", palette="Set2", ax=axes[0])
axes[0].set_title("Uyku Bozukluğuna Göre Uyku Kalitesi")

sns.boxplot(data=df_model, x="BMI_Category", y="Quality of Sleep", palette="Pastel1", ax=axes[1])
axes[1].set_title("BMI Kategorisine Göre Uyku Kalitesi")
plt.tight_layout()
plt.savefig("grafikler/02_boxplot.png", dpi=150)
plt.close()

# GRAFİK 3: Heatmap (Korelasyon Isı Haritası)
plt.figure(figsize=(10, 7.5))
corr_matrix = df_model[num_cols].corr()
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5)
plt.title("Sayısal Değişkenler Arası Korelasyon Matrisi (Heatmap)")
plt.tight_layout()
plt.savefig("grafikler/03_heatmap.png", dpi=150)
plt.close()

# GRAFİK 4: Scatter (Uyku Süresi ve Stres Düzeyi vs Uyku Kalitesi)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.scatterplot(data=df_model, x="Sleep Duration", y="Quality of Sleep", hue="Stress Level", palette="viridis", alpha=0.8, ax=axes[0])
axes[0].set_title("Uyku Süresi vs Uyku Kalitesi (Stres Renkli)")

sns.scatterplot(data=df_model, x="Stress Level", y="Quality of Sleep", hue="Physical Activity Level", palette="magma", alpha=0.8, ax=axes[1])
axes[1].set_title("Stres Düzeyi vs Uyku Kalitesi (Aktivite Renkli)")
plt.tight_layout()
plt.savefig("grafikler/04_scatter.png", dpi=150)
plt.close()

print("\n4 adet EDA grafiği 'grafikler/' klasörüne kaydedildi.")

# -------------------------------------------------------------------------
# 3. VERİ BÖLME VE ÖN İŞLEME HATTI (DATA LEAKAGE KONTROLÜ)
# -------------------------------------------------------------------------
TARGET = "Quality of Sleep"
X = df_model.drop(columns=[TARGET])
y = df_model[TARGET]

numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

# Eğitim (%80) ve Test (%20) ayrımı
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Ön işleme (Sadece X_train üzerinde fit edilecek şekilde Pipeline içinde)
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)

# -------------------------------------------------------------------------
# 4. MODELLEME (3 FARKLI ALGORİTMA) VE 5-FOLD CROSS-VALIDATION
# -------------------------------------------------------------------------
models = {
    "Linear Regression": Pipeline([
        ("prep", preprocessor),
        ("model", LinearRegression())
    ]),
    "Polynomial Regression (deg=2)": Pipeline([
        ("prep", preprocessor),
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("model", LinearRegression())
    ]),
    "Decision Tree Regressor": Pipeline([
        ("prep", preprocessor),
        ("model", DecisionTreeRegressor(random_state=42))
    ]),
}

cv = KFold(n_splits=5, shuffle=True, random_state=42)
results = []

print("\n--- Başlangıç Modelleri Karşılaştırması ---")
for name, pipe in models.items():
    # Cross-Validation R2
    cv_r2 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2").mean()
    
    # Eğitim ve Test Tahminleri
    pipe.fit(X_train, y_train)
    y_pred_train = pipe.predict(X_train)
    y_pred_test = pipe.predict(X_test)
    
    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    mae = mean_absolute_error(y_test, y_pred_test)
    
    results.append({
        "Model": name,
        "CV R2": round(cv_r2, 4),
        "Train R2": round(train_r2, 4),
        "Test R2": round(test_r2, 4),
        "Test RMSE": round(rmse, 4),
        "Test MAE": round(mae, 4),
    })

results_df = pd.DataFrame(results).sort_values(by="Test R2", ascending=False)
print(results_df.to_string(index=False))

# -------------------------------------------------------------------------
# 5. HİPERPARAMETRE OPTİMİZASYONU (GRIDSEARCHCV)
# -------------------------------------------------------------------------
print("\n--- Karar Ağacı Hiperparametre Optimizasyonu (GridSearchCV) ---")
dt_pipe = Pipeline([
    ("prep", preprocessor),
    ("model", DecisionTreeRegressor(random_state=42))
])

param_grid = {
    "model__max_depth": [3, 4, 5, 6, 8, 10, None],
    "model__min_samples_split": [2, 5, 10, 15],
    "model__min_samples_leaf": [1, 2, 4, 6],
}

grid_dt = GridSearchCV(dt_pipe, param_grid, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
grid_dt.fit(X_train, y_train)

best_dt = grid_dt.best_estimator_
y_pred_dt_opt = best_dt.predict(X_test)
dt_opt_r2 = r2_score(y_test, y_pred_dt_opt)
dt_opt_rmse = np.sqrt(mean_squared_error(y_test, y_pred_dt_opt))
dt_opt_mae = mean_absolute_error(y_test, y_pred_dt_opt)

print("En iyi Decision Tree parametreleri:", grid_dt.best_params_)
print(f"Optimize Decision Tree -> Test R2: {dt_opt_r2:.4f} | RMSE: {dt_opt_rmse:.4f} | MAE: {dt_opt_mae:.4f}")

# Tüm modeller arasından en iyisini seç (Test RMSE'si en düşük olan)
final_candidates = [
    ("Linear Regression", models["Linear Regression"]),
    ("Polynomial Regression (deg=2)", models["Polynomial Regression (deg=2)"]),
    ("Decision Tree (Optimized)", best_dt),
]

best_name = None
best_model = None
best_rmse = float("inf")
final_table = []

for name, m in final_candidates:
    pred = m.predict(X_test)
    r2 = r2_score(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    mae = mean_absolute_error(y_test, pred)
    final_table.append({"Model": name, "Test R2": round(r2, 4), "Test RMSE": round(rmse, 4), "Test MAE": round(mae, 4)})
    if rmse < best_rmse:
        best_rmse = rmse
        best_name = name
        best_model = m

print("\n--- Final Model Kıyaslama Tablosu ---")
final_df = pd.DataFrame(final_table).sort_values(by="Test RMSE")
print(final_df.to_string(index=False))

# En iyi modeli kaydet
model_filename = "best_sleep_model.joblib"
joblib.dump(best_model, model_filename)
print(f"\nEn iyi model '{best_name}' seçildi ve '{model_filename}' olarak kaydedildi!")

# GRAFİK 5: Gerçek vs Tahmin Grafiği (En İyi Model)
y_pred_best = best_model.predict(X_test)
plt.figure(figsize=(7, 6))
plt.scatter(y_test, y_pred_best, alpha=0.7, color="#e76f51")
min_v, max_v = min(y_test.min(), y_pred_best.min()), max(y_test.max(), y_pred_best.max())
plt.plot([min_v, max_v], [min_v, max_v], "k--", lw=2, label="Mükemmel Tahmin Çizgisi")
plt.xlabel("Gerçek Uyku Kalitesi")
plt.ylabel("Tahmin Edilen Uyku Kalitesi")
plt.title(f"Gerçek vs Tahmin ({best_name})")
plt.legend()
plt.tight_layout()
plt.savefig("grafikler/05_gercek_vs_tahmin.png", dpi=150)
plt.close()
