import numpy as np
import pandas as pd

# -------------------------------------------------------------------------
# 0. VERİNİN YÜKLENMESİ VE İLK ÖZET
# Gerekçe: Ham veri setini yükleyip temizleme öncesi/sonrası farkları
# net biçimde raporlayabilmek için başlangıç durumunu kaydediyoruz.
# -------------------------------------------------------------------------
df = pd.read_csv("sleep_quality_raw.csv")
initial_shape = df.shape
initial_nulls = df.isna().sum().to_dict()
initial_dups = int(df.duplicated().sum())

print(f"Başlangıç boyutu: {initial_shape[0]} satır x {initial_shape[1]} sütun")
print(f"Başlangıç tekrar eden satır sayısı: {initial_dups}")

# Tekrar eden kayıtları temizleme (modelde ağırlık şişmesini ve sızıntıyı önler)
df = df.drop_duplicates().reset_index(drop=True)

# -------------------------------------------------------------------------
# 1. KAN BASINCI (BLOOD PRESSURE) VE BMI ALANLARININ AYRIŞTIRILMASI
# Gerekçe: "125/82" gibi birleşik metinler sayısal modellemeye doğrudan
# giremez; "24.3 (Normal)" gibi birleşik BMI alanları ise hem sürekli
# sayısal değeri hem de yaşam tarzı/kilo sınıfını ayrı ayrı taşır.
# -------------------------------------------------------------------------
if "Blood Pressure" in df.columns:
    bp_parts = df["Blood Pressure"].astype(str).str.extract(
        r"^\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*$"
    )
    df["Systolic_BP"] = pd.to_numeric(bp_parts[0], errors="coerce")
    df["Diastolic_BP"] = pd.to_numeric(bp_parts[1], errors="coerce")

    # Sistolik basıncın diyastolik basınçtan küçük/eşit olması ölçüm hatasıdır
    invalid_bp = (
        df["Systolic_BP"].notna()
        & df["Diastolic_BP"].notna()
        & (df["Systolic_BP"] <= df["Diastolic_BP"])
    )
    df.loc[invalid_bp, ["Systolic_BP", "Diastolic_BP"]] = np.nan
    df = df.drop(columns=["Blood Pressure"])

if "BMI" in df.columns:
    # Örn: "24.3 (Normal)" -> BMI_Value: 24.3, BMI_Category: "Normal"
    bmi_num = pd.to_numeric(
        df["BMI"].astype(str).str.extract(r"(\d+(?:\.\d+)?)")[0],
        errors="coerce",
    )
    bmi_cat = (
        df["BMI"]
        .astype(str)
        .str.extract(r"\(([^)]+)\)")[0]
        .str.strip()
    )
    # Metin içinde parantez yoksa doğrudan kategori metnini al
    bmi_cat = bmi_cat.fillna(df["BMI"].where(bmi_num.isna()))

    df["BMI_Value"] = bmi_num
    df["BMI_Category"] = bmi_cat.replace({"Normal Weight": "Normal"})
    df = df.drop(columns=["BMI"])

# -------------------------------------------------------------------------
# 2. ANORMALLİKLERİN VE AYKIRI DEĞERLERİN (OUTLIER) TEMİZLENMESİ
# Gerekçe: Fiziksel olarak imkansız değerler (ör. 23.5 saat veya -2 saat
# uyku, 12 bpm nabız, 25 stres skoru) önce NaN'a çevrilir; ardından kalan
# uç değerler IQR yöntemiyle sınırlandırılır.
# -------------------------------------------------------------------------
physiological_limits = {
    "Age": (10, 100),
    "Sleep Duration": (1.0, 16.0),
    "Quality of Sleep": (1.0, 10.0),
    "Physical Activity Level": (0.0, 240.0),
    "Stress Level": (1.0, 10.0),
    "Heart Rate": (35.0, 210.0),
    "Daily Steps": (0.0, 50000.0),
    "Systolic_BP": (70.0, 240.0),
    "Diastolic_BP": (40.0, 140.0),
    "BMI_Value": (12.0, 65.0),
}

anomaly_counts = {}
for col, (min_val, max_val) in physiological_limits.items():
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        mask = df[col].notna() & ((df[col] < min_val) | (df[col] > max_val))
        anomaly_counts[col] = int(mask.sum())
        df.loc[mask, col] = np.nan

# Hedef değişken (Quality of Sleep) eksikse satırı düşür
if "Quality of Sleep" in df.columns:
    df = df.dropna(subset=["Quality of Sleep"]).reset_index(drop=True)

# Sürekli sayısal sütunlarda IQR (1.5 * IQR) outlier kırpma (Winsorization)
iqr_cols = [
    c for c in ["Sleep Duration", "Physical Activity Level", "Heart Rate", "Daily Steps", "Systolic_BP", "Diastolic_BP", "BMI_Value"]
    if c in df.columns
]
iqr_clipped_counts = {}
for col in iqr_cols:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    if iqr > 0:
        low = q1 - 1.5 * iqr
        high = q3 + 1.5 * iqr
        clipped = int(((df[col] < low) | (df[col] > high)).sum())
        iqr_clipped_counts[col] = clipped
        df[col] = df[col].clip(lower=low, upper=high)

# -------------------------------------------------------------------------
# 3. EKSİK YAŞAM TARZI VE DİĞER KAYITLARIN DOLDURULMASI
# Gerekçe: Sayısal yaşam tarzı/ölçüm değişkenlerinde uç değerlerden
# etkilenmeyen 'medyan', kategorik değişkenlerde ise en sık görülen
# sınıf ('mod') kullanılarak eksik kayıtlar tamamlanır.
# -------------------------------------------------------------------------
num_cols = df.select_dtypes(include=[np.number]).columns
cat_cols = df.select_dtypes(exclude=[np.number]).columns

for col in num_cols:
    if df[col].isna().any():
        df[col] = df[col].fillna(df[col].median())

for col in cat_cols:
    if df[col].isna().any():
        mode_val = df[col].mode(dropna=True)
        df[col] = df[col].fillna(mode_val.iloc[0] if not mode_val.empty else "Unknown")

# -------------------------------------------------------------------------
# 4. TEMİZLİK ÖZETİ VE KAYIT
# -------------------------------------------------------------------------
print("\n--- Temizlik Özeti ---")
print("Fiziksel anomali sayıları:", anomaly_counts)
print("IQR kırpılan aykırı değer sayıları:", iqr_clipped_counts)
print("Kalan toplam NaN değeri:", int(df.isna().sum().sum()))
print(f"Son boyut: {df.shape[0]} satır x {df.shape[1]} sütun")

df.to_csv("sleep_quality_step1_clean.csv", index=False)
print(df.head(10).to_string())