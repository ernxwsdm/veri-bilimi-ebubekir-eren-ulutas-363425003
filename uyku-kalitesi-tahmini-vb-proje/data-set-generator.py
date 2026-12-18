import numpy as np
import pandas as pd

# Tekrarlanabilirlik için sabit seed
rng = np.random.default_rng(42)
n_samples = 600

# 1. Demografik ve Yaşam Tarzı Özellikleri
genders = rng.choice(["Male", "Female"], size=n_samples)
ages = rng.integers(18, 66, size=n_samples)
occupations = rng.choice(
    ["Engineer", "Student", "Doctor", "Teacher", "Software Developer", "Nurse", "Manager", "Accountant"],
    size=n_samples,
)

# Uyku süresi (saat) - ortalama 7.0, std 1.1
sleep_duration = np.round(rng.normal(7.0, 1.1, size=n_samples).clip(4.2, 9.8), 1)

# Fiziksel aktivite seviyesi (günlük dakika: 20 - 95 arası)
physical_activity = rng.integers(20, 96, size=n_samples)

# Stres düzeyi (1-10): Uyku süresi kısaldıkça ve aktivite düştükçe stres artma eğiliminde
stress_base = 8.5 - 0.55 * (sleep_duration - 5.0) - 0.02 * (physical_activity - 30) + rng.normal(0, 1.2, size=n_samples)
stress_level = np.rint(stress_base).clip(1, 10).astype(int)

# Günlük adım sayısı (fiziksel aktivite ile pozitif ilişkili)
daily_steps = (physical_activity * 95 + rng.normal(1200, 900, size=n_samples)).clip(1500, 15000).astype(int)

# Nabız (stres ile hafif pozitif, fiziksel aktivite ile hafif negatif ilişkili)
heart_rate = np.rint(68 + 1.1 * stress_level - 0.08 * physical_activity + rng.normal(0, 4.5, size=n_samples)).clip(52, 105).astype(int)

# Boy (cm) ve Kilo (kg) üzerinden gerçekçi BMI ve birleşik BMI alanı üretimi
heights_cm = np.where(
    genders == "Male",
    rng.normal(176, 7, size=n_samples),
    rng.normal(163, 6, size=n_samples),
).round(1)
bmi_numeric = np.round(rng.normal(25.2, 4.2, size=n_samples).clip(17.5, 39.5), 1)
weights_kg = np.round(bmi_numeric * ((heights_cm / 100.0) ** 2), 1)

def bmi_label(val):
    if val < 18.5:
        return "Underweight"
    elif val < 25.0:
        return "Normal"
    elif val < 30.0:
        return "Overweight"
    else:
        return "Obese"

# Proje planındaki "kan basıncı/BMI gibi alanların ayrıştırılması" maddesine uygun format:
# Örn: "24.3 (Normal)" ve "124/82"
bmi_combined = [f"{b} ({bmi_label(b)})" for b in bmi_numeric]

# Kan basıncı (Sistolik / Diyastolik) - Yaş, BMI ve Stres ile ilişkili
systolic = np.rint(102 + 0.25 * ages + 0.55 * bmi_numeric + 0.9 * stress_level + rng.normal(0, 5, size=n_samples)).clip(95, 165).astype(int)
diastolic = np.rint(systolic * 0.65 + rng.normal(0, 3, size=n_samples)).clip(60, 105).astype(int)
blood_pressure = [f"{s}/{d}" for s, d in zip(systolic, diastolic)]

# Uyku bozukluğu kategorisi
disorder_probs = np.where(
    (bmi_numeric > 30) | (stress_level >= 8),
    "Sleep Apnea",
    np.where((stress_level >= 6) & (sleep_duration < 6.2), "Insomnia", "None"),
)
# Gerçekçi rastgelelik ekle
random_override = rng.random(n_samples) < 0.25
disorder_probs[random_override] = rng.choice(["None", "Insomnia", "Sleep Apnea"], size=random_override.sum(), p=[0.65, 0.20, 0.15])

# Hedef Değişken: Uyku Kalitesi Skoru (1-10)
# Uyku süresi ve fiziksel aktivite pozitif; stres ve yüksek BMI negatif etkiler
quality_raw = (
    3.2
    + 0.72 * sleep_duration
    - 0.38 * stress_level
    + 0.015 * physical_activity
    - 0.04 * (bmi_numeric - 22.0)
    + rng.normal(0, 0.45, size=n_samples)
)
quality_of_sleep = np.round(quality_raw.clip(1.0, 10.0), 1)

df = pd.DataFrame({
    "Person ID": np.arange(1, n_samples + 1),
    "Gender": genders,
    "Age": ages,
    "Occupation": occupations,
    "Sleep Duration": sleep_duration,
    "Quality of Sleep": quality_of_sleep,
    "Physical Activity Level": physical_activity,
    "Stress Level": stress_level,
    "BMI": bmi_combined,
    "Blood Pressure": blood_pressure,
    "Heart Rate": heart_rate,
    "Daily Steps": daily_steps,
    "Sleep Disorder": disorder_probs,
})

# =========================================================================
# 1. HAFTA TEMİZLEME ADIMLARINI TEST ETMEK İÇİN BİLİNÇLİ KİRLİ VERİ EKLEME
# =========================================================================

# A) Eksik Yaşam Tarzı / Ölçüm Kayıtları (NaN ve metinsel boşluklar)
for col, frac in [
    ("Physical Activity Level", 0.05),
    ("Stress Level", 0.04),
    ("Sleep Duration", 0.03),
    ("Daily Steps", 0.04),
    ("Heart Rate", 0.03),
    ("BMI", 0.03),
    ("Blood Pressure", 0.03),
]:
    nan_idx = rng.choice(df.index, size=int(n_samples * frac), replace=False)
    df.loc[nan_idx, col] = np.nan

# B) Fiziksel Anormallikler ve Outlier Kayıtlar
df.loc[5, "Sleep Duration"] = 23.5       # Fiziksel olarak imkansız uyku süresi
df.loc[18, "Sleep Duration"] = -2.0      # Negatif uyku süresi
df.loc[33, "Stress Level"] = 25          # 1-10 skalası dışı anormallik
df.loc[47, "Heart Rate"] = 12            # Hatalı sensör/nabız kaydı
df.loc[62, "Blood Pressure"] = "75/130"  # Sistolik < Diyastolik hatası
df.loc[89, "Daily Steps"] = 95000        # Aşırı uç değer (outlier)

# C) Tekrar Eden (Duplicate) Satırlar
duplicates = df.iloc[[10, 25, 40, 55, 70, 85]].copy()
df = pd.concat([df, duplicates], ignore_index=True)

# Satırları karıştır
df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

# Kaydet
OUTPUT_FILE = "sleep_quality_raw.csv"
df.to_csv(OUTPUT_FILE, index=False)

print(f"'{OUTPUT_FILE}' başarıyla oluşturuldu! Toplam satır: {len(df)}, Sütun: {df.shape[1]}")
print(df.head(8))