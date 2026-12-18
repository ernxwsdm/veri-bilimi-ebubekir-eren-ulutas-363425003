import joblib
import pandas as pd
import random
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

app = FastAPI(
    title="Uyku Kalitesi Tahmin Destek Paneli",
    description="Ebubekir Eren Ulutaş - Veri Bilimi ve Uygulamalı Makine Öğrenmesi Projesi",
    version="2.0.0",
)

# Kaydedilmiş en iyi modeli yükle
model = joblib.load("best_sleep_model.joblib")

# Temiz veri setini örnek/rastgele test vakaları için yükle
try:
    df_sample = pd.read_csv("sleep_quality_step1_clean.csv")
except Exception:
    df_sample = None


class SleepInput(BaseModel):
    Gender: str = Field(..., example="Male")
    Age: int = Field(..., ge=10, le=100, example=28)
    Occupation: str = Field(..., example="Engineer")
    Sleep_Duration: float = Field(..., ge=1.0, le=16.0, example=7.5)
    Physical_Activity_Level: float = Field(..., ge=0, le=240, example=60)
    Stress_Level: int = Field(..., ge=1, le=10, example=4)
    Heart_Rate: float = Field(..., ge=35, le=210, example=70)
    Daily_Steps: float = Field(..., ge=0, le=50000, example=8000)
    Sleep_Disorder: str = Field(..., example="None")
    Systolic_BP: float = Field(..., ge=70, le=240, example=120)
    Diastolic_BP: float = Field(..., ge=40, le=140, example=80)
    BMI_Value: float = Field(..., ge=12, le=65, example=23.5)
    BMI_Category: str = Field(..., example="Normal")


@app.post("/predict")
def predict_sleep_quality(data: SleepInput):
    input_df = pd.DataFrame([{
        "Gender": data.Gender,
        "Age": data.Age,
        "Occupation": data.Occupation,
        "Sleep Duration": data.Sleep_Duration,
        "Physical Activity Level": data.Physical_Activity_Level,
        "Stress Level": data.Stress_Level,
        "Heart Rate": data.Heart_Rate,
        "Daily Steps": data.Daily_Steps,
        "Sleep Disorder": data.Sleep_Disorder,
        "Systolic_BP": data.Systolic_BP,
        "Diastolic_BP": data.Diastolic_BP,
        "BMI_Value": data.BMI_Value,
        "BMI_Category": data.BMI_Category,
    }])

    pred = float(model.predict(input_df)[0])
    pred = round(max(1.0, min(10.0, pred)), 2)

    if pred >= 7.5:
        label = "İyi Uyku Kalitesi"
        color = "#0f766e"
        bg = "#f0fdfa"
        border = "#99f6e4"
        advice = "Uyku süreniz ve yaşam tarzı dengeniz oldukça olumlu görünüyor."
    elif pred >= 5.5:
        label = "Orta Uyku Kalitesi"
        color = "#b45309"
        bg = "#fffbeb"
        border = "#fde68a"
        advice = "Stres yönetimi ve günlük fiziksel aktivite artışı skoru yükseltebilir."
    else:
        label = "Düşük Uyku Kalitesi"
        color = "#b91c1c"
        bg = "#fef2f2"
        border = "#fecaca"
        advice = "Uyku sürenizi artırmanız ve stres kaynaklarını azaltmanız önerilir."

    return {
        "tahmini_uyku_kalitesi": pred,
        "yuzde": round(pred * 10, 1),
        "degerlendirme": label,
        "renk": color,
        "arkaplan": bg,
        "cerceve": border,
        "oneri": advice,
    }


@app.get("/random-case")
def get_random_case():
    if df_sample is None or df_sample.empty:
        return {"error": "Veri seti bulunamadı"}
    row = df_sample.sample(1).iloc[0]
    return {
        "id": int(row["Person ID"]) if "Person ID" in row else random.randint(1, 600),
        "actual": round(float(row["Quality of Sleep"]), 1),
        "Gender": str(row["Gender"]),
        "Age": int(row["Age"]),
        "Occupation": str(row["Occupation"]),
        "Sleep_Duration": float(row["Sleep Duration"]),
        "Physical_Activity_Level": float(row["Physical Activity Level"]),
        "Stress_Level": int(row["Stress Level"]),
        "Heart_Rate": float(row["Heart Rate"]),
        "Daily_Steps": float(row["Daily Steps"]),
        "Sleep_Disorder": str(row["Sleep Disorder"]),
        "Systolic_BP": float(row["Systolic_BP"]),
        "Diastolic_BP": float(row["Diastolic_BP"]),
        "BMI_Value": float(row["BMI_Value"]),
        "BMI_Category": str(row["BMI_Category"]),
    }


@app.get("/", response_class=HTMLResponse)
def index():
    return """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Uyku Kalitesi Tahmin Destek Paneli</title>
<style>
  * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; }
  body { margin: 0; background: #f4f7f8; color: #1e293b; }
  .header {
    background: #ffffff;
    border-bottom: 1px solid #e2e8f0;
    padding: 16px 32px;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .logo {
    width: 40px; height: 40px; border-radius: 10px;
    background: #e6f4f1; color: #0f766e;
    display: flex; align-items: center; justify-content: center;
    font-size: 20px; font-weight: bold;
  }
  .title h1 { margin: 0; font-size: 18px; color: #0f172a; }
  .title p { margin: 2px 0 0; font-size: 12px; color: #64748b; }
  .docs-link {
    font-size: 13px; color: #0f766e; text-decoration: none;
    background: #f0fdfa; border: 1px solid #99f6e4;
    padding: 6px 12px; border-radius: 8px; font-weight: 500;
  }
  .container {
    max-width: 1180px; margin: 28px auto; padding: 0 20px;
    display: grid; grid-template-columns: 1.45fr 1fr; gap: 24px;
    align-items: start;
  }
  .card {
    background: #ffffff; border: 1px solid #e2e8f0;
    border-radius: 16px; padding: 24px;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
  }
  .btn-row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }
  .preset-btn {
    border: 1px solid #cbd5e1; background: #fff; color: #334155;
    padding: 8px 14px; border-radius: 10px; font-size: 13px;
    font-weight: 600; cursor: pointer; transition: 0.15s;
  }
  .preset-btn:hover { background: #f8fafc; }
  .preset-bad { background: #fef2f2; color: #b91c1c; border-color: #fecaca; }
  .preset-good { background: #ecfdf5; color: #047857; border-color: #a7f3d0; }
  .info-banner {
    display: none; background: #f0fdfa; border: 1px solid #99f6e4;
    color: #0f766e; padding: 10px 14px; border-radius: 10px;
    font-size: 13px; margin-bottom: 16px;
  }
  .tabs {
    display: flex; gap: 6px; border-bottom: 1px solid #e2e8f0;
    margin-bottom: 18px;
  }
  .tab {
    padding: 10px 14px; font-size: 13px; font-weight: 600;
    color: #64748b; cursor: pointer; border-bottom: 2px solid transparent;
    background: none; border-top: none; border-left: none; border-right: none;
  }
  .tab.active { color: #0f766e; border-bottom-color: #0f766e; }
  .tab-content { display: none; }
  .tab-content.active { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  .field label {
    display: block; font-size: 12px; font-weight: 600;
    color: #334155; margin-bottom: 5px;
  }
  .field label span { font-weight: 400; color: #94a3b8; }
  .field input, .field select {
    width: 100%; padding: 9px 12px; border: 1px solid #cbd5e1;
    border-radius: 8px; font-size: 14px; color: #0f172a; background: #fff;
  }
  .field input:focus, .field select:focus {
    outline: none; border-color: #0f766e; box-shadow: 0 0 0 3px rgba(15,118,110,0.1);
  }
  .submit-btn {
    margin-top: 20px; width: 100%; padding: 13px;
    background: #0f766e; color: #fff; border: none;
    border-radius: 10px; font-size: 15px; font-weight: 600;
    cursor: pointer; transition: 0.15s;
  }
  .submit-btn:hover { background: #0d9488; }
  .result-box {
    margin-top: 16px; padding: 20px; border-radius: 12px;
    background: #f8fafc; border: 1px solid #e2e8f0;
  }
  .result-tag { font-size: 11px; font-weight: 700; letter-spacing: 0.05em; color: #64748b; text-transform: uppercase; }
  .result-label { font-size: 22px; font-weight: 800; margin: 6px 0 12px; color: #0f172a; }
  .score-row { display: flex; justify-content: space-between; font-size: 13px; font-weight: 600; margin-bottom: 6px; }
  .bar-bg { width: 100%; height: 10px; background: #e2e8f0; border-radius: 99px; overflow: hidden; margin-bottom: 14px; }
  .bar-fill { height: 100%; width: 0%; background: #0f766e; border-radius: 99px; transition: width 0.4s ease; }
  .advice { font-size: 13px; color: #475569; line-height: 1.5; margin: 0; }
  .actual-badge {
    margin-top: 12px; display: none; padding: 8px 12px;
    background: #fff; border: 1px solid #cbd5e1; border-radius: 8px;
    font-size: 12px; color: #334155; font-weight: 600;
  }
  @media (max-width: 860px) {
    .container { grid-template-columns: 1fr; }
    .tab-content.active { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>

<div class="header">
  <div class="brand">
    <div class="logo">🌙</div>
    <div class="title">
      <h1>Uyku Kalitesi Tahmin Destek Paneli</h1>
      <p>Ebubekir Eren Ulutaş — 363425003 | Yaşam Tarzı ve Biyometrik Analiz Arayüzü</p>
    </div>
  </div>
  <a href="/docs" target="_blank" class="docs-link">Swagger API Docs ↗</a>
</div>

<div class="container">
  <!-- SOL PANEL: FORM -->
  <div class="card">
    <div class="btn-row">
      <button class="preset-btn preset-bad" onclick="loadBadCase()">Örnek Vaka: Düşük Kalite</button>
      <button class="preset-btn preset-good" onclick="loadGoodCase()">Örnek Vaka: İyi Kalite</button>
      <button class="preset-btn" onclick="loadRandomCase()">Rastgele Test Vakası</button>
      <button class="preset-btn" onclick="clearForm()">Temizle</button>
    </div>

    <div id="infoBanner" class="info-banner"></div>

    <div class="tabs">
      <button class="tab active" onclick="openTab(0)">1. Uyku & Yaşam Tarzı</button>
      <button class="tab" onclick="openTab(1)">2. Demografi & Sağlık</button>
      <button class="tab" onclick="openTab(2)">3. Fiziksel Ölçümler</button>
    </div>

    <form id="sleepForm" onsubmit="predict(event)">
      <!-- SEKME 1 -->
      <div class="tab-content active" id="tab0">
        <div class="field">
          <label>Uyku Süresi <span>(Sleep Duration, saat)</span></label>
          <input type="number" step="0.1" id="Sleep_Duration" value="7.5" required>
        </div>
        <div class="field">
          <label>Stres Düzeyi <span>(Stress Level, 1-10)</span></label>
          <input type="number" id="Stress_Level" min="1" max="10" value="4" required>
        </div>
        <div class="field">
          <label>Fiziksel Aktivite <span>(dk/gün)</span></label>
          <input type="number" id="Physical_Activity_Level" value="60" required>
        </div>
        <div class="field">
          <label>Günlük Adım Sayısı <span>(Daily Steps)</span></label>
          <input type="number" id="Daily_Steps" value="8000" required>
        </div>
      </div>

      <!-- SEKME 2 -->
      <div class="tab-content" id="tab1">
        <div class="field">
          <label>Cinsiyet <span>(Gender)</span></label>
          <select id="Gender">
            <option value="Male">Male</option>
            <option value="Female">Female</option>
          </select>
        </div>
        <div class="field">
          <label>Yaş <span>(Age)</span></label>
          <input type="number" id="Age" min="10" max="100" value="28" required>
        </div>
        <div class="field">
          <label>Meslek <span>(Occupation)</span></label>
          <select id="Occupation">
            <option>Engineer</option>
            <option>Student</option>
            <option>Doctor</option>
            <option>Teacher</option>
            <option>Software Developer</option>
            <option>Nurse</option>
            <option>Manager</option>
            <option>Accountant</option>
          </select>
        </div>
        <div class="field">
          <label>Uyku Bozukluğu <span>(Sleep Disorder)</span></label>
          <select id="Sleep_Disorder">
            <option value="None">None</option>
            <option value="Insomnia">Insomnia</option>
            <option value="Sleep Apnea">Sleep Apnea</option>
          </select>
        </div>
      </div>

      <!-- SEKME 3 -->
      <div class="tab-content" id="tab2">
        <div class="field">
          <label>Nabız <span>(Heart Rate, bpm)</span></label>
          <input type="number" id="Heart_Rate" value="70" required>
        </div>
        <div class="field">
          <label>BMI Değeri <span>(BMI_Value)</span></label>
          <input type="number" step="0.1" id="BMI_Value" value="23.5" required>
        </div>
        <div class="field">
          <label>Sistolik Tansiyon <span>(Büyük)</span></label>
          <input type="number" id="Systolic_BP" value="120" required>
        </div>
        <div class="field">
          <label>Diyastolik Tansiyon <span>(Küçük)</span></label>
          <input type="number" id="Diastolic_BP" value="80" required>
        </div>
        <div class="field">
          <label>BMI Kategorisi <span>(BMI_Category)</span></label>
          <select id="BMI_Category">
            <option value="Normal">Normal</option>
            <option value="Overweight">Overweight</option>
            <option value="Obese">Obese</option>
            <option value="Underweight">Underweight</option>
          </select>
        </div>
      </div>

      <button type="submit" class="submit-btn">Uyku Kalitesi Tahmini Oluştur</button>
    </form>
  </div>

  <!-- SAĞ PANEL: SONUÇ -->
  <div class="card">
    <h2 style="margin:0 0 6px; font-size:17px;">Değerlendirme Sonucu</h2>
    <p style="margin:0; font-size:13px; color:#64748b;">
      Girilen yaşam tarzı ve sağlık ölçümlerine göre eğitilmiş Linear Regression modelinin tahmini.
    </p>

    <div class="result-box" id="resultBox">
      <div class="result-tag">Tahmin Edilen Skor</div>
      <div class="result-label" id="resLabel">Henüz tahmin yapılmadı</div>

      <div class="score-row">
        <span>Uyku Kalitesi Puanı (1-10)</span>
        <span id="resScore">— / 10</span>
      </div>
      <div class="bar-bg">
        <div class="bar-fill" id="resBar"></div>
      </div>

      <p class="advice" id="resAdvice">Sol taraftan değerleri girin veya hazır örnek vakalardan birini seçip butona tıklayın.</p>
      <div class="actual-badge" id="actualBadge"></div>
    </div>
  </div>
</div>

<script>
  let currentActual = null;
  let currentCaseId = null;

  function openTab(idx) {
    document.querySelectorAll('.tab').forEach((t, i) => t.classList.toggle('active', i === idx));
    document.querySelectorAll('.tab-content').forEach((c, i) => c.classList.toggle('active', i === idx));
  }

  function fillFields(d) {
    for (const [k, v] of Object.entries(d)) {
      const el = document.getElementById(k);
      if (el) el.value = v;
    }
  }

  function showBanner(msg) {
    const b = document.getElementById('infoBanner');
    b.style.display = 'block';
    b.textContent = msg;
  }

  function loadGoodCase() {
    currentActual = null; currentCaseId = null;
    fillFields({
      Gender: "Female", Age: 27, Occupation: "Engineer", Sleep_Duration: 8.4,
      Physical_Activity_Level: 80, Stress_Level: 3, Heart_Rate: 64, Daily_Steps: 10500,
      Sleep_Disorder: "None", Systolic_BP: 114, Diastolic_BP: 74, BMI_Value: 21.8, BMI_Category: "Normal"
    });
    showBanner("Sağlıklı ve düzenli bir örnek profil yüklendi. Şimdi 'Uyku Kalitesi Tahmini Oluştur' butonuna tıklayın.");
  }

  function loadBadCase() {
    currentActual = null; currentCaseId = null;
    fillFields({
      Gender: "Male", Age: 45, Occupation: "Manager", Sleep_Duration: 4.8,
      Physical_Activity_Level: 20, Stress_Level: 9, Heart_Rate: 84, Daily_Steps: 2800,
      Sleep_Disorder: "Insomnia", Systolic_BP: 148, Diastolic_BP: 96, BMI_Value: 32.4, BMI_Category: "Obese"
    });
    showBanner("Yüksek stresli ve yetersiz uykulu örnek profil yüklendi. Şimdi 'Uyku Kalitesi Tahmini Oluştur' butonuna tıklayın.");
  }

  async function loadRandomCase() {
    const res = await fetch('/random-case');
    const data = await res.json();
    if (data.error) return;
    currentActual = data.actual;
    currentCaseId = data.id;
    fillFields(data);
    showBanner(`Veri setinden gerçek bir vaka yüklendi (Vaka #${data.id}). Tahmin butonuna basarak gerçek skorla karşılaştırın.`);
  }

  function clearForm() {
    currentActual = null; currentCaseId = null;
    document.getElementById('infoBanner').style.display = 'none';
    document.getElementById('actualBadge').style.display = 'none';
    document.getElementById('resLabel').textContent = 'Henüz tahmin yapılmadı';
    document.getElementById('resScore').textContent = '— / 10';
    document.getElementById('resBar').style.width = '0%';
    document.getElementById('resultBox').style.background = '#f8fafc';
    document.getElementById('resultBox').style.borderColor = '#e2e8f0';
  }

  async function predict(e) {
    e.preventDefault();
    const payload = {
      Gender: document.getElementById('Gender').value,
      Age: parseInt(document.getElementById('Age').value),
      Occupation: document.getElementById('Occupation').value,
      Sleep_Duration: parseFloat(document.getElementById('Sleep_Duration').value),
      Physical_Activity_Level: parseFloat(document.getElementById('Physical_Activity_Level').value),
      Stress_Level: parseInt(document.getElementById('Stress_Level').value),
      Heart_Rate: parseFloat(document.getElementById('Heart_Rate').value),
      Daily_Steps: parseFloat(document.getElementById('Daily_Steps').value),
      Sleep_Disorder: document.getElementById('Sleep_Disorder').value,
      Systolic_BP: parseFloat(document.getElementById('Systolic_BP').value),
      Diastolic_BP: parseFloat(document.getElementById('Diastolic_BP').value),
      BMI_Value: parseFloat(document.getElementById('BMI_Value').value),
      BMI_Category: document.getElementById('BMI_Category').value
    };

    const res = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const out = await res.json();

    const box = document.getElementById('resultBox');
    box.style.background = out.arkaplan;
    box.style.borderColor = out.cerceve;

    const lbl = document.getElementById('resLabel');
    lbl.textContent = out.degerlendirme;
    lbl.style.color = out.renk;

    document.getElementById('resScore').textContent = `${out.tahmini_uyku_kalitesi} / 10`;
    const bar = document.getElementById('resBar');
    bar.style.width = `${out.yuzde}%`;
    bar.style.background = out.renk;

    document.getElementById('resAdvice').textContent = out.oneri;

    const badge = document.getElementById('actualBadge');
    if (currentActual !== null) {
      badge.style.display = 'block';
      badge.textContent = `Vaka #${currentCaseId} — Gerçek Uyku Kalitesi Skoru: ${currentActual} / 10`;
    } else {
      badge.style.display = 'none';
    }
  }
</script>
</body>
</html>"""
