import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(
    title="Uyku Kalitesi Tahmin API",
    description="Ebubekir Eren Ulutaş - Veri Bilimi ve Uygulamalı Makine Öğrenmesi Projesi",
    version="1.0.0"
)

# Kaydedilmiş en iyi modeli (Pipeline dahil) yükle
model = joblib.load("best_sleep_model.joblib")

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

@app.get("/")
def root():
    return {"mesaj": "Uyku Kalitesi Tahmin API çalışıyor. Test için /docs adresine gidin."}

@app.post("/predict")
def predict_sleep_quality(data: SleepInput):
    # Eğitimdeki sütun isimleriyle birebir eşleştir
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

    prediction = float(model.predict(input_df)[0])
    # Skoru 1-10 aralığında sınırla
    prediction = round(max(1.0, min(10.0, prediction)), 2)

    return {
        "tahmini_uyku_kalitesi": prediction,
        "degerlendirme": "İyi" if prediction >= 7.5 else ("Orta" if prediction >= 5.5 else "Düşük")
    }
