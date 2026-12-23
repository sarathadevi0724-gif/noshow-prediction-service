
import joblib
import pandas as pd

from datetime import date
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "noshow_model.pkl"

model = joblib.load(MODEL_PATH)


app = FastAPI(
    title="Medical Appointment No-Show Prediction API",
    description="Predicts the likelihood of a patient missing an appointment.",
    version="3.0"
)


# Input validation
class AppointmentData(BaseModel):
    Gender: str
    Age: int = Field(ge=0, le=110)
    Neighbourhood: str
    Scholarship: int = Field(ge=0, le=1)
    Hipertension: int = Field(ge=0, le=1)
    Diabetes: int = Field(ge=0, le=1)
    Alcoholism: int = Field(ge=0, le=1)
    Handcap: int = Field(ge=0, le=4)

    # Dates supplied by booking staff
    ScheduledDay: date
    AppointmentDay: date


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict(data: AppointmentData):

    # Calculate waiting days internally
    waiting_days = (
        data.AppointmentDay - data.ScheduledDay
    ).days

    # Reject appointments scheduled before booking
    if waiting_days < 0:
        raise HTTPException(
            status_code=422,
            detail="AppointmentDay cannot be earlier than ScheduledDay."
        )

    # Prepare model input
    input_data = pd.DataFrame([{
        "Gender": data.Gender,
        "Age": data.Age,
        "Neighbourhood": data.Neighbourhood,
        "Scholarship": data.Scholarship,
        "Hipertension": data.Hipertension,
        "Diabetes": data.Diabetes,
        "Alcoholism": data.Alcoholism,
        "Handcap": data.Handcap,
        "waiting_days": waiting_days,
        "appointment_weekday": data.AppointmentDay.weekday(),
        "appointment_month": data.AppointmentDay.month
    }])

    # Predict probability
    probability = float(
        model.predict_proba(input_data)[0][1]
    )

    prediction = int(probability >= 0.5)

    # Assign risk level
    if probability >= 0.60:
        risk = "High"
    elif probability >= 0.30:
        risk = "Medium"
    else:
        risk = "Low"

    return {
        "no_show_prediction": prediction,
        "no_show_probability": round(probability, 4),
        "risk_level": risk,
        "waiting_days": waiting_days
    }
