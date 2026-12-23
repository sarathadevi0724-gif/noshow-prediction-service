
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)


def valid_payload():
    return {
        "Gender": "F",
        "Age": 35,
        "Neighbourhood": "JARDIM DA PENHA",
        "Scholarship": 0,
        "Hipertension": 0,
        "Diabetes": 0,
        "Alcoholism": 0,
        "Handcap": 0,
        "ScheduledDay": "2026-06-01",
        "AppointmentDay": "2026-06-11"
    }


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_predict():
    response = client.post(
        "/predict",
        json=valid_payload()
    )

    assert response.status_code == 200

    result = response.json()

    assert result["no_show_prediction"] in [0, 1]
    assert 0 <= result["no_show_probability"] <= 1
    assert result["risk_level"] in ["Low", "Medium", "High"]
    assert result["waiting_days"] == 10


def test_invalid_age():
    payload = valid_payload()
    payload["Age"] = 120

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_invalid_appointment_dates():
    payload = valid_payload()
    payload["AppointmentDay"] = "2026-05-30"

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
