from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)
HIGH = {"gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 2, "PhoneService": "Yes",
        "MultipleLines": "No", "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", "MonthlyCharges": 80.0}
LOW = dict(HIGH, gender="Male", Partner="Yes", Dependents="Yes", tenure=60, InternetService="DSL", OnlineSecurity="Yes",
           OnlineBackup="Yes", DeviceProtection="Yes", TechSupport="Yes", Contract="Two year", PaperlessBilling="No",
           PaymentMethod="Credit card (automatic)", MonthlyCharges=55.0)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_high_risk_customer():
    r = client.post("/predict", json=HIGH).json()
    assert r["will_churn"] is True and r["risk"] == "tinggi"


def test_low_risk_customer():
    r = client.post("/predict", json=LOW).json()
    assert r["will_churn"] is False and r["risk"] == "rendah"


def test_invalid_input_rejected():
    assert client.post("/predict", json=dict(HIGH, tenure=-1)).status_code == 422


def test_index_page():
    assert client.get("/").status_code == 200
