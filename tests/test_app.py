from fastapi.testclient import TestClient
import pytest

from app import app


client = TestClient(app)


def valid_payload():
    return {
        "discharge_pressure": 8.5,
        "motor_temperature": 82.0,
        "vibration": 6.2,
        "duty_cycle": 75.0,
        "days_since_service": 90,
        "filter_pressure_drop": 1.1,
        "cooling_airflow": 72.0,
        "standby_compressor": 0,
    }


def test_valid_prediction():
    response = client.post("/predict", json=valid_payload())
    assert response.status_code == 200
    assert response.json()["prediction"] in (0, 1)


def test_second_valid_prediction():
    payload = valid_payload()
    payload.update({
        "motor_temperature": 98.0,
        "vibration": 10.5,
        "duty_cycle": 95.0,
        "cooling_airflow": 45.0,
    })
    response = client.post("/predict", json=payload)
    assert response.status_code == 200


def test_invalid_negative_vibration():
    payload = valid_payload()
    payload["vibration"] = -1.0
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_invalid_duty_cycle():
    payload = valid_payload()
    payload["duty_cycle"] = 101.0
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
