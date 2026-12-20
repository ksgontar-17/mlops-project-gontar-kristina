import pickle
import pytest
from fastapi.testclient import TestClient
import api

PAYLOAD = {
    "latitude": 51.51,
    "longitude": -0.12,
    "accommodates": 2,
    "bathrooms": 1.0,
    "bedrooms": 1.0,
    "beds": 1.0,
    "minimum_nights": 2,
    "neighbourhood_cleansed": "Westminster",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt",
}


@pytest.fixture
def client(tmp_path, monkeypatch, fitted_pipeline):
    model_path = tmp_path / "model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(fitted_pipeline, f)
    monkeypatch.setattr(api, "MODEL_PATH", model_path)

    with TestClient(api.app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_returns_price(client):
    response = client.post("/predict", json=PAYLOAD)

    assert response.status_code == 200
    assert response.json()["price"] > 0


def test_predict_works_without_optional_fields(client):
    optional = ("bathrooms", "bedrooms", "beds", "minimum_nights")
    payload = {k: v for k, v in PAYLOAD.items() if k not in optional}

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json()["price"] > 0


def test_predict_rejects_incomplete_request(client):
    payload = {k: v for k, v in PAYLOAD.items() if k != "room_type"}

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
