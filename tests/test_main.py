from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_root():

    response = client.get("/")

    assert response.status_code == 200


def test_health():

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_positive_prediction():

    response = client.post(
        "/predict",
        json={
            "text": "I love this project."
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["label"] == "POSITIVE"


def test_negative_prediction():

    response = client.post(
        "/predict",
        json={
            "text": "This is the worst thing ever."
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["label"] == "NEGATIVE"


def test_empty_string():

    response = client.post(
        "/predict",
        json={
            "text": ""
        }
    )

    assert response.status_code == 200