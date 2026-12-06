import pytest
from fastapi.testclient import TestClient
from mlops_iac_pipeline.model.model import ModelPredictor


@pytest.fixture
def client(trained_model):
  from mlops_iac_pipeline.api.app import app, get_model
  app.dependency_overrides[get_model] = lambda: ModelPredictor(trained_model)
  with TestClient(app) as c:
    yield c
  app.dependency_overrides.clear()

class TestRoot:
  def test_root_returns_welcome(self, client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.json() == {"message": "Welcome!!!"}

class TestHealth:
  def test_health_returns_healthy(self, client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "Healthy for real!!"}


class TestPredict:
  def test_predict_returns_200_and_float(self, client, sample_input):
    r = client.post("/predict", json=sample_input)
    assert r.status_code == 200
    body = r.json()
    assert set(body.keys()) == {"predictions"}
    assert isinstance(body["predictions"], float)

  def test_predict_matches_model_predictor(self, client, trained_model, sample_input):
    expected = ModelPredictor(trained_model).predict(**sample_input)
    r = client.post("/predict", json=sample_input)
    assert r.json()["predictions"] == pytest.approx(expected)

  def test_missing_required_field_returns_422(self, client, sample_input):
    payload = dict(sample_input)
    payload.pop("Cement")
    r = client.post("/predict", json=payload)
    assert r.status_code == 422
    assert any("Cement" in str(err.get("loc", [])) for err in r.json()["detail"])

  def test_wrong_type_returns_422(self, client, sample_input):
    payload = dict(sample_input, Cement="not-a-number")
    r = client.post("/predict", json=payload)
    assert r.status_code == 422

  def test_empty_body_returns_422(self, client):
    r = client.post("/predict", json={})
    assert r.status_code == 422

  def test_extra_fields_are_ignored(self, client, sample_input):
    payload = dict(sample_input, Extra=999)
    r = client.post("/predict", json=payload)
    assert r.status_code == 200

  def test_age_must_be_integer(self, client, sample_input):
    payload = dict(sample_input, Age=28.5)
    r = client.post("/predict", json=payload)
    assert r.status_code == 422

  def test_get_method_not_allowed_on_predict(self, client):
    r = client.get("/predict")
    assert r.status_code == 405