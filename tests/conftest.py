import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from mlops_iac_pipeline.model import model as model
from mlops_iac_pipeline.model.model import Model, ModelPredictor

FEATURE_COLUMNS = [
  "Cement",
  "BlastFurnaceSlag",
  "FlyAsh",
  "Water",
  "Superplasticizer",
  "CoarseAggregate",
  "FineAggregate",
  "Age"
]

@pytest.fixture
def synthetic_csv(tmp_path, monkeypatch):
  rng = np.random.default_rng(seed=42)
  n = 100
  df = pd.DataFrame({col: rng.uniform(0, 100, size=n) for col in FEATURE_COLUMNS})
  df['Strength'] = (
    0.5 * df['Cement']
    + 0.2 * df['Water']
    + 0.1 * df['Age']
    + rng.normal(0, 0.5, size=n)
  )
  csv_path = tmp_path / "concrete_data.csv"
  df.to_csv(csv_path, index=False)
  
  real_read_csv = model.read_csv
  def fake_read_csv(path, *args, **kwargs):
    if path == "Data/concrete_data.csv":
      return real_read_csv(csv_path, *args, **kwargs)
    return real_read_csv(path, *args, **kwargs)
  
  monkeypatch.setattr(model, "read_csv", fake_read_csv)
  return df

@pytest.fixture
def trained_model(synthetic_csv):
  return Model(name="TestModel", version="1.0")


@pytest.fixture
def sample_input():
  return {
    "Cement": 540.0,
    "BlastFurnaceSlag": 0.0,
    "FlyAsh": 0.0,
    "Water": 162.0,
    "Superplasticizer": 2.5,
    "CoarseAggregate": 1040.0,
    "FineAggregate": 676.0,
    "Age": 28,
  }