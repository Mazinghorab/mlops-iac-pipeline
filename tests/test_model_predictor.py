import pandas as pd
import pytest
from mlops_iac_pipeline.model.model import ModelPredictor

class TestModelPredictor:
  def test_predict_matches_model(self, trained_model, sample_input):
    predictor = ModelPredictor(trained_model)
    got = predictor.predict(**sample_input)
    df = pd.DataFrame({k: [v] for k, v in sample_input.items()})
    expected = trained_model.predict(df)
    assert got == pytest.approx(expected)
    assert isinstance(got, float)

  def test_requires_all_kwargs(self, trained_model, sample_input):
    predictor = ModelPredictor(trained_model)
    broken = dict(sample_input)
    del broken["Age"]
    with pytest.raises(TypeError):
      predictor.predict(**broken)

  def test_accepts_integer_age(self, trained_model, sample_input):
    predictor = ModelPredictor(trained_model)
    assert isinstance(predictor.predict(**sample_input), float)

  def test_all_zero_features_produces_number(self, trained_model):
    predictor = ModelPredictor(trained_model)
    result = predictor.predict(
      BlastFurnaceSlag=0.0,
      Cement=0.0,
      FlyAsh=0.0,
      Water=0.0,
      Superplasticizer=0.0,
      CoarseAggregate=0.0,
      FineAggregate=0.0,
      Age=0,
    )
    assert not (result != result)  # not NaN
    assert isinstance(result, float)