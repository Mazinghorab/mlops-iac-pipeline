import pandas as pd
import numpy as np
import pytest
from mlops_iac_pipeline.model.model import Model

class TestModelInit:
  def test_stores_name_and_version(self, trained_model):
    assert trained_model.name == "TestModel"
    assert trained_model.version == "1.0"
  
  def test_feature_is_a_list_after_training(self, trained_model):
    assert isinstance(trained_model.features, list)
    assert "Cement" in trained_model.features
    assert "Strength" not in trained_model.features
  
  def test_underlying_estimator_is_fitted(self, trained_model):
    assert hasattr(trained_model.resgression_model, "coef_")
    assert trained_model.resgression_model.coef_.shape == (8,)
    
class TestPreprocess:
  def test_returns_feature_and_target_keys(self, trained_model, synthetic_csv):
    out = trained_model.preprocess_data()
    pd.testing.assert_series_equal(
      out["Target"].reset_index(drop=True),
      synthetic_csv["Strength"].reset_index(drop=True),
      check_names=False,
    )
    
  def test_features_exclude_target(self, trained_model):
    out = trained_model.preprocess_data()
    assert "Strength" not in out["Features"].columns
    assert out["Features"].shape[1] == 8
    
class TestPredict:
  def test_returns_float(self, trained_model, sample_input):
    df = pd.DataFrame({k: [v] for k, v in sample_input.items()})
    result = trained_model.predict(df)
    assert isinstance(result, float)

  def test_predictions_reflect_underlying_estimator(self, trained_model, sample_input):
    df = pd.DataFrame({k: [v] for k, v in sample_input.items()})
    expected = float(trained_model.resgression_model.predict(df)[0])
    assert trained_model.predict(df) == pytest.approx(expected)

  def test_ignores_extra_columns(self, trained_model, sample_input):
    df = pd.DataFrame({k: [v] for k, v in sample_input.items()})
    df["NotAFeature"] = 999
    result = trained_model.predict(df)
    assert isinstance(result, float)

  def test_reordered_columns_give_same_result(self, trained_model, sample_input):
    df1 = pd.DataFrame({k: [v] for k, v in sample_input.items()})
    df2 = df1[list(reversed(df1.columns))]
    assert trained_model.predict(df1) == pytest.approx(trained_model.predict(df2))

  def test_missing_feature_column_raises(self, trained_model, sample_input):
    df = pd.DataFrame({k: [v] for k, v in sample_input.items() if k != "Cement"})
    with pytest.raises(KeyError):
      trained_model.predict(df)

  def test_monotonic_in_cement(self, trained_model, sample_input):
    base = pd.DataFrame({k: [v] for k, v in sample_input.items()})
    more = base.copy()
    more["Cement"] += 50
    assert trained_model.predict(more) >= trained_model.predict(base) - 1e-6
