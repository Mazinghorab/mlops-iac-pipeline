from pandas import DataFrame, read_csv, Series
from numpy import ndarray
from sklearn.linear_model import LinearRegression

class Model:
  def __init__(self, name: str, version: str):
    self.name = name
    self.version = version
    self.data = read_csv("Data/concrete_data.csv")
    self.resgression_model = LinearRegression()
    self.features = self.data.drop(['Strength'], axis=1)
    self.train_model()
  
  def __str__(self) -> str:
    return f"Model(name={self.name}, version={self.version})"

  def preprocess_data(self) -> dict:
    y = self.data['Strength']
    X = self.data.drop(['Strength'], axis=1)
    return {"Features": X, "Target": y}
  
  def train_model(self) -> None:
    print(f"Training model {self.name} and the version {self.version}")
    preprocess = self.preprocess_data()
    features: DataFrame = preprocess["Features"]
    target: Series = preprocess["Target"]
    self.features = list(features.columns)
    self.resgression_model.fit(features, target)

  def predict(self, X: DataFrame) -> float:
    print(f"Making predictions with model {self.name} version {self.version}")
    X = X[self.features]
    return float(self.resgression_model.predict(X)[0])

class ModelPredictor:
  def __init__(self, model: Model):
    self.model = model
  
  def predict(self, BlastFurnaceSlag: float,
              Cement: float,
              FlyAsh: float,
              Water: float,
              Superplasticizer: float,
              CoarseAggregate: float,
              FineAggregate: float,
              Age: int) -> float:
    data = DataFrame({
      "BlastFurnaceSlag": [BlastFurnaceSlag],
      "Cement": [Cement],
      "FlyAsh": [FlyAsh],
      "Water": [Water],
      "Superplasticizer": [Superplasticizer],
      "CoarseAggregate": [CoarseAggregate],
      "FineAggregate": [FineAggregate],
      "Age": [Age]
    })
    return self.model.predict(data)