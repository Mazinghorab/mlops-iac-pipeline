from functools import lru_cache
from fastapi import FastAPI, Depends
from mlops_iac_pipeline.model.model import ModelPredictor, Model
from mlops_iac_pipeline.api.schema import InputSchema, OutputSchema

app = FastAPI()
@lru_cache
def get_model() -> ModelPredictor:
  return ModelPredictor(model=Model(name="ConcreteStrengthPredictor", version="1.0"))

@app.get("/")
async def root():
  return {"message": "Welcome!!!"}

@app.post("/predict", response_model=OutputSchema)
async def predict(input_data: InputSchema, model: ModelPredictor = Depends(get_model)):
  return {"predictions": model.predict(input_data.BlastFurnaceSlag,
                                       input_data.Cement,
                                       input_data.FlyAsh,
                                       input_data.Water,
                                       input_data.Superplasticizer,
                                       input_data.CoarseAggregate,
                                       input_data.FineAggregate,
                                       input_data.Age)}

@app.get("/health")
async def health_check():
  return {"status": "Healthy for real!!"}