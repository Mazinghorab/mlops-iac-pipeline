from pydantic import BaseModel, Field
from pandas import DataFrame
from numpy import ndarray

class InputSchema(BaseModel):
  Cement: float = Field(..., description="Cement content in kg/m3")
  BlastFurnaceSlag: float = Field(..., description="Blast Furnace Slag content in kg/m3")
  FlyAsh: float = Field(..., description="Fly Ash content in kg/m3")
  Water: float = Field(..., description="Water content in kg/m3")
  Superplasticizer: float = Field(..., description="Superplasticizer content in kg/m3")
  CoarseAggregate: float = Field(..., description="Coarse Aggregate content in kg/m3")
  FineAggregate: float = Field(..., description="Fine Aggregate content in kg/m3")
  Age: int = Field(..., description="Age of the concrete in days")
  
class OutputSchema(BaseModel):
  predictions: float