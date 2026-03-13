from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import numpy as np
import xgboost as xgb

app = FastAPI()

model = xgb.XGBRegressor()
model.load_model('bike_demand_xgboost.json')

class BikeData(BaseModel):
    datetime: str
    season: int
    holiday: int
    workingday: int
    weather: int
    temp: float
    atemp: float
    humidity: int
    windspeed: float

@app.get("/ping")
def ping():
    return {"status": "Healthy"}

@app.post("/invocations")
def predict(data: BikeData):
    df = pd.DataFrame([data.model_dump()])

    df['datetime'] = pd.to_datetime(df['datetime'])
    df['year'] = df['datetime'].dt.year
    df['month'] = df['datetime'].dt.month
    df['hour'] = df['datetime'].dt.hour
    df['dayofweek'] = df['datetime'].dt.dayofweek
    
    features = [
        'season', 'holiday', 'workingday', 'weather', 'temp', 'atemp', 
        'humidity', 'windspeed', 'hour', 'month', 'year', 'dayofweek'
    ]
    X_input = df[features]
    
    pred_log = model.predict(X_input)
    
    pred = np.expm1(pred_log)[0]
    pred = np.maximum(pred, 0)
    
    return {"predicted_count": int(round(pred))}