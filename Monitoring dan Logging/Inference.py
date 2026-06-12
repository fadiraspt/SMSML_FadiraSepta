import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

app = FastAPI()

# Membaca data dan memisahkan fitur (X) serta target (y)
df = pd.read_csv('../Membangun_model/HousePricesPrediction.csv')
X = df[['Id']]
y = df['SalePrice']

# Membagi data untuk training dan testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Membuat dan melatih model
model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

class HouseFeatures(BaseModel):
    Id: float

@app.get("/")
def home():
    return {"message": "House Price Prediction API is Running"}

@app.post("/predict")
def predict(data: HouseFeatures):
    input_data = pd.DataFrame([{
        'Id': data.Id
    }])
    
    prediction = model.predict(input_data)
    return {"prediction": float(prediction[0])}