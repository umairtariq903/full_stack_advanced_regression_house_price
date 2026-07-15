from fastapi import FastAPI
from model import predict_price,load_artifacts
from schema import HouseData, PredictionResponse
from fastapi.middleware.cors import CORSMiddleware
    

app = FastAPI(title="House Price Prediction advanced Regression", description="This is a house price prediction application.", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
def startup_event():
    load_artifacts()

@app.post("/predict", response_model=PredictionResponse)
def predict(data: HouseData):
    predicted_price = predict_price(
        data.model_dump(by_alias=True)
    )
    return PredictionResponse(predicted_price=predicted_price)        