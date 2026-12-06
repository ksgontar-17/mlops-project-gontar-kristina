import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "/artifacts/model.pkl"))
NUM_COLS = ["latitude", "longitude", "accommodates", "bathrooms",
            "bedrooms", "beds", "minimum_nights"]

state = {}


class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


class Prediction(BaseModel):
    price: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    # готовый Pipeline загружается один раз при старте, без обучения
    with open(MODEL_PATH, "rb") as f:
        state["pipeline"] = pickle.load(f)
    yield
    state.clear()


app = FastAPI(title="Listing price prediction API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(listing: Listing):
    df = pd.DataFrame([listing.model_dump()])
    df = df.astype({col: "float64" for col in NUM_COLS})
    price = float(state["pipeline"].predict(df)[0])
    return Prediction(price=round(price, 2))
