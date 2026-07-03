import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel


app = FastAPI()

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "pmax_model.joblib"

bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
training_min = bundle["training_min"]
training_max = bundle["training_max"]


class InputData(BaseModel):
    MMT: float
    Na_CEC: float
    Density: float
    wi: float


def calculate_a_b(MMT, Na_CEC):
    if Na_CEC <= 0:
        raise ValueError("Na/CEC must be larger than 0.")

    a = 20.0 * np.exp(0.021 * MMT)

    b = -0.93 * MMT + 0.56 * (Na_CEC ** (-0.81)) + 171.7

    return a, b


def check_range(Density, wi, a, b):
    input_values = {
        "Density": Density,
        "wi": wi,
        "a": a,
        "b": b
    }

    outside = []

    for key, value in input_values.items():
        if value < training_min[key] or value > training_max[key]:
            outside.append(key)

    if outside:
        return "Outside training range: " + ", ".join(outside)

    return "Within training range"


@app.get("/")
def home():
    return {
        "message": "Pmax prediction API is running."
    }


@app.post("/predict")
def predict(data: InputData):
    a, b = calculate_a_b(data.MMT, data.Na_CEC)

    X_new = pd.DataFrame({
        "Density": [data.Density],
        "wi": [data.wi],
        "a": [a],
        "b": [b]
    })

    Pmax = model.predict(X_new)[0]

    range_result = check_range(data.Density, data.wi, a, b)

    return {
        "MMT": data.MMT,
        "Na_CEC": data.Na_CEC,
        "Density": data.Density,
        "wi": data.wi,
        "a": round(float(a), 3),
        "b": round(float(b), 3),
        "Pmax": round(float(Pmax), 3),
        "range_check": range_result
    }
