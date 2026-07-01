import joblib
import json
import numpy as np
import os

def init():
    global model
    model_path = os.path.join(os.getenv("AZUREML_MODEL_DIR"), "iris_model", "model.pkl")
    model = joblib.load(model_path)

def run(raw_data):
    data = json.loads(raw_data)["data"]
    data = np.array(data)
    predictions = model.predict(data)
    return predictions.tolist()
