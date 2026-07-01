import mlflow.sklearn
import json
import numpy as np
import os

def init():
    global model
    model_dir = os.path.join(os.getenv("AZUREML_MODEL_DIR"), "iris_model")
    model = mlflow.sklearn.load_model(model_dir)

def run(raw_data):
    data = json.loads(raw_data)["data"]
    data = np.array(data)
    predictions = model.predict(data)
    return predictions.tolist()