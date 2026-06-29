import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential
from azure.ai.ml.entities import Model
import os

# 1. Connexion (indispensable pour l'enregistrement final)
from azure.identity import DefaultAzureCredential
credential = DefaultAzureCredential()
ml_client = MLClient.from_config(credential=credential)

# 2. MLClient peut directement fournir l'URI de tracking correcte
ml_client.workspaces.get(ml_client.workspace_name).mlflow_tracking_uri

mlflow.set_tracking_uri(
    ml_client.workspaces.get(ml_client.workspace_name).mlflow_tracking_uri
)
mlflow.set_experiment("iris_experiment")

# 3. Entraînement
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.2)

with mlflow.start_run():
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)
    mlflow.log_metric("accuracy", model.score(X_test, y_test))
    mlflow.sklearn.save_model(model, "iris_model")

# 4. Enregistrement final via le SDK (qui fonctionne déjà chez toi)
model_entity = Model(
    path="iris_model",
    name="iris_random_forest_final",
    description="Modele enregistre"
)
ml_client.models.create_or_update(model_entity)

print("SUCCÈS : Fin du script.")