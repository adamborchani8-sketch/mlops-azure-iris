import argparse
import os
import shutil
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

# 1. Lecture des arguments (hyperparamètres injectés par le Sweep)
parser = argparse.ArgumentParser()
parser.add_argument("--n_estimators", type=int, default=100)
parser.add_argument("--max_depth", type=int, default=5)
args = parser.parse_args()

# 2. PAS besoin de connexion manuelle — Azure ML connecte MLflow automatiquement
mlflow.set_experiment("iris_sweep_experiment")

# 3. Entraînement avec les hyperparamètres reçus
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2
)


model = RandomForestClassifier(
    n_estimators=args.n_estimators,
    max_depth=args.max_depth
)
model.fit(X_train, y_train)
accuracy = model.score(X_test, y_test)

mlflow.log_param("n_estimators", args.n_estimators)
mlflow.log_param("max_depth", args.max_depth)
mlflow.log_metric("accuracy", accuracy)

if os.path.exists("iris_model"):
    shutil.rmtree("iris_model")
mlflow.sklearn.log_model(model, "iris_model")

print(f"Run terminé — accuracy: {accuracy}")