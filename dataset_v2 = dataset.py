from azureml.core import Workspace, Dataset

# 1. Connexion au Workspace
ws = Workspace.from_config()

# 2. Définir la source (Iris ou Benchmark)
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
dataset = Dataset.Tabular.from_delimited_files(path=url)

# 3. Enregistrement avec versionnement
# Chaque fois que vous lancez ce code, Azure ML crée une nouvelle version
dataset_v2 = dataset.register(
    workspace=ws,
    name="iris_dataset",            # Nom unique pour le dataset
    description="Dataset Iris",
    create_new_version=True         # C'est cette ligne qui gère le versioning
)

print(f"Dataset enregistré sous le nom : {dataset_v2.name}")
print(f"Version créée : {dataset_v2.version}")