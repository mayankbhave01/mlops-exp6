import mlflow
from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# CONNECT
ml_client = MLClient(
    credential=DefaultAzureCredential(),
    subscription_id="cbc7c1b8-82d8-4d99-97fa-f4e742345819",
    resource_group_name="mlops-rg",
    workspace_name="mlops-exp6"
)

tracking_uri = ml_client.workspaces.get(
    ml_client.workspace_name
).mlflow_tracking_uri

mlflow.set_tracking_uri(tracking_uri)
mlflow.set_experiment("azure-exp6")

# DATA
data = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=1
)

with mlflow.start_run(run_name="final_logs_fixed"):

    # PARAMETERS
    n_estimators = 100
    max_depth = 5

    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)

    # MODEL
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth
    )
    model.fit(X_train, y_train)

    # METRIC
    accuracy = model.score(X_test, y_test)
    mlflow.log_metric("accuracy", accuracy)

    # CREATE LOG FILE 🔥
    with open("output_log.txt", "w") as f:
        f.write(f"n_estimators: {n_estimators}\n")
        f.write(f"max_depth: {max_depth}\n")
        f.write(f"accuracy: {accuracy}\n")

    # UPLOAD AS ARTIFACT (THIS IS KEY 🔥)
    mlflow.log_artifact("output_log.txt")

    print("Done!")