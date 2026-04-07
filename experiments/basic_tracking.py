# =========================
# CLEAN OUTPUT (NO WARNINGS)
# =========================
import warnings
warnings.filterwarnings("ignore")

import logging
logging.getLogger("mlflow").setLevel(logging.ERROR)
logging.getLogger("urllib3").setLevel(logging.ERROR)

# =========================
# IMPORTS
# =========================
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# SET EXPERIMENT
# =========================
mlflow.set_experiment("exp6")

# =========================
# ENABLE AUTOLOG (LIKE YOUR FRIEND)
# =========================
mlflow.sklearn.autolog()

# =========================
# LOAD DATA
# =========================
data = load_iris()
X = data.data
y = data.target

# =========================
# TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=1
)

# =========================
# START RUN
# =========================
with mlflow.start_run(run_name="rf_topper_output"):

    # PARAMETERS
    n_estimators = 120
    max_depth = 6

    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)

    # MODEL
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=1
    )

    model.fit(X_train, y_train)

    # PREDICTION
    y_pred = model.predict(X_test)

    # MANUAL METRICS (extra)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')

    mlflow.log_metric("accuracy_manual", accuracy)
    mlflow.log_metric("f1_score_manual", f1)

    print("Accuracy:", accuracy)
    print("F1 Score:", f1)

    # =========================
    # CONFUSION MATRIX
    # =========================
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.savefig("confusion_matrix.png")
    mlflow.log_artifact("confusion_matrix.png")
    plt.close()

    # =========================
    # FEATURE IMPORTANCE
    # =========================
    importance = model.feature_importances_

    plt.figure(figsize=(8,5))
    plt.barh(data.feature_names, importance)
    plt.title("Feature Importance")
    plt.xlabel("Importance")

    plt.savefig("feature_importance.png")
    mlflow.log_artifact("feature_importance.png")
    plt.close()

    # =========================
    # SAVE MODEL (NO WARNING)
    # =========================
    mlflow.sklearn.log_model(model, name="rf_model")