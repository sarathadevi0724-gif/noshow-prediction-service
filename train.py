
import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Medical Appointment.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)


# 1. Load dataset
print("Loading Medical Appointment dataset...")

dataset = pd.read_csv(DATA_PATH)

print("Original Dataset:", dataset.shape)


# 2. Data cleaning
dataset_clean = dataset.copy()

dataset_clean["ScheduledDay"] = pd.to_datetime(
    dataset_clean["ScheduledDay"], utc=True
)

dataset_clean["AppointmentDay"] = pd.to_datetime(
    dataset_clean["AppointmentDay"], utc=True
)

dataset_clean = dataset_clean[
    dataset_clean["Age"].between(0, 110)
].copy()

dataset_clean["waiting_days"] = (
    dataset_clean["AppointmentDay"].dt.normalize()
    - dataset_clean["ScheduledDay"].dt.normalize()
).dt.days

dataset_clean = dataset_clean[
    dataset_clean["waiting_days"] >= 0
].copy()

dataset_clean = dataset_clean.drop(
    columns=[
        "PatientId",
        "AppointmentID",
        "SMS_received"
    ],
    errors="ignore"
)

print("Cleaned Dataset:", dataset_clean.shape)


# 3. Feature engineering
dataset_clean["appointment_weekday"] = (
    dataset_clean["AppointmentDay"].dt.dayofweek
)

dataset_clean["appointment_month"] = (
    dataset_clean["AppointmentDay"].dt.month
)


# 4. Define input features
features = [
    "Gender",
    "Age",
    "Neighbourhood",
    "Scholarship",
    "Hipertension",
    "Diabetes",
    "Alcoholism",
    "Handcap",
    "waiting_days",
    "appointment_weekday",
    "appointment_month"
]

X = dataset_clean[features].copy()

y = (
    dataset_clean["No-show"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({
        "no": 0,
        "yes": 1
    })
)

valid = y.notna() & X.notna().all(axis=1)

X = X.loc[valid].copy()
y = y.loc[valid].astype(int)

print("Input features:", X.shape)
print("Target variable:", y.shape)


# 5. Define preprocessing
numeric_features = [
    "Age",
    "Scholarship",
    "Hipertension",
    "Diabetes",
    "Alcoholism",
    "Handcap",
    "waiting_days",
    "appointment_weekday",
    "appointment_month"
]

categorical_features = [
    "Gender",
    "Neighbourhood"
]

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# 6. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# 7. Train Logistic Regression
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

print("Training Logistic Regression model...")

model.fit(X_train, y_train)

print("Logistic Regression completed successfully!")


# 8. Model evaluation
y_pred = model.predict(X_test)
y_probability = model.predict_proba(X_test)[:, 1]

metrics = {
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision": float(
        precision_score(y_test, y_pred, zero_division=0)
    ),
    "recall": float(recall_score(y_test, y_pred)),
    "f1_score": float(
        f1_score(y_test, y_pred, zero_division=0)
    ),
    "roc_auc": float(
        roc_auc_score(y_test, y_probability)
    ),
    "confusion_matrix": confusion_matrix(
        y_test, y_pred
    ).tolist(),
    "classification_report": classification_report(
        y_test,
        y_pred,
        zero_division=0,
        output_dict=True
    ),
    "training_samples": int(len(X_train)),
    "testing_samples": int(len(X_test))
}

print("\nMODEL EVALUATION RESULTS")
print("------------------------")

for metric, value in metrics.items():
    if isinstance(value, float):
        print(f"{metric}: {value:.4f}")


# 9. Save trained model
model_path = MODEL_DIR / "noshow_model.pkl"

joblib.dump(model, model_path)

print("\nModel saved:", model_path)


# 10. Save evaluation metrics
metrics_path = BASE_DIR / "metrics.json"

with open(metrics_path, "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4)

print("Metrics saved:", metrics_path)

print("\nTraining pipeline completed successfully!")
