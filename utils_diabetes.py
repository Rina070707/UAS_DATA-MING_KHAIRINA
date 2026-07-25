"""
utils_diabetes.py
Modul untuk preprocessing dan pelatihan model klasifikasi diabetes.
Digunakan oleh app.py (Streamlit) maupun skrip pelatihan mandiri.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

RANDOM_STATE = 42

# Kolom yang secara medis tidak mungkin bernilai 0, sehingga 0 dianggap
# sebagai data hilang (missing value) pada dataset Pima Indians Diabetes.
ZERO_AS_MISSING_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

FEATURE_COLS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET_COL = "Outcome"


def load_and_clean_data(path="data/diabetes.csv"):
    """Muat dataset diabetes dan tangani nilai 0 yang tidak masuk akal
    dengan mengisinya menggunakan median per kelas Outcome (imputasi)."""
    df = pd.read_csv(path)

    df_clean = df.copy()
    for col in ZERO_AS_MISSING_COLS:
        df_clean[col] = df_clean[col].replace(0, np.nan)
        # Imputasi median per kelas Outcome agar distribusi tiap kelas terjaga
        df_clean[col] = df_clean.groupby(TARGET_COL)[col].transform(
            lambda s: s.fillna(s.median())
        )
        # jaga-jaga jika masih ada NaN
        df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    return df_clean


def split_and_scale(df, test_size=0.2, random_state=RANDOM_STATE):
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def train_all_models(X_train, y_train):
    """Melatih tiga model klasifikasi: KNN, Naive Bayes, dan Decision Tree."""
    models = {
        "KNN": KNeighborsClassifier(n_neighbors=11),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, random_state=RANDOM_STATE
        ),
    }
    for name, model in models.items():
        model.fit(X_train, y_train)
    return models


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
    }
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    return metrics, cm, report, y_pred


def evaluate_all_models(models, X_test, y_test):
    results = {}
    for name, model in models.items():
        metrics, cm, report, y_pred = evaluate_model(model, X_test, y_test)
        results[name] = {
            "metrics": metrics,
            "confusion_matrix": cm,
            "report": report,
            "y_pred": y_pred,
        }
    return results


def build_pipeline(data_path="data/diabetes.csv"):
    """Fungsi end-to-end: load data -> clean -> split -> scale -> train -> evaluate.
    Mengembalikan semua objek yang dibutuhkan oleh aplikasi Streamlit."""
    df = load_and_clean_data(data_path)
    X_train, X_test, y_train, y_test, scaler = split_and_scale(df)
    models = train_all_models(X_train, y_train)
    results = evaluate_all_models(models, X_test, y_test)
    return {
        "df": df,
        "scaler": scaler,
        "models": models,
        "results": results,
        "X_test": X_test,
        "y_test": y_test,
    }
