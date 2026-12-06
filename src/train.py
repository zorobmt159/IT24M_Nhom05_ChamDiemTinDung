"""Training & evaluation script for SV2 (Modeling & Eval) - DT03.

Trains and compares 6 required models:
  - Classic (CLO2): LogisticRegression, KNeighborsClassifier, DecisionTreeClassifier
  - Modern (CLO3): RandomForestClassifier, ExtraTreesClassifier, Deep MLP (Keras Ch11)

Saves the best scikit-learn Pipeline to models/best_pipeline.joblib
and the Deep MLP model to models/mlp_model.keras.
"""

import argparse
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import tensorflow as tf
from tensorflow import keras

from features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, add_loan_features


def build_preprocessor() -> ColumnTransformer:
    """Build ColumnTransformer with SimpleImputer, OneHotEncoder, and StandardScaler."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def build_deep_mlp(input_dim: int) -> keras.Model:
    """Build Deep MLP with BatchNormalization and Dropout (Chapter 11)."""
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(input_dim,)),
            keras.layers.Dense(64, kernel_initializer="he_normal", use_bias=False),
            keras.layers.BatchNormalization(),
            keras.layers.Activation("relu"),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(32, kernel_initializer="he_normal", use_bias=False),
            keras.layers.BatchNormalization(),
            keras.layers.Activation("relu"),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    return model


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute Precision, Recall, F1, ROC-AUC and Type I / Type II errors."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "F1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "ROC_AUC": round(roc_auc_score(y_true, y_prob), 4),
        "FP_TypeI (Duyet nham no xau)": int(fp),
        "FN_TypeII (Tu choi nham khach tot)": int(fn),
    }


def main(data_path: str, models_dir: str = "models") -> None:
    os.makedirs(models_dir, exist_ok=True)
    tf.keras.utils.set_random_seed(42)

    df = pd.read_csv(data_path)
    if "Loan_ID" in df.columns:
        df = df.drop(columns=["Loan_ID"])

    df = df.dropna(subset=["Loan_Status"]).copy()
    y = df["Loan_Status"].map({"Y": 1, "N": 0, 1: 1, 0: 0}).astype(int)
    X_raw = add_loan_features(df.drop(columns=["Loan_Status"]))
    X_raw = X_raw[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    X_train, X_test, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.2, random_state=42, stratify=y
    )

    # 1. Classic & Modern Scikit-Learn Models
    sklearn_models = {
        "LogisticRegression (Classic)": LogisticRegression(max_iter=1000, random_state=42),
        "KNeighborsClassifier (Classic)": KNeighborsClassifier(n_neighbors=7),
        "DecisionTreeClassifier (Classic)": DecisionTreeClassifier(max_depth=4, random_state=42),
        "RandomForestClassifier (Modern)": RandomForestClassifier(
            n_estimators=200, max_depth=6, random_state=42
        ),
        "ExtraTreesClassifier (Modern)": ExtraTreesClassifier(
            n_estimators=200, max_depth=6, random_state=42
        ),
    }

    results = []
    trained_pipelines = {}

    for name, clf in sklearn_models.items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", clf)])
        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        metrics = evaluate_predictions(y_test.values, y_prob, threshold=0.5)
        metrics["Model"] = name
        results.append(metrics)
        trained_pipelines[name] = (pipe, metrics["ROC_AUC"])

    # 2. Deep MLP (Keras - Chapter 11: BatchNormalization + Dropout)
    mlp_preprocessor = build_preprocessor()
    X_train_proc = mlp_preprocessor.fit_transform(X_train)
    X_test_proc = mlp_preprocessor.transform(X_test)

    mlp_model = build_deep_mlp(X_train_proc.shape[1])
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True
    )
    mlp_model.fit(
        X_train_proc,
        y_train.values,
        validation_split=0.2,
        epochs=80,
        batch_size=32,
        callbacks=[early_stop],
        verbose=0,
    )
    mlp_prob = mlp_model.predict(X_test_proc, verbose=0).ravel()
    mlp_metrics = evaluate_predictions(y_test.values, mlp_prob, threshold=0.5)
    mlp_metrics["Model"] = "Deep MLP BatchNorm+Dropout (Modern)"
    results.append(mlp_metrics)

    # Summary Table
    results_df = pd.DataFrame(results).set_index("Model").sort_values("ROC_AUC", ascending=False)
    print("\n=== KET QUA SO SANH 6 MO HINH (THRESHOLD = 0.5) ===")
    print(results_df.to_string())

    # Save best sklearn pipeline & Keras MLP
    best_name = max(trained_pipelines, key=lambda k: trained_pipelines[k][1])
    best_pipe, best_auc = trained_pipelines[best_name]
    joblib.dump(best_pipe, os.path.join(models_dir, "best_pipeline.joblib"))
    joblib.dump(mlp_preprocessor, os.path.join(models_dir, "mlp_preprocessor.joblib"))
    mlp_model.save(os.path.join(models_dir, "mlp_model.keras"))
    print(f"\nSaved best sklearn pipeline: {best_name} (ROC-AUC={best_auc}) -> {models_dir}/best_pipeline.joblib")
    print(f"Saved Deep MLP -> {models_dir}/mlp_model.keras")

    # Threshold Tuning (0.3 - 0.8) on best pipeline
    best_prob = best_pipe.predict_proba(X_test)[:, 1]
    print("\n=== THRESHOLD TUNING (0.3 - 0.8) ===")
    for th in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        m = evaluate_predictions(y_test.values, best_prob, threshold=th)
        print(
            f"Threshold={th:.1f} | Precision={m['Precision']:.4f} | "
            f"Recall={m['Recall']:.4f} | F1={m['F1']:.4f} | "
            f"FP(TypeI)={m['FP_TypeI (Duyet nham no xau)']} | "
            f"FN(TypeII)={m['FN_TypeII (Tu choi nham khach tot)']}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/loan_data.csv", help="Path to Kaggle CSV")
    parser.add_argument("--models-dir", type=str, default="models", help="Output directory for models")
    args = parser.parse_args()
    main(args.data, args.models_dir)
