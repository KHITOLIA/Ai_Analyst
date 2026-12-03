"""Train baseline tabular classification and regression models safely."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    mean_absolute_error, mean_squared_error, r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class MLEngine:
    @staticmethod
    def train(df, target, features, task="classification",
              model_name="random_forest", test_size=0.2):
        if target not in df.columns:
            raise ValueError("Target column does not exist.")
        if not isinstance(features, list) or not features:
            raise ValueError("Choose at least one feature.")
        if len(set(features)) != len(features):
            raise ValueError("Duplicate feature columns are not allowed.")
        if target in features:
            raise ValueError("Target column cannot also be a feature.")
        unknown = [column for column in features if column not in df.columns]
        if unknown:
            raise ValueError(f"Unknown feature columns: {unknown}")
        if task not in {"classification", "regression"}:
            raise ValueError("Task must be classification or regression.")
        if model_name not in {"random_forest", "linear"}:
            raise ValueError("Model must be random_forest or linear.")
        try:
            test_size = float(test_size)
        except (TypeError, ValueError):
            raise ValueError("Test size must be a number.")
        if not 0.1 <= test_size <= 0.4:
            raise ValueError("Test size must be between 0.1 and 0.4.")

        work = df[features + [target]].copy()
        work = work.replace([np.inf, -np.inf], np.nan)
        work = work.dropna(subset=[target])
        if len(work) < 20:
            raise ValueError("At least 20 rows with a non-missing target are required.")

        X = work[features]
        y = work[target]
        if task == "regression":
            y = pd.to_numeric(y, errors="coerce")
            valid = y.notna()
            X, y = X.loc[valid], y.loc[valid]
            if len(y) < 20:
                raise ValueError("Regression needs at least 20 numeric target values.")
            if y.nunique() < 2:
                raise ValueError("The target must contain at least two distinct values.")
        else:
            y = y.astype(str)
            if y.nunique() < 2:
                raise ValueError("Classification needs at least two target classes.")
            if y.value_counts().min() < 2:
                raise ValueError("Each class needs at least two records for a train/test split.")

        numeric_columns = X.select_dtypes(include=["number", "bool"]).columns.tolist()
        categorical_columns = [column for column in features if column not in numeric_columns]
        transformers = []
        if numeric_columns:
            numeric_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ])
            transformers.append(("numeric", numeric_pipeline, numeric_columns))
        if categorical_columns:
            categorical_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ])
            transformers.append(("categorical", categorical_pipeline, categorical_columns))
        preprocessor = ColumnTransformer(transformers=transformers)

        stratify = None
        if task == "classification":
            counts = y.value_counts()
            if counts.min() >= 2:
                stratify = y

        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=stratify
            )
        except ValueError as error:
            raise ValueError(f"Unable to split the data: {error}") from error

        if task == "classification":
            if model_name == "linear":
                estimator = LogisticRegression(max_iter=1000, class_weight=None)
            else:
                estimator = RandomForestClassifier(
                    n_estimators=250, random_state=42, class_weight="balanced"
                )
        else:
            estimator = (
                LinearRegression() if model_name == "linear"
                else RandomForestRegressor(n_estimators=250, random_state=42)
            )

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", estimator),
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        if task == "classification":
            metrics = {
                "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
                "precision_weighted": round(float(precision_score(
                    y_test, predictions, average="weighted", zero_division=0
                )), 4),
                "recall_weighted": round(float(recall_score(
                    y_test, predictions, average="weighted", zero_division=0
                )), 4),
                "f1_weighted": round(float(f1_score(
                    y_test, predictions, average="weighted", zero_division=0
                )), 4),
            }
        else:
            metrics = {
                "mae": round(float(mean_absolute_error(y_test, predictions)), 4),
                "rmse": round(float(np.sqrt(mean_squared_error(y_test, predictions))), 4),
                "r2": round(float(r2_score(y_test, predictions)), 4)
                    if len(y_test) > 1 else None,
            }

        return {
            "task": task,
            "model": model_name,
            "target": target,
            "features": features,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "metrics": metrics,
            "sample_predictions": [
                {"actual": str(actual), "predicted": str(predicted)}
                for actual, predicted in list(zip(y_test.iloc[:10], predictions[:10]))
            ],
            "note": "Metrics are measured on a held-out test split. They do not guarantee future performance.",
        }
