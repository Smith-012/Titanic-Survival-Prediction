import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )


def main(data_path: Path, out_dir: Path) -> None:
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path)
    if "Survived" not in df.columns:
        raise ValueError("Target column 'Survived' is required.")

    drop_cols = [c for c in ["PassengerId", "Name", "Ticket", "Cabin"] if c in df.columns]
    df = df.drop(columns=drop_cols)

    X = df.drop(columns=["Survived"])
    y = df["Survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor(X_train)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    candidates = {
        "logreg": (
            LogisticRegression(max_iter=1000, random_state=42),
            {"model__C": [0.1, 1.0, 10.0]},
        ),
        "rf": (
            RandomForestClassifier(random_state=42),
            {
                "model__n_estimators": [200, 400],
                "model__max_depth": [None, 8, 16],
                "model__min_samples_split": [2, 5],
            },
        ),
    }

    best_name = None
    best_search = None

    for name, (model, param_grid) in candidates.items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
        search = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        if best_search is None or search.best_score_ > best_search.best_score_:
            best_name = name
            best_search = search

    preds = best_search.predict(X_test)
    probs = best_search.predict_proba(X_test)[:, 1]

    metrics = {
        "best_model": best_name,
        "cv_roc_auc": float(best_search.best_score_),
        "test_accuracy": float(accuracy_score(y_test, preds)),
        "test_roc_auc": float(roc_auc_score(y_test, probs)),
        "classification_report": classification_report(y_test, preds),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "model.joblib"
    metrics_path = out_dir / "metrics.txt"

    joblib.dump(best_search.best_estimator_, model_path)
    with metrics_path.open("w", encoding="utf-8") as f:
        for k, v in metrics.items():
            f.write(f"{k}:\n{v}\n\n")

    print("Titanic portfolio pipeline complete")
    print(f"Best model: {best_name}")
    print(f"CV ROC-AUC: {metrics['cv_roc_auc']:.4f}")
    print(f"Test Accuracy: {metrics['test_accuracy']:.4f}")
    print(f"Test ROC-AUC: {metrics['test_roc_auc']:.4f}")
    print(f"Saved model: {model_path}")
    print(f"Saved metrics: {metrics_path}")


def cli() -> None:
    parser = argparse.ArgumentParser(description="Portfolio-grade Titanic model training")
    parser.add_argument("--data", type=Path, default=Path("data/titanic.csv"))
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    main(args.data, args.out)


if __name__ == "__main__":
    cli()
