"""
Titanic model inference with schema validation and logging.
"""
import json
import logging
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Expected schema for inference
REQUIRED_COLUMNS = {"PassengerId", "Pclass", "Name", "Sex", "Age", "SibSp", "Parch", "Ticket", "Fare", "Cabin", "Embarked"}
CATEGORICAL_COLUMNS = {"Sex", "Cabin", "Embarked"}
NUMERIC_COLUMNS = {"Pclass", "Age", "SibSp", "Parch", "Fare"}


def validate_input(df: pd.DataFrame) -> bool:
    """Validate input DataFrame schema."""
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        logger.error(f"Missing required columns: {missing}")
        return False
    logger.info(f"Input validation passed: {len(df)} rows")
    return True


def load_model(model_path: Path):
    """Load trained model from disk."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")
    model = joblib.load(model_path)
    logger.info(f"Loaded model from {model_path}")
    return model


def predict(model, df: pd.DataFrame, drop_cols: list = None) -> Dict[str, Any]:
    """Generate predictions on input DataFrame."""
    if drop_cols is None:
        drop_cols = ["PassengerId", "Name", "Ticket", "Cabin"]
    
    df_clean = df.drop(columns=[c for c in drop_cols if c in df.columns])
    predictions = model.predict(df_clean)
    probabilities = model.predict_proba(df_clean)[:, 1]
    
    logger.info(f"Generated predictions for {len(predictions)} samples")
    return {"predictions": predictions.tolist(), "probabilities": probabilities.tolist()}


def main():
    """CLI entrypoint for inference."""
    import argparse
    parser = argparse.ArgumentParser(description="Titanic survival prediction inference")
    parser.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    parser.add_argument("--input", type=Path, required=True, help="Input CSV file")
    parser.add_argument("--output", type=Path, default=Path("predictions.json"))
    args = parser.parse_args()
    
    df = pd.read_csv(args.input)
    if not validate_input(df):
        raise ValueError("Input validation failed")
    
    model = load_model(args.model)
    result = predict(model, df)
    
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    
    logger.info(f"Saved predictions to {args.output}")


if __name__ == "__main__":
    main()
