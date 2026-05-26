# Titanic Survival Prediction

## Portfolio Summary
This version turns the Titanic baseline into a more presentation-ready machine learning project. It compares multiple models, tunes hyperparameters, and saves reproducible artifacts so the result is easier to demo and submit.

## What Makes It Portfolio-Ready

- Model comparison with hyperparameter tuning
- Cross-validation using ROC-AUC as the selection metric
- Reusable preprocessing pipeline for numeric and categorical columns
- Saved model artifact and metrics report for reproducibility

## 🚢 What This Project Does

This project predicts passenger survival on the RMS Titanic using machine learning. Given passenger characteristics (age, sex, ticket class, fare, etc.), the model estimates the probability that a passenger survived the disaster. It's a classic binary classification problem that demonstrates:

- **Data preprocessing**: Handling missing values, encoding categorical features, and scaling numeric features
- **Model comparison**: Training multiple classifiers (Logistic Regression, SVM, Random Forest, Gradient Boosting) to find the best performer
- **Hyperparameter optimization**: Using GridSearchCV to tune model parameters for maximum ROC-AUC score
- **Production-grade inference**: Batch prediction with validation, error handling, and reproducible outputs
- **Interactive visualization**: Web app for real-time predictions with SHAP explainability

### Problem Statement

The sinking of the RMS Titanic in 1912 resulted in significant loss of life. This project aims to build a predictive model that identifies which passengers were more likely to survive based on available features. Understanding survival patterns helps reveal which demographic groups had higher survival rates and how fare/class influenced outcomes.

### Key Features Used

- **Age**: Passenger age (continuous, missing values imputed with median)
- **Sex**: Male/Female (categorical)
- **Pclass**: Passenger class 1st, 2nd, or 3rd (ordinal)
- **Fare**: Ticket price (continuous)
- **Embarked**: Port of embarkation (categorical)
- **SibSp**: Number of siblings/spouses aboard
- **Parch**: Number of parents/children aboard

### Models Trained

1. **Logistic Regression**: Fast, interpretable baseline
2. **Support Vector Machine**: Non-linear decision boundaries
3. **Random Forest**: Ensemble approach with feature importance
4. **Gradient Boosting**: Sequential ensemble for best performance

## Tech Stack

- Python 3
- Pandas and NumPy
- Scikit-learn
- Joblib

## Dataset
Place the CSV file here:

- `data/titanic.csv`

Expected target column:

- `Survived`

## Installation

### Development
```bash
pip install -r requirements.txt
# or with pinned versions
pip install -r requirements-lock.txt
```

### Production (via pip)
```bash
pip install -e .
```

This registers the CLI command `train-titanic` globally.

## Training

```bash
# Using the CLI (after install -e .)
train-titanic --data data/titanic.csv --out artifacts

# Or directly
python main.py --data data/titanic.csv --out artifacts
```

Outputs:
- `artifacts/model.joblib` – trained classifier
- `artifacts/metrics.txt` – evaluation metrics (accuracy, ROC-AUC, etc.)

## Inference

### Batch Prediction
```bash
python inference.py --model artifacts/model.joblib --input new_passengers.csv --output predictions.json
```

### Programmatic Usage
```python
from inference import load_model, predict
import pandas as pd

model = load_model("artifacts/model.joblib")
df = pd.read_csv("new_passengers.csv")
result = predict(model, df)
print(result)  # {"predictions": [...], "probabilities": [...]}
```

## Interactive Web App (Streamlit)

### Launch the Web App
```bash
# Install Streamlit and SHAP first
pip install streamlit shap

# Run the app
streamlit run app.py
```

The app provides:
- **Interactive predictions**: Enter passenger details and get instant survival predictions
- **SHAP explanations**: Understand which features influenced the prediction
- **Model metrics**: View accuracy, ROC-AUC, and other performance metrics
- **Dataset overview**: Explore survival patterns in the Titanic dataset

**Browser**: Opens automatically at `http://localhost:8501`

## Jupyter Notebooks

Explore the analysis and training workflow:

```bash
jupyter notebook notebooks/
```

**Available notebooks:**
- `01_eda.ipynb` - Exploratory Data Analysis (feature distributions, survival patterns, correlations)
- Add more notebooks for detailed analysis

## Docker

```bash
# Build
docker build -t titanic-survivor:latest .

# Train in container
docker run --rm -v $(pwd)/data:/app/data -v $(pwd)/artifacts:/app/artifacts titanic-survivor:latest

# Predict
docker run --rm -v $(pwd):/app titanic-survivor:latest python inference.py --input /app/new_passengers.csv
```

## Testing

```bash
python -m unittest discover -v tests
```

## Production Guide

### Prerequisites
- Python 3.11+
- Docker (optional, for containerized deployment)
- Git

### Local Setup

```bash
# Clone the repo
git clone <repo-url>
cd Portfolio-Task-1-Titanic-Production-Style

# Install dependencies (locked versions recommended for production)
pip install -r requirements-lock.txt
# or
pip install -r requirements.txt

# Install the package
pip install -e .
```

### Production Monitoring

**Key Metrics:**
- **Model Accuracy**: Should remain ≥ baseline (see artifacts/metrics.txt)
- **Input Validation**: Monitor rejection rate for malformed inputs
- **Inference Latency**: Track prediction time per batch
- **Prediction Distribution**: Monitor survival rate over time for data drift

**Alerts:**
- Set alert if accuracy drops > 5% from baseline
- Alert if > 10% of requests fail validation
- Alert if average latency exceeds 100ms per sample

**Logging:**
All inference runs are logged to console (configure in `inference.py`):
```
2026-05-26 10:30:45 - INFO - Input validation passed: 100 rows
2026-05-26 10:30:46 - INFO - Loaded model from artifacts/model.joblib
2026-05-26 10:30:47 - INFO - Generated predictions for 100 samples
```

### CI/CD

GitHub Actions workflow at `.github/workflows/ci.yml` runs:
- Dependency installation
- Unit tests (`python -m unittest discover`)
- On every push/PR

### Model Retraining

To retrain with new data:
```bash
python main.py --data data/titanic_updated.csv --out artifacts
```

New artifacts will overwrite previous `model.joblib` and `metrics.txt`.

### Maintenance

- Keep `requirements-lock.txt` synchronized with production environment
- Test any dependency upgrades in staging first
- Document any schema changes to input data
- Archive old models before retraining

## Project Flow

1. Load the Titanic CSV file.
2. Build a preprocessing pipeline for numeric and categorical features.
3. Compare candidate classifiers (Logistic Regression, Random Forest) with cross-validation.
4. Select the best model and evaluate it on a held-out test set.
5. Save the final model and summary metrics to disk.

## 📊 Limitations

### Current Constraints

1. **Historical Data Only**: The dataset is from 1912. Modern travel dynamics (different demographics, safety standards) mean predictions may not generalize to contemporary scenarios
2. **Missing Values**: Age is missing in ~20% of cases; imputed with median which can introduce bias for certain age groups
3. **Limited Features**: No information about family relationships, destination, or reason for travel
4. **Class Imbalance**: ~62% of passengers died; model may have bias toward predicting death
5. **Small Feature Set**: Only 7-8 features used; real-world survival is influenced by unknown factors
6. **No Temporal Information**: No indication of embarking vs. disembarking times, or evacuation priority
7. **Categorical Simplification**: Port of embarkation has just 3 values (C/Q/S); actual origin/destination relationships lost

### Model Trade-offs

- **Accuracy vs. Interpretability**: Simple models (Logistic Regression) are interpretable but less accurate; complex models (Gradient Boosting) are more accurate but harder to explain
- **Training Time**: Hyperparameter tuning via GridSearchCV is computationally expensive for larger datasets
- **Prediction Speed**: SHAP explanations add latency for real-time systems

## 🚀 Future Scope

### Short-term Enhancements (Weeks)

1. **Feature Engineering**: Create derived features like `family_size` (SibSp + Parch), `title_from_name` (extract titles), and `fare_per_person`
2. **Additional Models**: Add XGBoost, LightGBM, or Neural Networks to the comparison
3. **Class Balancing**: Implement SMOTE or weighted loss functions to handle class imbalance
4. **Cross-Project Notebooks**: Add `02_model_comparison.ipynb` showing side-by-side model performance
5. **Batch Inference Performance**: Optimize inference speed for large CSV files (> 100K rows)

### Medium-term Extensions (Months)

1. **Ensemble Voting**: Create voting classifier combining top 3 models
2. **Uncertainty Quantification**: Add prediction confidence intervals using Conformal Prediction
3. **API Deployment**: Build FastAPI/Flask REST endpoint for real-time predictions
4. **Dashboard**: Create multi-page Streamlit dashboard with model comparison, feature importance, and historical trends
5. **Automated Retraining**: Set up scheduled retraining pipeline with data drift detection
6. **Model Registry**: Implement MLflow for versioning, tracking experiments, and model management

### Long-term Vision (Years)

1. **Transfer Learning**: Fine-tune pre-trained embeddings for passenger profiles
2. **Causal Inference**: Use causal models to understand which features truly impact survival
3. **Synthetic Data Generation**: Create realistic synthetic passenger profiles using GANs
4. **Multi-task Learning**: Predict survival probability, evacuation time, and rescue priority simultaneously
5. **Federated Learning**: Train on historical data from multiple shipwrecks without sharing sensitive records
6. **Interactive Simulation**: Allow users to hypothetically change passenger attributes and see impact on survival

### Research Opportunities

- Investigate why certain demographics had higher survival rates (societal bias in evacuation procedures)
- Compare with other maritime disasters (Lusitania, RMS Queen Mary) to identify generalizable patterns
- Analyze feature importance across different demographic groups (subgroup fairness analysis)

## Project Structure

```
.
├── main.py              # Training script
├── inference.py         # Inference with validation
├── app.py               # Streamlit interactive web app
├── pyproject.toml       # Package metadata
├── Dockerfile           # Container definition
├── Makefile             # Convenience commands
├── requirements.txt     # Python dependencies
├── requirements-lock.txt # Pinned versions
├── LICENSE              # MIT
├── README.md            # This file
├── .gitignore           # Git ignore patterns
├── .github/workflows/ci.yml # GitHub Actions
├── data/
│   └── titanic.csv      # Training dataset
├── notebooks/           # Jupyter notebooks
│   └── 01_eda.ipynb     # Exploratory Data Analysis
├── artifacts/           # Trained model & metrics
└── tests/
    └── test_quick.py    # Smoke tests
```

## Tech Stack

- **Python 3.11+**
- **Pandas & NumPy** – data manipulation
- **Scikit-learn** – ML models and preprocessing
- **Joblib** – model persistence
- **Matplotlib & Seaborn** – visualization
