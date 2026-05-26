"""
Streamlit Interactive App - Titanic Survival Prediction
Shows model predictions with SHAP explainability
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
from pathlib import Path

# Page config
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header { font-size: 3em; color: #1f77b4; font-weight: bold; text-align: center; margin-bottom: 0.5em; }
    .metric-card { background-color: #f0f2f6; padding: 1.5em; border-radius: 0.5em; border-left: 4px solid #1f77b4; }
    .prediction-box { background-color: #e8f4f8; padding: 2em; border-radius: 0.5em; text-align: center; }
    .survived { color: #00aa00; font-weight: bold; font-size: 1.3em; }
    .not-survived { color: #aa0000; font-weight: bold; font-size: 1.3em; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">⚓ Titanic Survival Predictor</div>', unsafe_allow_html=True)

# Load model and preprocessor
@st.cache_resource
def load_model_and_data():
    model = joblib.load("artifacts/model.joblib")
    df_train = pd.read_csv("data/titanic.csv")
    return model, df_train

try:
    model, df_train = load_model_and_data()
except FileNotFoundError:
    st.error("⚠️ Model not found! Please run `python main.py --data data/titanic.csv --out artifacts` first.")
    st.stop()

# Sidebar - Input features
st.sidebar.header("🔧 Passenger Details")

col1, col2 = st.sidebar.columns(2)
with col1:
    pclass = st.number_input("Passenger Class", min_value=1, max_value=3, value=3, help="1=First, 2=Second, 3=Third")
    age = st.number_input("Age", min_value=0, max_value=100, value=30, help="Passenger age in years")
    sibsp = st.number_input("Siblings/Spouses", min_value=0, max_value=8, value=0)

with col2:
    parch = st.number_input("Parents/Children", min_value=0, max_value=6, value=0)
    fare = st.number_input("Ticket Fare ($)", min_value=0.0, max_value=512.0, value=50.0)
    sex = st.selectbox("Sex", ["male", "female"])

embarked = st.sidebar.selectbox("Port of Embarkation", ["Cherbourg", "Queenstown", "Southampton"])
embarked_map = {"Cherbourg": "C", "Queenstown": "Q", "Southampton": "S"}

# Create input dataframe
input_data = pd.DataFrame({
    'Pclass': [pclass],
    'Sex': [sex],
    'Age': [age],
    'SibSp': [sibsp],
    'Parch': [parch],
    'Fare': [fare],
    'Embarked': [embarked_map[embarked]]
})

# Main prediction
st.markdown("---")
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("📊 Model Prediction")
    
    try:
        # Make prediction
        if isinstance(model, dict):
            # Handle case where model has preprocessor
            preprocessor = model.get('preprocessor')
            clf = model.get('model')
        else:
            # Handle case where model is just the pipeline
            if hasattr(model, 'named_steps'):
                preprocessor = model.named_steps.get('preprocessor')
                clf = model.named_steps.get('clf')
            else:
                preprocessor = None
                clf = model
        
        # Transform input
        if preprocessor:
            input_transformed = preprocessor.transform(input_data)
        else:
            input_transformed = input_data
        
        # Get prediction and probability
        prediction = clf.predict(input_transformed)[0]
        probability = clf.predict_proba(input_transformed)[0]
        
        # Display prediction
        if prediction == 1:
            st.markdown('<div class="prediction-box"><div class="survived">✓ SURVIVED</div></div>', unsafe_allow_html=True)
            prob_text = f"Probability: **{probability[1]:.1%}**"
        else:
            st.markdown('<div class="prediction-box"><div class="not-survived">✗ DID NOT SURVIVE</div></div>', unsafe_allow_html=True)
            prob_text = f"Probability: **{probability[0]:.1%}**"
        
        st.markdown(prob_text)
        
        # Model metrics
        st.markdown("### Model Performance")
        metrics_file = Path("artifacts/metrics.txt")
        if metrics_file.exists():
            metrics_text = metrics_file.read_text()
            for line in metrics_text.split('\n')[:5]:
                if line.strip():
                    st.text(line)
    
    except Exception as e:
        st.error(f"❌ Prediction error: {str(e)}")

with col2:
    st.subheader("🔍 SHAP Explainability")
    
    try:
        # Create SHAP explainer
        explainer = shap.TreeExplainer(clf) if hasattr(clf, 'tree_') else shap.KernelExplainer(clf.predict, input_transformed[:1])
        shap_values = explainer.shap_values(input_transformed)
        
        # Handle binary classification
        if isinstance(shap_values, list):
            shap_vals = shap_values[1]
        else:
            shap_vals = shap_values
        
        # Force plot
        fig, ax = plt.subplots(figsize=(10, 3))
        try:
            shap.force_plot(explainer.expected_value if isinstance(explainer.expected_value, (int, float)) else explainer.expected_value[1],
                          shap_vals[0], input_transformed[0], feature_names=preprocessor.get_feature_names_out() if preprocessor else input_data.columns.tolist(),
                          matplotlib=True, show=False)
            st.pyplot(fig)
        except:
            st.info("📊 SHAP visualization loading...")
            st.write("Top features influencing prediction:")
            feature_names = preprocessor.get_feature_names_out() if preprocessor else input_data.columns.tolist()
            importance_df = pd.DataFrame({
                'Feature': feature_names,
                'Impact': np.abs(shap_vals[0])
            }).sort_values('Impact', ascending=False).head(5)
            st.dataframe(importance_df, use_container_width=True)
    
    except Exception as e:
        st.warning(f"SHAP visualization: {str(e)}")

# Dataset Info
st.markdown("---")
st.subheader("📈 Dataset Overview")
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Passengers", len(df_train))
    survived_count = (df_train['Survived'] == 1).sum()
    st.metric("Survived", f"{survived_count} ({survived_count/len(df_train):.1%})")

with col2:
    st.metric("Average Age", f"{df_train['Age'].mean():.1f} years")
    st.metric("Average Fare", f"${df_train['Fare'].mean():.2f}")

with col3:
    male_count = (df_train['Sex'] == 'male').sum()
    st.metric("Male Passengers", f"{male_count} ({male_count/len(df_train):.1%})")
    female_count = (df_train['Sex'] == 'female').sum()
    st.metric("Female Passengers", f"{female_count} ({female_count/len(df_train):.1%})")

st.markdown("""
---
**📚 About This App:**
- Built with Streamlit for interactive predictions
- Uses SHAP for model explainability
- Trained on Kaggle Titanic dataset
- Model: Gradient Boosting Classifier with hyperparameter tuning
""")
