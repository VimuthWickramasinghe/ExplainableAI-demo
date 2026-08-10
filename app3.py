import streamlit as st
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import shap
import matplotlib.pyplot as plt

# Page Layout Configuration
st.set_page_config(page_title="XAI Medical Decision Support", layout="wide")

@st.cache_resource
def load_real_data_and_model():
    # Load authentic clinical dataset
    raw_data = load_breast_cancer(as_frame=True)
    df = raw_data.frame
    
    # Restrict features to a clean, highly interpretable subset for clinical presentation
    key_features = [
        'mean radius', 'mean texture', 'mean perimeter', 'mean area',
        'mean smoothness', 'mean concavity', 'mean concave points'
    ]
    
    X = df[key_features]
    y = df['target'] # 0: Malignant, 1: Benign
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train robust classification engine
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    return model, X_train, X_test, key_features

model, X_train, X_test, key_features = load_real_data_and_model()

# UI Sidebar for Clinical Parameter Inputs (Anchored to dataset bounds)
st.sidebar.header("🔬 Patient Clinical Indicators")
st.sidebar.markdown("Adjust parameters calculated from cell nuclei image analysis.")

user_inputs = {}
# Generate dynamic sliders mapping exactly to feature ranges from historical data
for col in key_features:
    min_val = float(X_train[col].min())
    max_val = float(X_train[col].max())
    mean_val = float(X_train[col].mean())
    user_inputs[col] = st.sidebar.slider(f"{col.title()}", min_val, max_val, mean_val)

# Compile patient profile row
input_df = pd.DataFrame([user_inputs])

# Main Dashboard View
st.title("🩺 Medical Decision Support System with XAI")
st.markdown("### Real Dataset Diagnostic Screening Engine (Wisconsin Breast Cancer)")

# Execute Risk Computations
prediction = model.predict(input_df)[0]
probabilities = model.predict_proba(input_df)[0]

# Display Segment Split
col1, col2 = st.columns(2)

with col1:
    st.subheader("Diagnostic Engine Outcome")
    if prediction == 0:
        # Class 0: Malignant
        st.error(f"⚠️ **High Malignancy Risk Identified** (Probability: {probabilities[0]:.2%})")
    else:
        # Class 1: Benign
        st.success(f"✅ **Low Risk Profile: Likely Benign** (Probability: {probabilities[1]:.2%})")
        
    st.write("Active Diagnostic Parameters Input:")
    st.dataframe(input_df)

with col2:
    st.subheader("Actionable Clinical Protocols")
    if probabilities[0] > 0.65:
        st.error("Priority Recommendation: Expedite diagnostic core needle biopsy and schedule a comprehensive oncology consult.")
    elif probabilities[0] > 0.30:
        st.warning("Priority Recommendation: Flag for short-interval ultrasound follow-up (3-6 months) and multi-disciplinary case review.")
    else:
        st.info("Priority Recommendation: Routinely document findings and return patient to a standard annual mammography screening track.")

# Explainable AI (SHAP Matrix Fix Applied)
st.markdown("---")
st.subheader("🔍 Explainable AI Diagnostics (SHAP Waterfall Profile)")
st.write(
    "The visualization mapping below details how individual diagnostic indicators drove the model away from "
    "the base validation baseline to arrive at this specific risk allocation score."
)

# 1. Initialize global explainer
explainer = shap.TreeExplainer(model, X_train)

# 2. Derive metrics matrix
shap_values = explainer(input_df)

# 3. Handle multi-class matrix mapping slice explicitly
# Index [0] = first observation row
# Index [:, 0] = maps explicitly to Malignancy probability factors (Class 0)
shap_slice_malignant = shap_values[0, :, 0]

# 4. Generate matplotlib layout instance
fig, ax = plt.subplots(figsize=(10, 4.5))
shap.plots.waterfall(shap_slice_malignant, max_display=7, show=False)

# Render plotting canvas cleanly into layout block
st.pyplot(fig)
