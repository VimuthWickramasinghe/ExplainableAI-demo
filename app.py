import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import shap
import matplotlib.pyplot as plt

# 1. SETUP PAGE CONFIG AND TITLE
st.set_page_config(page_title="XAI Housing Predictor", layout="centered")
st.title("🏡 Explainable AI (XAI) Housing Predictor")
st.write("Adjust house features to see how the AI makes its prediction in real-time.")

# 2. GENERATE SYNTHETIC DATA & TRAIN MODEL (Cached for speed)
@st.cache_resource
def train_model():
    np.random.seed(42)
    n_samples = 1000
    
    # Features
    sqft = np.random.normal(2000, 500, n_samples).astype(int)
    age = np.random.randint(1, 50, n_samples)
    bedrooms = np.random.choice([2, 3, 4, 5], n_samples)
    
    # Target (Price in thousands) with some random noise
    price = (sqft * 0.15) - (age * 2) + (bedrooms * 25) + np.random.normal(100, 20, n_samples)
    
    X = pd.DataFrame({'SqFt': sqft, 'Age (Years)': age, 'Bedrooms': bedrooms})
    y = price
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    # Initialize SHAP explainer
    explainer = shap.TreeExplainer(model)
    return model, explainer, X

model, explainer, X = train_model()

# 3. SIDEBAR USER CONTROLS
st.sidebar.header("🏠 Modify House Features")
user_sqft = st.sidebar.slider("Square Footage (SqFt)", int(X['SqFt'].min()), int(X['SqFt'].max()), 2000)
user_age = st.sidebar.slider("Age of House (Years)", int(X['Age (Years)'].min()), int(X['Age (Years)'].max()), 15)
user_bedrooms = st.sidebar.slider("Number of Bedrooms", int(X['Bedrooms'].min()), int(X['Bedrooms'].max()), 3)

# Create a DataFrame for the single user input
user_input = pd.DataFrame({
    'SqFt': [user_sqft],
    'Age (Years)': [user_age],
    'Bedrooms': [user_bedrooms]
})

# 4. GENERATE PREDICTION & SHAP VALUES
prediction = model.predict(user_input)[0]
shap_values = explainer(user_input)

# 5. DISPLAY RESULTS & EXPLANATION
st.subheader("🤖 AI Prediction")
st.metric(label="Estimated House Value", value=f"${prediction:,.2f}k")

st.markdown("---")
st.subheader("📊 XAI Explanation (SHAP Waterfall Plot)")
st.write(
    "**How to read this:** The baseline value is the average price of all houses ($E[f(X)]$). "
    "**Red arrows (+)** push the price higher, and **blue arrows (-)** pull the price lower. "
    "They sum up perfectly to reach the final predicted value ($f(x)$)."
)

# Render the SHAP plot using Matplotlib
fig, ax = plt.subplots(figsize=(8, 4))
shap.plots.waterfall(shap_values[0], max_display=10, show=False)
st.pyplot(fig)
