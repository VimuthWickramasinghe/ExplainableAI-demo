import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import shap
import matplotlib.pyplot as plt

# Page Config
st.set_page_config(page_title="XAI Decision Support System", layout="wide")

@st.cache_resource
def load_data_and_model():
    # Generate dummy customer data
    np.random.seed(42)
    n = 1000
    df = pd.DataFrame({
        'Age': np.random.randint(18, 70, size=n),
        'Monthly_Charge': np.random.uniform(20.0, 120.0, size=n),
        'Tenure_Months': np.random.randint(1, 72, size=n),
        'Support_Calls': np.random.randint(0, 5, size=n),
        'Contract_Type': np.random.randint(0, 2, size=n) # 0: Month-to-Month, 1: Annual
    })
    # Target: Churn logic
    df['Churn'] = ((df['Support_Calls'] > 2) | 
                   (df['Contract_Type'] == 0) & (df['Monthly_Charge'] > 80.0)).astype(int)
    
    X = df.drop(columns=['Churn'])
    y = df['Churn']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    return model, X_train, X_test

model, X_train, X_test = load_data_and_model()

# UI Sidebar for User Inputs
st.sidebar.header("Customer Parameters")
age = st.sidebar.slider("Age", 18, 70, 35)
monthly_charge = st.sidebar.slider("Monthly Charge ($)", 20.0, 120.0, 65.0)
tenure = st.sidebar.slider("Tenure (Months)", 1, 72, 12)
support_calls = st.sidebar.slider("Support Calls", 0, 5, 1)
contract_type = st.sidebar.selectbox("Contract Type", ["Month-to-Month", "Annual"])
contract_val = 0 if contract_type == "Month-to-Month" else 1

# Compile user profile
input_df = pd.DataFrame([{
    'Age': age,
    'Monthly_Charge': monthly_charge,
    'Tenure_Months': tenure,
    'Support_Calls': support_calls,
    'Contract_Type': contract_val
}])

# Main Panel
st.title("🛡️ Explainable AI Decision Support System")
st.markdown("### Customer Churn Risk Prediction & Interpretation Dashboard")

# Prediction Execution
prediction = model.predict(input_df)[0]
prob = model.predict_proba(input_df)[0][1]

col1, col2 = st.columns(2)

with col1:
    st.subheader("Prediction Results")
    if prediction == 1:
        st.error(f"**High Risk of Churn** (Probability: {prob:.2%})")
    else:
        st.success(f"**Low Risk of Churn** (Probability: {prob:.2%})")
        
    st.write("Current Profile Settings:")
    st.dataframe(input_df)

with col2:
    st.subheader("Actionable Recommendation")
    if prob > 0.6:
        st.warning("Recommendation: Offer a discount or assign a customer retention specialist immediately.")
    elif prob > 0.3:
        st.info("Recommendation: Monitor engagement levels; send satisfaction survey.")
    else:
        st.success("Recommendation: Stable account. No special action required.")

# Explainable AI (SHAP) Section
st.markdown("---")
st.subheader("🔍 Model Explanation (Why did the AI make this decision?)")
st.write("The waterfall plot below explains how each individual feature pushed the model score away from the base value towards the final prediction.")

# 1. Initialize the explainer
explainer = shap.TreeExplainer(model, X_train)

# 2. Extract SHAP values
shap_values = explainer(input_df)

# 3. Create matplotlib container
fig, ax = plt.subplots(figsize=(8, 4))

# 4. FIXED: Index the row and select the 'Churn' class probability slice (index 1)
# Use shap_values[0, :, 1] or shap_values[0][:, 1] depending on your SHAP version
shap_slice = shap_values[0, :, 1] 

shap.plots.waterfall(shap_slice, max_display=5, show=False)
st.pyplot(fig)
