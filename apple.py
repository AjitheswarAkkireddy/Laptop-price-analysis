import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model and feature names
model = joblib.load("laptop_price_xgb.pkl")

# Define the top 10 features manually (from your screenshot)
top_features = [
    'PrimaryStorageType_SSD',
    'Ram',
    'RAM_CPU',
    'TypeName_Notebook',
    'GPU_model_FirePro W6150M',
    'TypeName_Workstation',
    'GPU_model_Radeon R7 M445',
    'Company_Razer',
    'GPU_model_Quadro M3000M',
    'CPU_model_Xeon E3-1535M v5'
]

# Full feature names (you can also save and load this list if available)
# Replace this with your actual model feature_names_
full_features = model.get_booster().feature_names

st.title("💻 Laptop Price Predictor")

st.sidebar.header("Input Top 10 Laptop Specs")
user_inputs = {}

# Collect only the top 10 feature inputs from the user
for feature in top_features:
    if 'Yes' in feature or 'No' in feature or feature.startswith(('Company_', 'TypeName_', 'OS_', 'CPU_', 'GPU_', 'PrimaryStorageType_', 'SecondaryStorageType_', 'Screen_')):
        user_inputs[feature] = st.sidebar.selectbox(feature, [0, 1], index=0)
    else:
        user_inputs[feature] = st.sidebar.number_input(feature, value=0.0)

if st.sidebar.button("Predict Price"):
    # Create input DataFrame with all features initialized to 0
    input_df = pd.DataFrame([{feat: 0 for feat in full_features}])

    # Fill the top 10 features with user input
    for feature, value in user_inputs.items():
        input_df.at[0, feature] = value

    prediction = model.predict(input_df)[0]

    st.success(f"💰 Predicted Laptop Price: €{prediction:.2f}")

