# app.py

import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -------------------------------
# Load Model
# -------------------------------
@st.cache_resource
def load_model():
    return joblib.load("best_model.pkl")

model = load_model()

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(page_title="Churn Prediction", layout="centered")

st.title("📊 Customer Churn Prediction")

# -------------------------------
# Inputs
# -------------------------------
st.header("🧾 Customer Information")

gender = st.selectbox("Gender", ["Male", "Female"])
SeniorCitizen = st.selectbox("Senior Citizen", [0, 1])
Partner = st.selectbox("Partner", ["Yes", "No"])
Dependents = st.selectbox("Dependents", ["Yes", "No"])

PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
MultipleLines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])

InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

OnlineSecurity = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
OnlineBackup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
DeviceProtection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
TechSupport = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])

StreamingTV = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
StreamingMovies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
PaperlessBilling = st.selectbox("Paperless Billing", ["Yes", "No"])

PaymentMethod = st.selectbox("Payment Method", [
    "Electronic check", "Mailed check",
    "Bank transfer (automatic)", "Credit card (automatic)"
])

tenure = st.slider("Tenure", 0, 72, 12)
MonthlyCharges = st.number_input("Monthly Charges", 0.0, 10000.0, 500.0)
TotalCharges = st.number_input("Total Charges", 0.0, 200000.0, 5000.0)

# -------------------------------
# Preprocessing
# -------------------------------
def preprocess_input():
    data = {
        "gender": gender,
        "SeniorCitizen": SeniorCitizen,
        "Partner": Partner,
        "Dependents": Dependents,
        "tenure": tenure,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges
    }

    df = pd.DataFrame([data])

    # One-hot encoding
    df_encoded = pd.get_dummies(df)

    # -------------------------------
    # Smart Alignment Trick 🔥
    # -------------------------------
    try:
        # If model has feature_names_in_
        model_features = model.feature_names_in_
        
        df_encoded = df_encoded.reindex(columns=model_features, fill_value=0)

    except:
        st.warning("⚠️ Model feature names not found. Prediction may be unreliable.")

    return df_encoded

# -------------------------------
# Prediction
# -------------------------------
if st.button("🔍 Predict"):

    input_df = preprocess_input()

    prediction = model.predict(input_df)[0]

    try:
        probability = model.predict_proba(input_df)[0][1]
    except:
        probability = None

    st.subheader("📢 Result")

    if probability:
        st.write(f"Probability of churn: **{probability:.2%}**")
        st.progress(int(probability * 100))

    if prediction == 1:
        st.error("⚠️ Customer likely to churn")
    else:
        st.success("✅ Customer likely to stay")