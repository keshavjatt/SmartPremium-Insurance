import streamlit as st
import sys
import os

# Add the parent directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.join(current_dir, '..')
sys.path.append(parent_dir)

from src.predict import predict_premium

st.set_page_config(page_title="SmartPremium", layout="centered")

st.title("💰 SmartPremium - Insurance Premium Prediction")

st.write("Fill customer details below to predict the insurance premium.")

# --- Input widgets (expand as per dataset features) ---
age = st.number_input("Age", min_value=18, max_value=100, value=35)
gender = st.selectbox("Gender", ["Male", "Female"])
annual_income = st.number_input("Annual Income (₹)", min_value=0, step=1000, value=300000)
marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
number_of_dependents = st.number_input("Number of Dependents", min_value=0, max_value=10, value=0)
education_level = st.selectbox("Education Level", ["High School", "Bachelor's", "Master's", "PhD"])
occupation = st.selectbox("Occupation", ["Employed", "Self-Employed", "Unemployed"])
health_score = st.slider("Health Score (1-100)", min_value=1, max_value=100, value=75)
location = st.selectbox("Location Type", ["Urban", "Suburban", "Rural"])
policy_type = st.selectbox("Policy Type", ["Basic", "Comprehensive", "Premium"])
previous_claims = st.number_input("Previous Claims (count)", min_value=0, max_value=50, value=0)
vehicle_age = st.number_input("Vehicle Age (years)", min_value=0, max_value=50, value=5)
credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=650)
insurance_duration = st.number_input("Insurance Duration (years)", min_value=1, max_value=30, value=1)
smoking_status = st.selectbox("Smoking Status", ["No", "Yes"])
exercise_frequency = st.selectbox("Exercise Frequency", ["Daily", "Weekly", "Monthly", "Rarely"])
property_type = st.selectbox("Property Type", ["House", "Apartment", "Condo"])

# Predict button
if st.button("Predict Premium"):
    input_data = {
        "Age": age,
        "Gender": gender,
        "Annual Income": annual_income,
        "Marital Status": marital_status,
        "Number of Dependents": number_of_dependents,
        "Education Level": education_level,
        "Occupation": occupation,
        "Health Score": health_score,
        "Location": location,
        "Policy Type": policy_type,
        "Previous Claims": previous_claims,
        "Vehicle Age": vehicle_age,
        "Credit Score": credit_score,
        "Insurance Duration": insurance_duration,
        "Smoking Status": smoking_status,
        "Exercise Frequency": exercise_frequency,
        "Property Type": property_type
    }

    try:
        premium = predict_premium(input_data)
        st.success(f"Predicted Insurance Premium: ₹ {premium:,.2f}")
    except Exception as e:
        st.error(f"Prediction error: {e}")