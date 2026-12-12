import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Configure Streamlit layout and title
st.set_page_config(page_title="Smart Logistics Delay Predictor", layout="wide")
st.title("🚚 Smart Logistics Delay Predictor")
st.write("""
This application uses an optimized **Random Forest Classifier** model to predict whether
an e-commerce delivery will experience delays based on operational, weather, and traffic factors.
""")

# Load the pre-trained Tuned Random Forest model
@st.cache_resource
def load_model():
    return joblib.load('best_rf_model.joblib')

try:
    model = load_model()
    st.success("✅ Predictive Model loaded successfully!")
except Exception as e:
    st.error(f"❌ Error loading model: {e}. Please ensure 'best_rf_model.joblib' exists in the app directory.")

st.subheader("Enter Delivery Parameters")
col1, col2 = st.columns(2)

with col1:
    customer_rating = st.slider("Customer Rating (1.0 - 5.0)", 1.0, 5.0, 4.0, 0.1)
    discount_percent = st.slider("Discount Percent (%)", 0, 100, 10, 1)
    order_value = st.number_input("Order Value ($)", min_value=0.0, max_value=10000.0, value=150.0, step=0.1)
    processing_time_hours = st.number_input("Processing Time (hours)", min_value=0.0, max_value=100.0, value=12.0, step=0.1)
    warehouse_distance_km = st.number_input("Warehouse Distance (km)", min_value=0.0, max_value=1000.0, value=50.0, step=0.1)

with col2:
    dispatch_delay_hours = st.number_input("Dispatch Delay (hours)", min_value=0.0, max_value=48.0, value=2.0, step=0.1)
    estimated_delivery_days = st.slider("Estimated Delivery Days", 1, 30, 5, 1)
    shipping_risk_score = st.slider("Shipping Risk Score (1.0 - 5.0)", 1.0, 5.0, 2.5, 0.1)
    delivery_efficiency_score = st.number_input("Delivery Efficiency Score (%)", min_value=0.0, max_value=100.0, value=85.0, step=0.1)
    seller_performance_score = st.number_input("Seller Performance Score (%)", min_value=0.0, max_value=100.0, value=90.0, step=0.1)

st.subheader("Contextual Conditions")
holiday_period = st.selectbox("Holiday Period", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
peak_season = st.selectbox("Peak Season", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

# User chooses categories
traffic_level = st.selectbox("Traffic Level", ["Low", "Medium", "High"])
weather_condition = st.selectbox("Weather Condition", ["Clear", "Rainy", "Snowy", "Foggy", "Stormy", "Sunny"])

# Prepare input features mapping exactly to the 19 model columns.
# Categorical dummy columns are explicitly mapped as numeric integers (1 or 0)
input_dict = {
    'customer_rating': float(customer_rating),
    'discount_percent': int(discount_percent),
    'order_value': float(order_value),
    'processing_time_hours': float(processing_time_hours),
    'warehouse_distance_km': float(warehouse_distance_km),
    'dispatch_delay_hours': float(dispatch_delay_hours),
    'estimated_delivery_days': int(estimated_delivery_days),
    'shipping_risk_score': float(shipping_risk_score),
    'delivery_efficiency_score': float(delivery_efficiency_score),
    'seller_performance_score': float(seller_performance_score),
    'holiday_period': int(holiday_period),
    'peak_season': int(peak_season),

    # Manual mapping to model's 19 one-hot encoded columns (using 1/0 integers to ensure model compatibility)
    'traffic_level_Low': 1 if traffic_level == "Low" else 0,
    'traffic_level_Medium': 1 if traffic_level == "Medium" else 0,
    'weather_condition_Foggy': 1 if weather_condition == "Foggy" else 0,
    'weather_condition_Rainy': 1 if weather_condition == "Rainy" else 0,
    'weather_condition_Snowy': 1 if weather_condition == "Snowy" else 0,
    'weather_condition_Stormy': 1 if weather_condition == "Stormy" else 0,
    'weather_condition_Sunny': 1 if weather_condition == "Sunny" else 0
}

features_df = pd.DataFrame([input_dict])

# Strict order enforcement matching X_train column ordering
model_features = [
    'customer_rating', 'discount_percent', 'order_value',
    'processing_time_hours', 'warehouse_distance_km', 'dispatch_delay_hours',
    'estimated_delivery_days', 'shipping_risk_score',
    'delivery_efficiency_score', 'seller_performance_score',
    'holiday_period', 'peak_season', 'traffic_level_Low',
    'traffic_level_Medium', 'weather_condition_Foggy',
    'weather_condition_Rainy', 'weather_condition_Snowy',
    'weather_condition_Stormy', 'weather_condition_Sunny'
]

# Force alignment with correct dtypes
features_df = features_df.reindex(columns=model_features, fill_value=0)

st.markdown("---")
st.subheader("Prediction Output")
if st.button("Run Predictor", type="primary"):
    try:
        prediction = model.predict(features_df)[0]
        prediction_proba = model.predict_proba(features_df)[0]

        if prediction == 1:
            st.error(f"🚨 Prediction: Late Delivery (Confidence: {prediction_proba[1]:.2%})")
        else:
            st.success(f"✅ Prediction: On Time Delivery (Confidence: {prediction_proba[0]:.2%})")
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
        st.write("Debug DataFrame Columns:", list(features_df.columns))
        st.write("Debug DataFrame Types:", features_df.dtypes.to_dict())
