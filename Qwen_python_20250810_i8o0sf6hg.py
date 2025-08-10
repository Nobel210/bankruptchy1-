# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import io

# Load model and features
@st.cache_resource
def load_model():
    model = joblib.load('bankruptcy_model.pkl')
    features = joblib.load('model_features.pkl')
    return model, features

try:
    model, feature_names = load_model()
except FileNotFoundError:
    st.error("Model files not found. Make sure 'bankruptcy_model.pkl' and 'model_features.pkl' are in the app directory.")
    st.stop()

# App title
st.title("🏦 Company Bankruptcy Prediction Dashboard")
st.markdown("Upload a CSV file to get **bulk predictions**.")

# File uploader
uploaded_file = st.file_uploader("📤 Upload your company data (CSV)", type="csv")

if uploaded_file is not None:
    # Read uploaded data
    input_df = pd.read_csv(uploaded_file, header=None)

    # Check number of columns
    if input_df.shape[1] == len(feature_names) + 1:
        st.info("Last column detected — assuming it's `Bankrupt?` (will be ignored for prediction)")
        X_input = input_df.iloc[:, :-1].copy()
    elif input_df.shape[1] == len(feature_names):
        X_input = input_df.copy()
    else:
        st.error(f"Expected {len(feature_names)} or {len(feature_names)+1} columns, got {input_df.shape[1]}")
        st.stop()

    # Assign feature names
    X_input.columns = feature_names

    # Show sample
    st.write("Preview of input ")
    st.dataframe(X_input.head())

    # ✅ Preprocessing: Convert to numeric, handle missing values, Winsorize
    X_input = X_input.apply(pd.to_numeric, errors='coerce')
    X_input.fillna(X_input.median(numeric_only=True), inplace=True)

    # Apply Winsorizing (Capping outliers)
    X_input = X_input.apply(
        lambda x: x.clip(lower=x.quantile(0.01), upper=x.quantile(0.99)) if x.dtype.kind in 'biufc' else x
    )

    # Predict
    try:
        pred = model.predict(X_input)
        prob = model.predict_proba(X_input)[:, 1]

        # Create result dataframe
        result_df = input_df.copy()
        result_df['Prediction_Bankrupt'] = pred
        result_df['Probability_Bankrupt'] = prob

        # Rename for clarity
        col_names = [f'Feature_{i}' for i in range(result_df.shape[1]-2)]
        col_names += ['Prediction_Bankrupt', 'Probability_Bankrupt']
        result_df.columns = col_names

        # Display results
        st.subheader("📊 Bulk Prediction Results")
        st.dataframe(result_df)

        # Chart
        st.bar_chart(result_df['Prediction_Bankrupt'].value_counts())

        # Download button
        def convert_df_to_csv(df):
            output = io.StringIO()
            df.to_csv(output, index=False)
            return output.getvalue()

        csv = convert_df_to_csv(result_df)
        st.download_button(
            label="📥 Download Predictions as CSV",
            data=csv,
            file_name="bankruptcy_predictions.csv",
            mime="text/csv"
        )
    except Exception as e:
        st.error(f"Failed to make predictions. Error: {str(e)}")
        st.stop()

# Sidebar info
with st.sidebar:
    st.header("ℹ️ Info")
    st.write("""
    - Model: Random Forest
    - Target: Bankrupt? (0 or 1)
    - Outliers: Capped at 1st & 99th percentile
    - Upload CSV with same number of columns
    """)