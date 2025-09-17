import streamlit as st
import pandas as pd
import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.models import load_model

# Load model and preprocessor
model = load_model("model_from_scratch.h5")
with open("preprocessor.pkl", "rb") as f:
    preprocessor = pickle.load(f)

st.title("📊 Student Pass/Fail Prediction (ANN)")

# Input form
st.sidebar.header("Enter Student Details")
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
study_hours = st.sidebar.slider("Study Hours", 0, 10, 5)
attendance = st.sidebar.slider("Attendance (%)", 40, 100, 75)
previous_score = st.sidebar.slider("Previous Score", 20, 100, 60)
salary = st.sidebar.number_input("Salary", min_value=15000, max_value=120000, value=50000, step=1000)
address = st.sidebar.selectbox("Address", ["Address1", "Address2", "Address3"])
geography = st.sidebar.selectbox("Geography", ["Asia", "Europe", "France", "America"])

# Create dataframe for input
input_df = pd.DataFrame({
    "gender": [gender],
    "study_hours": [study_hours],
    "attendance": [attendance],
    "previous_score": [previous_score],
    "salary": [salary],
    "address": [address],
    "geography": [geography]
})

# Preprocess
X_new = preprocessor.transform(input_df)

# Predict
probs = model.predict(X_new).flatten()
pred = int((probs >= 0.5).astype(int))

# Show results
st.subheader("Prediction Result")
st.write(f"**Probability of Passing:** {probs[0]:.2f}")

if pred == 1:
    st.success("✅ The student is predicted to **PASS**")
else:
    st.error("❌ The student is predicted to **FAIL**")
