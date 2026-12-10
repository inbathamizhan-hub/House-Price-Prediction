
import streamlit as st
import numpy as np
import joblib

# Load trained model
model = joblib.load('house_price_model.pkl')

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 House Price Prediction System")
st.write("Enter property details to predict the house price.")

st.subheader("Property Details")

crim = st.number_input("Crime Rate", min_value=0.0, value=0.1)
zn = st.number_input("Residential Land", min_value=0.0, value=10.0)
indus = st.number_input("Industrial Area", min_value=0.0, value=5.0)
chas = st.selectbox("River Proximity", [0, 1])
nox = st.number_input("Pollution Level", min_value=0.0, value=0.5)
rm = st.number_input("Average Rooms", min_value=1.0, value=6.0)
age = st.number_input("Building Age", min_value=0.0, max_value=100.0, value=50.0)
dis = st.number_input("Distance", min_value=0.0, value=4.0)
rad = st.number_input("Road Accessibility", min_value=1, value=5)
tax = st.number_input("Property Tax", min_value=0, value=300)
ptratio = st.number_input("Student Teacher Ratio", min_value=0.0, value=18.0)
b = st.number_input("B Value", min_value=0.0, value=390.0)
lstat = st.number_input("LSTAT", min_value=0.0, value=10.0)

if st.button("Predict House Price"):
    features = np.array([[
        crim, zn, indus, chas, nox, rm, age,
        dis, rad, tax, ptratio, b, lstat
    ]])

    prediction = model.predict(features)

    st.success(
        f"Estimated House Price: ${prediction[0] * 1000:,.2f}"
    )
