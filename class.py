import streamlit as st
import pickle
import numpy as np

model = pickle.load(open("models/knn_model.pkl", "rb"))
scaler = pickle.load(open("models/scaler.pkl", "rb"))

st.title("Heart Disease Prediction using KNN Classification")

st.write("Enter Patient Details")

age = st.number_input("Age", 1, 100, 50)

sex = st.selectbox("Sex", [0,1])

cp = st.selectbox("Chest Pain Type", [0,1,2,3])

trestbps = st.number_input("Resting Blood Pressure", 50, 250, 120)

chol = st.number_input("Cholesterol", 100, 600, 200)

fbs = st.selectbox("Fasting Blood Sugar", [0,1])

restecg = st.selectbox("Resting ECG", [0,1,2])

thalach = st.number_input("Maximum Heart Rate", 50, 250, 150)

exang = st.selectbox("Exercise Induced Angina", [0,1])

oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.0)

slope = st.selectbox("Slope", [0,1,2])

ca = st.selectbox("Number of Major Vessels", [0,1,2,3,4])

thal = st.selectbox("Thal", [0,1,2,3])

input_data = np.array([
    [
        age,
        sex,
        cp,
        trestbps,
        chol,
        fbs,
        restecg,
        thalach,
        exang,
        oldpeak,
        slope,
        ca,
        thal
    ]
])

scaled_data = scaler.transform(input_data)

if st.button("Predict"):

    prediction = model.predict(scaled_data)

    probability = model.predict_proba(scaled_data)

    if prediction[0] == 1:
        st.error("Heart Disease Detected")
    else:
        st.success("No Heart Disease")

    st.write("Prediction Probability :", probability)