import streamlit as st
import numpy as np
import pickle
import os

# Base directory of app.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Model folder path
MODEL_DIR = os.path.join(BASE_DIR, "model")

# Load files safely
with open(os.path.join(MODEL_DIR, "model.pkl"), "rb") as f:
    model = pickle.load(f)

with open(os.path.join(MODEL_DIR, "job_encoder.pkl"), "rb") as f:
    le_job = pickle.load(f)

with open(os.path.join(MODEL_DIR, "overtime_encoder.pkl"), "rb") as f:
    le_ot = pickle.load(f)

with open(os.path.join(MODEL_DIR, "dept_encoder.pkl"), "rb") as f:
    le_dept = pickle.load(f)

# UI
st.title("HR Attrition Prediction")

age = st.number_input("Age", 18, 60)
salary = st.number_input("Salary", 10000, 200000)
job = st.selectbox("Job Role", le_job.classes_)
job_sat = st.slider("Job Satisfaction (%)", 0, 100)
exp = st.number_input("Experience", 0, 40)
ot = st.selectbox("OverTime", le_ot.classes_)
wlb = st.slider("Work Life Balance (%)", 0, 100)
dept = st.selectbox("Department", le_dept.classes_)

job_enc = le_job.transform([job])[0]
ot_enc = le_ot.transform([ot])[0]
dept_enc = le_dept.transform([dept])[0]

if st.button("Predict"):
    data = np.array([[age, salary, job_enc, job_sat, exp, ot_enc, wlb, dept_enc]])
    result = model.predict(data)

    if result[0] == 1:
        st.error("Employee may leave")
    else:
        st.success("Employee will stay")