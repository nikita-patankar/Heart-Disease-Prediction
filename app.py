"""
Heart Disease Prediction — Streamlit Web App
============================================
Run:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="wide",
)

# ── Model helpers ─────────────────────────────────────────────────────────────
MODEL_PATH = "heart_disease_model.pkl"

@st.cache_resource
def train_and_save_model():
    """Always retrain using the local sklearn version to avoid version mismatch."""
    df = pd.read_csv("heart.csv").drop_duplicates()

    le_cp  = LabelEncoder()
    le_ecg = LabelEncoder()
    le_slp = LabelEncoder()

    df["Sex"]            = df["Sex"].map({"M": 1, "F": 0})
    df["ExerciseAngina"] = df["ExerciseAngina"].map({"Y": 1, "N": 0})
    df["ChestPainType"]  = le_cp.fit_transform(df["ChestPainType"])
    df["RestingECG"]     = le_ecg.fit_transform(df["RestingECG"])
    df["ST_Slope"]       = le_slp.fit_transform(df["ST_Slope"])

    X = df.drop("HeartDisease", axis=1)
    y = df["HeartDisease"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    acc = round(accuracy_score(y_test, model.predict(X_test)) * 100, 2)

    bundle = {
        "model":           model,
        "feature_columns": list(X.columns),
        "le_cp":           le_cp,
        "le_ecg":          le_ecg,
        "le_slp":          le_slp,
        "accuracy":        acc,
    }

    joblib.dump(bundle, MODEL_PATH)
    return bundle


def predict(bundle, inputs: dict):
    model = bundle["model"]
    cols  = bundle["feature_columns"]
    df    = pd.DataFrame([inputs])[cols]
    pred  = model.predict(df)[0]
    prob  = model.predict_proba(df)[0][1] * 100
    return pred, prob


# ── Load model ────────────────────────────────────────────────────────────────
bundle   = train_and_save_model()
le_cp    = bundle["le_cp"]
le_ecg   = bundle["le_ecg"]
le_slp   = bundle["le_slp"]
accuracy = bundle["accuracy"]

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <h1 style='text-align:center; color:#c0392b;'>❤️ Heart Disease Prediction</h1>
    <p style='text-align:center; font-size:16px;'>
        Enter patient details below and click <b>Predict</b> to assess heart disease risk.
    </p>
    <hr/>
    """,
    unsafe_allow_html=True,
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("ℹ️ About")
    st.write(
        "This app uses a **Random Forest** classifier trained on the "
        "Heart Failure Prediction Dataset (918 patients)."
    )
    st.metric("Model Accuracy", f"{accuracy}%")
    st.write("**Algorithm:** Random Forest (100 trees)")
    st.markdown("---")
    st.warning("⚠️ For educational purposes only. Not a substitute for medical advice.")

# ── Input form ────────────────────────────────────────────────────────────────
st.subheader("🧾 Patient Information")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**Demographics**")
    age = st.number_input("Age (years)", min_value=1, max_value=120, value=54)
    sex = st.selectbox("Sex", options=["Male", "Female"])
    sex_val = 1 if sex == "Male" else 0

with col2:
    st.markdown("**Clinical Readings**")
    resting_bp  = st.number_input("Resting Blood Pressure (mm Hg)", min_value=0, max_value=300, value=130)
    cholesterol = st.number_input("Cholesterol (mg/dl)", min_value=0, max_value=600, value=200)
    fasting_bs  = st.selectbox("Fasting Blood Sugar > 120 mg/dl?", options=["No (0)", "Yes (1)"])
    fasting_bs_val = 0 if fasting_bs.startswith("No") else 1
    max_hr  = st.number_input("Max Heart Rate (bpm)", min_value=60, max_value=250, value=150)
    oldpeak = st.number_input("Oldpeak (ST depression)", min_value=-5.0, max_value=10.0, value=1.0, step=0.1)

with col3:
    st.markdown("**Diagnostic Results**")
    chest_pain = st.selectbox(
        "Chest Pain Type",
        options=["ASY — Asymptomatic", "ATA — Atypical Angina",
                 "NAP — Non-Anginal Pain", "TA — Typical Angina"],
    )
    chest_pain_code = chest_pain.split(" ")[0]
    chest_pain_val  = le_cp.transform([chest_pain_code])[0]

    resting_ecg = st.selectbox(
        "Resting ECG",
        options=["Normal", "ST — ST-T wave abnormality",
                 "LVH — Left ventricular hypertrophy"],
    )
    resting_ecg_code = resting_ecg.split(" ")[0]
    resting_ecg_val  = le_ecg.transform([resting_ecg_code])[0]

    exercise_angina     = st.selectbox("Exercise-Induced Angina?", options=["No", "Yes"])
    exercise_angina_val = 1 if exercise_angina == "Yes" else 0

    st_slope = st.selectbox(
        "ST Slope",
        options=["Up — Upsloping", "Flat — Flat", "Down — Downsloping"],
    )
    st_slope_code = st_slope.split(" ")[0]
    st_slope_val  = le_slp.transform([st_slope_code])[0]

# ── Predict button ────────────────────────────────────────────────────────────
st.markdown("---")
predict_clicked = st.button("🔍 Predict Heart Disease", use_container_width=False)

if predict_clicked:
    inputs = {
        "Age":            age,
        "Sex":            sex_val,
        "ChestPainType":  chest_pain_val,
        "RestingBP":      resting_bp,
        "Cholesterol":    cholesterol,
        "FastingBS":      fasting_bs_val,
        "RestingECG":     resting_ecg_val,
        "MaxHR":          max_hr,
        "ExerciseAngina": exercise_angina_val,
        "Oldpeak":        oldpeak,
        "ST_Slope":       st_slope_val,
    }

    prediction, probability = predict(bundle, inputs)

    st.markdown("### 🩺 Result")

    if prediction == 1:
        st.error(
            f"**⚠️ Heart Disease DETECTED**\n\n"
            f"Estimated Risk: **{probability:.1f}%**\n\n"
            "Please consult a cardiologist for further evaluation."
        )
    else:
        st.success(
            f"**✅ No Heart Disease Detected**\n\n"
            f"Estimated Risk: **{probability:.1f}%**\n\n"
            "Continue maintaining a healthy lifestyle."
        )

    st.markdown(f"**Risk Probability: {probability:.1f}%**")
    st.progress(int(min(probability, 100)))

    # ── Input Summary — all values cast to str to avoid Arrow error ───────────
    with st.expander("📋 Input Summary"):
        summary_data = {
            "Feature": [
                "Age", "Sex", "Chest Pain Type", "Resting BP",
                "Cholesterol", "Fasting Blood Sugar", "Resting ECG",
                "Max Heart Rate", "Exercise Angina", "Oldpeak", "ST Slope"
            ],
            "Value": [
                str(age), sex, chest_pain_code, f"{resting_bp} mm Hg",
                f"{cholesterol} mg/dl", fasting_bs, resting_ecg_code,
                f"{max_hr} bpm", exercise_angina, str(oldpeak), st_slope_code
            ]
        }
        # Convert entire DataFrame to strings to prevent Arrow serialization error
        summary_df = pd.DataFrame(summary_data).astype(str)
        st.table(summary_df)
