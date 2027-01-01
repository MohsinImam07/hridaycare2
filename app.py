import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# Page Config
# ============================================================
st.set_page_config(
    page_title="HridayCare – 10-Year CHD Risk",
    page_icon="❤️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ============================================================
# Custom CSS
# ============================================================
st.markdown("""
<style>
    .stButton > button {
        background-color: #c41e3a;
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.55rem 1.1rem;
    }
    .stButton > button:hover {
        background-color: #a01830;
        color: white;
        border: none;
    }
    div[data-testid="stVerticalBlock"] > div {
        gap: 0.4rem;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Header
# ============================================================
st.markdown("""
<div style="text-align:center; padding: 8px 0 18px 0;">
    <h1 style="color:#c41e3a; margin-bottom:4px;">❤️ HridayCare</h1>
    <p style="color:#555; font-size:1.15rem; margin-top:0;">
        10-Year Coronary Heart Disease Risk Predictor
    </p>
    <p style="color:#888; font-size:0.92rem;">
        Machine Learning model trained on Framingham Heart Study data · Educational use only
    </p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# Load & Train Model (cached)
# ============================================================
@st.cache_resource
def load_and_train():
    df = pd.read_csv("framingham.csv")

    # Keep only rows that have the target
    df = df.dropna(subset=["TenYearCHD"])

    features = [
        "male", "age", "education", "currentSmoker", "cigsPerDay",
        "BPMeds", "prevalentStroke", "prevalentHyp", "diabetes",
        "totChol", "sysBP", "diaBP", "BMI", "heartRate", "glucose"
    ]

    X = df[features]
    y = df["TenYearCHD"]

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))
    ])

    pipeline.fit(X, y)
    return pipeline, features


# Try to load the model
try:
    model, feature_names = load_and_train()
except FileNotFoundError:
    st.error("❌ `framingham.csv` not found. Please place the file in the same folder as `app.py`.")
    st.info("You can download the Framingham dataset from Kaggle or other public sources that host the classic framingham.csv file.")
    st.stop()
except Exception as e:
    st.error(f"Error loading data or training model: {e}")
    st.stop()


# ============================================================
# Section Title
# ============================================================
st.markdown("""
<h3 style="color:#8b0000; border-bottom:2px solid #ffcdd2; padding-bottom:6px;">
    Enter Patient Details
</h3>
""", unsafe_allow_html=True)


# ============================================================
# Input Form
# ============================================================
col1, col2 = st.columns(2)

with col1:
    st.markdown("**Demographics & Lifestyle**")
    male = st.selectbox(
        "Sex",
        options=[1, 0],
        format_func=lambda x: "Male" if x == 1 else "Female"
    )
    age = st.slider("Age (years)", 30, 80, 50)
    education = st.selectbox(
        "Education level",
        options=[1, 2, 3, 4],
        format_func=lambda x: {
            1: "Some High School",
            2: "High School / GED",
            3: "Some College",
            4: "College"
        }[x]
    )
    currentSmoker = st.selectbox(
        "Current smoker?",
        options=[0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )
    cigsPerDay = st.number_input(
        "Cigarettes per day",
        min_value=0, max_value=60, value=0, step=1
    )
    BPMeds = st.selectbox(
        "On blood pressure medication?",
        options=[0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )
    prevalentStroke = st.selectbox(
        "History of stroke?",
        options=[0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

with col2:
    st.markdown("**Clinical Measurements**")
    prevalentHyp = st.selectbox(
        "Hypertensive?",
        options=[0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )
    diabetes = st.selectbox(
        "Diabetic?",
        options=[0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )
    totChol = st.number_input(
        "Total cholesterol (mg/dL)",
        min_value=100, max_value=600, value=200, step=1
    )
    sysBP = st.number_input(
        "Systolic BP (mmHg)",
        min_value=80, max_value=250, value=120, step=1
    )
    diaBP = st.number_input(
        "Diastolic BP (mmHg)",
        min_value=40, max_value=150, value=80, step=1
    )
    heartRate = st.number_input(
        "Heart rate (bpm)",
        min_value=40, max_value=150, value=75, step=1
    )
    glucose = st.number_input(
        "Glucose (mg/dL)",
        min_value=40, max_value=400, value=80, step=1
    )


# ============================================================
# BMI Section (calculate from weight & height)
# ============================================================
st.markdown("**Anthropometrics (BMI)**")
bmi_col1, bmi_col2, bmi_col3 = st.columns(3)

with bmi_col1:
    weight_kg = st.number_input(
        "Weight (kg)",
        min_value=30.0, max_value=250.0, value=70.0, step=0.1
    )
with bmi_col2:
    height_m = st.number_input(
        "Height (metres)",
        min_value=1.20, max_value=2.30, value=1.70, step=0.01, format="%.2f"
    )
with bmi_col3:
    # Live BMI preview
    if height_m > 0:
        bmi_preview = round(weight_kg / (height_m ** 2), 1)
    else:
        bmi_preview = 0.0
    st.metric("Calculated BMI", f"{bmi_preview}")


# ============================================================
# Predict Button
# ============================================================
if st.button("Predict 10-Year CHD Risk", type="primary", use_container_width=True):

    # Calculate final BMI
    if height_m <= 0:
        st.error("Height must be greater than 0.")
        st.stop()

    BMI = round(weight_kg / (height_m ** 2), 1)

    # Prepare input row in the exact order the model expects
    input_data = pd.DataFrame([[
        male, age, education, currentSmoker, cigsPerDay,
        BPMeds, prevalentStroke, prevalentHyp, diabetes,
        totChol, sysBP, diaBP, BMI, heartRate, glucose
    ]], columns=feature_names)

    # Prediction
    proba = model.predict_proba(input_data)[0][1]
    risk_pct = proba * 100

    # Risk category
    if risk_pct < 10:
        category = "Low"
        color = "#2e7d32"
        alert_type = "success"
    elif risk_pct < 20:
        category = "Moderate"
        color = "#ef6c00"
        alert_type = "warning"
    else:
        category = "Higher"
        color = "#c62828"
        alert_type = "error"

    # ---------- Result Card ----------
    st.markdown(f"""
    <div style="
        background: white;
        border-radius: 12px;
        padding: 22px 26px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.08);
        border-left: 6px solid #c41e3a;
        margin: 22px 0 12px 0;">
        <h3 style="margin-top:0; color:#c41e3a;">Prediction Result</h3>
        <p style="font-size:1.25rem; margin-bottom:6px;">
            Estimated 10-year CHD risk:
            <strong style="font-size:1.45rem;">{risk_pct:.1f}%</strong>
        </p>
        <p style="color:#555; margin:0 0 12px 0;">
            Risk Category:
            <strong style="color:{color}; font-size:1.1rem;">{category}</strong>
        </p>
        <hr style="border:none; border-top:1px solid #eee; margin:12px 0;">
        <p style="font-size:1.05rem; margin:0;">
            Body Mass Index (BMI):
            <strong>{BMI} kg/m²</strong>
            &nbsp;·&nbsp;
            Weight: {weight_kg} kg &nbsp;|&nbsp; Height: {height_m} m
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Progress bar
    st.progress(min(proba, 1.0))

    # Alert message
    if alert_type == "success":
        st.success(f"**Low risk** – Estimated probability of CHD in the next 10 years is **{risk_pct:.1f}%**.")
    elif alert_type == "warning":
        st.warning(f"**Moderate risk** – Estimated probability of CHD in the next 10 years is **{risk_pct:.1f}%**.")
    else:
        st.error(f"**Higher risk** – Estimated probability of CHD in the next 10 years is **{risk_pct:.1f}%**. Please consult a healthcare professional.")


# ============================================================
# Disclaimer
# ============================================================
st.markdown("""
<div style="
    background: #fff3f3;
    border: 1px solid #ffcdd2;
    border-radius: 10px;
    padding: 15px 20px;
    margin-top: 28px;
    font-size: 0.92rem;
    color: #555;">
    <strong>Disclaimer:</strong> This tool is for educational purposes only.
    It uses a logistic regression model trained on the Framingham Heart Study dataset
    and is <em>not</em> a medical diagnosis. Always consult a qualified healthcare professional
    for personal health advice.
</div>
""", unsafe_allow_html=True)


# ============================================================
# Footer
# ============================================================
st.markdown("""
<div style="
    text-align:center;
    margin-top: 36px;
    padding: 15px 0;
    color: #999;
    font-size: 0.88rem;
    border-top: 1px solid #eee;">
    Made with ❤️ for learning and awareness · HridayCare<br>
 <span style="font-size:0.8rem;">
 ML model trained on Framingham Heart Study data</span>
</div>
""", unsafe_allow_html=True)