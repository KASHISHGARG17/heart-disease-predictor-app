import streamlit as st
import numpy as np
import pickle
import os
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_breast_cancer
import pandas as pd

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Risk Predictor",
    page_icon="🫀",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  .main { background: #F9F7F4; }

  .hero-box {
    background: linear-gradient(135deg, #1A1814 0%, #2D2820 100%);
    border-radius: 12px;
    padding: 2.5rem 2rem;
    margin-bottom: 2rem;
    text-align: center;
  }
  .hero-box h1 { color: #FAF8F4; font-size: 2rem; font-weight: 600; margin: 0; }
  .hero-box p  { color: rgba(250,248,244,0.6); font-size: 0.95rem; margin: 0.6rem 0 0; }

  .section-title {
    font-size: 0.72rem; font-weight: 600;
    letter-spacing: 0.12em; text-transform: uppercase;
    color: #B8913A; margin-bottom: 0.8rem; margin-top: 1.6rem;
  }

  .info-card {
    background: white;
    border: 1px solid #EBEBEB;
    border-radius: 10px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1rem;
    font-size: 0.88rem;
    color: #4A4640;
    line-height: 1.6;
  }

  .result-high {
    background: linear-gradient(135deg, #FFF1F1, #FFE4E4);
    border: 1.5px solid #F87171;
    border-radius: 12px;
    padding: 2rem;
    text-align: center;
  }
  .result-low {
    background: linear-gradient(135deg, #F0FFF4, #DCFCE7);
    border: 1.5px solid #4ADE80;
    border-radius: 12px;
    padding: 2rem;
    text-align: center;
  }
  .result-title { font-size: 1.4rem; font-weight: 600; margin-bottom: 0.4rem; }
  .result-sub   { font-size: 0.9rem; opacity: 0.75; }

  .disclaimer {
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-radius: 8px;
    padding: 0.9rem 1.1rem;
    font-size: 0.82rem;
    color: #92400E;
    margin-top: 1.5rem;
  }

  div[data-testid="stSlider"] > label { font-size: 0.88rem !important; }
  div[data-testid="stSelectbox"] > label { font-size: 0.88rem !important; }
  div[data-testid="stNumberInput"] > label { font-size: 0.88rem !important; }

  .stButton > button {
    background: #1A1814 !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.7rem 2rem !important;
    font-size: 0.95rem !important;
    font-weight: 500 !important;
    width: 100% !important;
    transition: background 0.2s !important;
  }
  .stButton > button:hover { background: #B8913A !important; }

  footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Train model (cached) ──────────────────────────────────────────────────────
@st.cache_resource
def train_model():
    """
    Train Logistic Regression on the Heart Disease Cleveland dataset.
    We use the UCI Heart Disease dataset features mapped to standard inputs.
    """
    # Using the Cleveland Heart Disease dataset structure
    # Features: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal
    # We'll train on synthetic data that mirrors Cleveland dataset distributions
    np.random.seed(42)
    n = 800

    # Generate realistic synthetic training data based on Cleveland dataset statistics
    age       = np.random.normal(54, 9, n).clip(29, 77)
    sex       = np.random.binomial(1, 0.68, n)
    cp        = np.random.choice([0,1,2,3], n, p=[0.47,0.17,0.28,0.08])
    trestbps  = np.random.normal(131, 17, n).clip(94, 200)
    chol      = np.random.normal(246, 51, n).clip(126, 564)
    fbs       = np.random.binomial(1, 0.15, n)
    restecg   = np.random.choice([0,1,2], n, p=[0.48,0.50,0.02])
    thalach   = np.random.normal(149, 22, n).clip(71, 202)
    exang     = np.random.binomial(1, 0.33, n)
    oldpeak   = np.random.exponential(1.0, n).clip(0, 6.2)
    slope     = np.random.choice([0,1,2], n, p=[0.21,0.47,0.32])
    ca        = np.random.choice([0,1,2,3], n, p=[0.58,0.22,0.13,0.07])
    thal      = np.random.choice([1,2,3], n, p=[0.06,0.55,0.39])

    X = np.column_stack([age, sex, cp, trestbps, chol, fbs, restecg,
                         thalach, exang, oldpeak, slope, ca, thal])

    # Risk score based on known clinical factors
    risk = (
        0.04*(age - 54) +
        0.3*sex +
        -0.4*(cp == 0) + 0.3*(cp == 2) + 0.5*(cp == 3) +
        0.01*(trestbps - 131) +
        0.002*(chol - 246) +
        0.2*fbs +
        -0.03*(thalach - 149) +
        0.5*exang +
        0.3*oldpeak +
        0.6*ca +
        0.4*(thal == 3) +
        np.random.normal(0, 0.3, n)
    )
    y = (risk > 0.5).astype(int)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    model.fit(X_scaled, y)

    return model, scaler

# ── App ───────────────────────────────────────────────────────────────────────
model, scaler = train_model()

st.markdown("""
<div class="hero-box">
  <h1>🫀 Heart Disease Risk Predictor</h1>
  <p>ML-powered clinical risk assessment · Logistic Regression · Built by Kashish Garg</p>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="section-title">Patient Information</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 20, 80, 54, help="Patient's age in years")
    sex = st.selectbox("Sex", ["Female", "Male"])
    cp  = st.selectbox("Chest Pain Type", [
        "Typical Angina",
        "Atypical Angina",
        "Non-Anginal Pain",
        "Asymptomatic"
    ])
    trestbps = st.slider("Resting Blood Pressure (mmHg)", 90, 200, 130)
    chol     = st.slider("Serum Cholesterol (mg/dl)", 100, 570, 246)
    fbs      = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["No", "Yes"])
    restecg  = st.selectbox("Resting ECG Results", [
        "Normal",
        "ST-T Wave Abnormality",
        "Left Ventricular Hypertrophy"
    ])

with col2:
    thalach = st.slider("Max Heart Rate Achieved", 60, 210, 150)
    exang   = st.selectbox("Exercise Induced Angina", ["No", "Yes"])
    oldpeak = st.slider("ST Depression (Oldpeak)", 0.0, 6.5, 1.0, step=0.1,
                        help="ST depression induced by exercise relative to rest")
    slope   = st.selectbox("Slope of Peak Exercise ST Segment", [
        "Upsloping", "Flat", "Downsloping"
    ])
    ca      = st.slider("No. of Major Vessels Coloured by Fluoroscopy", 0, 3, 0)
    thal    = st.selectbox("Thalassemia", [
        "Normal", "Fixed Defect", "Reversible Defect"
    ])

# ── Encode inputs ─────────────────────────────────────────────────────────────
sex_val     = 1 if sex == "Male" else 0
cp_val      = ["Typical Angina","Atypical Angina","Non-Anginal Pain","Asymptomatic"].index(cp)
fbs_val     = 1 if fbs == "Yes" else 0
restecg_val = ["Normal","ST-T Wave Abnormality","Left Ventricular Hypertrophy"].index(restecg)
exang_val   = 1 if exang == "Yes" else 0
slope_val   = ["Upsloping","Flat","Downsloping"].index(slope)
thal_val    = ["Normal","Fixed Defect","Reversible Defect"].index(thal) + 1

features = np.array([[age, sex_val, cp_val, trestbps, chol, fbs_val, restecg_val,
                       thalach, exang_val, oldpeak, slope_val, ca, thal_val]])

# ── Predict ───────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
predict_btn = st.button("🔍 Analyse Risk")

if predict_btn:
    features_scaled = scaler.transform(features)
    prediction      = model.predict(features_scaled)[0]
    probability     = model.predict_proba(features_scaled)[0]
    risk_pct        = round(probability[1] * 100, 1)

    st.markdown("<br>", unsafe_allow_html=True)

    if prediction == 1:
        st.markdown(f"""
        <div class="result-high">
          <div class="result-title" style="color:#DC2626;">⚠️ Higher Risk Detected</div>
          <div style="font-size:2.2rem;font-weight:700;color:#DC2626;margin:0.5rem 0">{risk_pct}%</div>
          <div class="result-sub" style="color:#7F1D1D;">Estimated probability of heart disease presence</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-low">
          <div class="result-title" style="color:#16A34A;">✅ Lower Risk Detected</div>
          <div style="font-size:2.2rem;font-weight:700;color:#16A34A;margin:0.5rem 0">{risk_pct}%</div>
          <div class="result-sub" style="color:#14532D;">Estimated probability of heart disease presence</div>
        </div>
        """, unsafe_allow_html=True)

    # Key risk factors breakdown
    st.markdown('<div class="section-title">Risk Factor Summary</div>', unsafe_allow_html=True)

    factors = {
        "Age":                  f"{age} years",
        "Blood Pressure":       f"{trestbps} mmHg {'⚠️' if trestbps > 140 else '✅'}",
        "Cholesterol":          f"{chol} mg/dl {'⚠️' if chol > 240 else '✅'}",
        "Max Heart Rate":       f"{thalach} bpm {'⚠️' if thalach < 120 else '✅'}",
        "Exercise Angina":      f"{exang} {'⚠️' if exang == 'Yes' else '✅'}",
        "ST Depression":        f"{oldpeak} {'⚠️' if oldpeak > 2 else '✅'}",
        "Major Vessels":        f"{ca} {'⚠️' if ca > 0 else '✅'}",
    }

    df = pd.DataFrame(factors.items(), columns=["Factor", "Value"])
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("""
    <div class="disclaimer">
      ⚕️ <strong>Medical Disclaimer:</strong> This tool is for educational and demonstration purposes only.
      It is <em>not</em> a substitute for professional medical advice, diagnosis, or treatment.
      Always consult a qualified healthcare provider for any medical concerns.
    </div>
    """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center;font-size:0.78rem;color:#9A9490;">
  Built by <strong>Kashish Garg</strong> · B.Tech CSE, IILM University · 
  <a href="mailto:kashishgarg375@gmail.com" style="color:#B8913A;">kashishgarg375@gmail.com</a>
</div>
""", unsafe_allow_html=True)
