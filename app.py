import streamlit as st
import numpy as np
import joblib
import os

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Predictor | Stacking",
    page_icon="🧩",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main-header {
        background: linear-gradient(135deg, #0d1b4b 0%, #1a237e 55%, #3949ab 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(26,35,126,0.3);
    }
    .main-header h1 { color: white; margin: 0; font-size: 2rem; font-weight: 700; }
    .main-header p  { color: rgba(255,255,255,0.85); margin: 0.4rem 0 0; font-size: 1rem; }

    .result-positive {
        background: linear-gradient(135deg, #fff8f0, #fdebd0);
        border-left: 6px solid #e53935;
        padding: 1.8rem 2rem; border-radius: 14px; margin: 1rem 0;
        box-shadow: 0 4px 16px rgba(229,57,53,0.15);
    }
    .result-negative {
        background: linear-gradient(135deg, #f0f4ff, #e8eaf6);
        border-left: 6px solid #1a237e;
        padding: 1.8rem 2rem; border-radius: 14px; margin: 1rem 0;
        box-shadow: 0 4px 16px rgba(26,35,126,0.15);
    }
    .result-positive h3 { color: #b71c1c; margin: 0 0 0.5rem; font-size: 1.3rem; }
    .result-negative h3 { color: #0d1b4b; margin: 0 0 0.5rem; font-size: 1.3rem; }
    .result-positive p, .result-negative p { margin: 0; color: #555; font-size: 0.95rem; }

    .prob-wrap { background:#f0f0f0; border-radius:8px; height:14px; margin:0.5rem 0; overflow:hidden; }
    .prob-fill  { height:100%; border-radius:8px; }

    .metric-card {
        background: white; border: 1px solid #e8eaf6;
        border-radius: 12px; padding: 1.1rem;
        text-align: center; box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }
    .metric-card .val { font-size: 1.7rem; font-weight: 700; color: #1a237e; }
    .metric-card .lbl { font-size: 0.75rem; color: #888; margin-top: 0.2rem; }

    .layer-box {
        background: white; border: 1px solid #e8eaf6;
        border-radius: 12px; padding: 1rem 1.2rem; margin-bottom: 0.6rem;
        box-shadow: 0 2px 6px rgba(0,0,0,0.05);
    }
    .layer-title { font-size: 0.8rem; font-weight: 600; color: #888; text-transform: uppercase;
                   letter-spacing: 0.05em; margin-bottom: 0.5rem; }
    .model-chip {
        display: inline-block; padding: 0.25rem 0.7rem; border-radius: 20px;
        font-size: 0.8rem; font-weight: 500; margin: 0.2rem;
    }
    .chip-blue   { background: #e8eaf6; color: #1a237e; border: 1px solid #c5cae9; }
    .chip-red    { background: #ffebee; color: #b71c1c; border: 1px solid #ffcdd2; }
    .chip-green  { background: #e8f5e9; color: #1b5e20; border: 1px solid #c8e6c9; }

    .vote-bar-wrap { background:#f0f0f0; border-radius:6px; height:14px; overflow:hidden; margin:0.3rem 0; }
    .vote-disease  { height:100%; float:left; background:linear-gradient(90deg,#e53935,#ef5350); }
    .vote-healthy  { height:100%; float:left; background:linear-gradient(90deg,#1a237e,#3949ab); }

    .stacking-info {
        background: #f8f9ff; border: 1px solid #e8eaf6;
        border-radius: 10px; padding: 1rem 1.2rem;
        margin-top: 1rem; font-size: 0.88rem; color: #555;
    }

    .stButton > button {
        background: linear-gradient(135deg, #0d1b4b, #1a237e) !important;
        color: white !important; border: none !important;
        border-radius: 10px !important; padding: 0.65rem 2.5rem !important;
        font-size: 1rem !important; font-weight: 600 !important;
        width: 100% !important;
        box-shadow: 0 4px 15px rgba(26,35,126,0.3) !important;
        transition: all 0.2s !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(26,35,126,0.45) !important;
    }

    div[data-testid="metric-container"] {
        background: white; border: 1px solid #e8eaf6;
        border-radius: 10px; padding: 0.8rem;
        box-shadow: 0 2px 6px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)

# ── Load Model ─────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_model():
    model  = joblib.load(os.path.join(BASE_DIR, "models", "stacking_model.pkl"))
    scaler = joblib.load(os.path.join(BASE_DIR, "models", "scaler.pkl"))
    return model, scaler

try:
    model, scaler = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"⚠️ Could not load model: {e}")

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🧩 Heart Disease Predictor</h1>
    <p>Stacking Classifier · RF + DT + KNN + AdaBoost → Logistic Regression Meta-Learner</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📋 Patient Information")

    st.markdown("### 🧬 Demographics")
    age = st.slider("Age (years)", 20, 80, 50)
    sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")

    st.markdown("### 🫀 Cardiac Symptoms")
    cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3],
                      format_func=lambda x: {0:"Typical Angina", 1:"Atypical Angina",
                                              2:"Non-Anginal Pain", 3:"Asymptomatic"}[x])
    thalach = st.slider("Max Heart Rate Achieved (bpm)", 60, 220, 150)
    exang   = st.selectbox("Exercise-Induced Angina", [0, 1],
                            format_func=lambda x: "No" if x == 0 else "Yes")
    oldpeak = st.slider("ST Depression (Oldpeak)", 0.0, 7.0, 1.0, step=0.1)
    slope   = st.selectbox("Slope of ST Segment", [0, 1, 2],
                            format_func=lambda x: {0:"Upsloping", 1:"Flat", 2:"Downsloping"}[x])

    st.markdown("### 🩸 Lab Results")
    trestbps = st.slider("Resting Blood Pressure (mmHg)", 80, 200, 120)
    chol     = st.slider("Serum Cholesterol (mg/dl)", 100, 600, 200)
    fbs      = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1],
                             format_func=lambda x: "No" if x == 0 else "Yes")
    restecg  = st.selectbox("Resting ECG", [0, 1, 2],
                             format_func=lambda x: {0:"Normal", 1:"ST-T Abnormality",
                                                    2:"LV Hypertrophy"}[x])

    st.markdown("### 🔬 Other Tests")
    ca   = st.selectbox("Major Vessels Colored by Fluoroscopy", [0, 1, 2, 3])
    thal = st.selectbox("Thalassemia", [1, 2, 3],
                         format_func=lambda x: {1:"Normal", 2:"Fixed Defect",
                                                3:"Reversible Defect"}[x])

# ── Summary Cards ──────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.markdown(f'<div class="metric-card"><div class="val">{age}</div><div class="lbl">Age</div></div>', unsafe_allow_html=True)
c2.markdown(f'<div class="metric-card"><div class="val">{thalach}</div><div class="lbl">Max Heart Rate</div></div>', unsafe_allow_html=True)
c3.markdown(f'<div class="metric-card"><div class="val">{chol}</div><div class="lbl">Cholesterol</div></div>', unsafe_allow_html=True)
c4.markdown(f'<div class="metric-card"><div class="val">{trestbps}</div><div class="lbl">Blood Pressure</div></div>', unsafe_allow_html=True)

st.markdown("---")

# ── Stack Architecture diagram ─────────────────────────────────────────────────
with st.expander("🧩 Stacking Architecture", expanded=True):
    st.markdown("""
    <div class="layer-box">
        <div class="layer-title">Layer 1 — Base Learners (train with 5-fold CV)</div>
        <span class="model-chip chip-blue">🌲 Random Forest</span>
        <span class="model-chip chip-blue">🌿 Decision Tree</span>
        <span class="model-chip chip-blue">📍 KNN</span>
        <span class="model-chip chip-blue">⚡ AdaBoost</span>
    </div>
    <div style="text-align:center;font-size:1.2rem;color:#888;margin:0.2rem 0;">↓ outputs (meta-features)</div>
    <div class="layer-box">
        <div class="layer-title">Layer 2 — Meta Learner (learns from base predictions)</div>
        <span class="model-chip chip-red">🎯 Logistic Regression</span>
    </div>
    <div style="text-align:center;font-size:1.2rem;color:#888;margin:0.2rem 0;">↓</div>
    <div class="layer-box">
        <div class="layer-title">Final Output</div>
        <span class="model-chip chip-green">✅ Final Prediction</span>
    </div>
    """, unsafe_allow_html=True)

# ── Input Summary ──────────────────────────────────────────────────────────────
with st.expander("📊 Full Input Summary", expanded=False):
    import pandas as pd
    feat_names = ['age','sex','cp','trestbps','chol','fbs','restecg',
                  'thalach','exang','oldpeak','slope','ca','thal']
    feat_vals  = [age, sex, cp, trestbps, chol, fbs, restecg,
                  thalach, exang, oldpeak, slope, ca, thal]
    st.dataframe(pd.DataFrame({'Feature': feat_names, 'Value': feat_vals}),
                 use_container_width=True, hide_index=True)

# ── Predict ────────────────────────────────────────────────────────────────────
st.markdown("### 🔮 Prediction")
predict_btn = st.button("Analyse Risk with Stacking →")

if predict_btn:
    if not model_loaded:
        st.error("Model not loaded. Check the models/ folder.")
    else:
        input_arr    = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                                   thalach, exang, oldpeak, slope, ca, thal]])
        input_scaled = scaler.transform(input_arr)
        prediction   = model.predict(input_scaled)[0]
        probability  = model.predict_proba(input_scaled)[0]

        prob_pos = probability[1] * 100
        prob_neg = probability[0] * 100

        if prediction == 1:
            st.markdown(f"""
            <div class="result-positive">
                <h3>⚠️ High Risk of Heart Disease Detected</h3>
                <p>The Stacking ensemble predicts <strong>presence of heart disease</strong> with
                <strong>{prob_pos:.1f}% confidence</strong>. Please consult a cardiologist promptly.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-negative">
                <h3>✅ Low Risk — No Heart Disease Detected</h3>
                <p>The Stacking ensemble predicts <strong>absence of heart disease</strong> with
                <strong>{prob_neg:.1f}% confidence</strong>. Continue healthy lifestyle habits.</p>
            </div>
            """, unsafe_allow_html=True)

        # Probability bars
        st.markdown("#### Prediction Confidence")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"**No Disease — {prob_neg:.1f}%**")
            st.markdown(f"""<div class="prob-wrap"><div class="prob-fill"
                style="width:{prob_neg:.1f}%;background:linear-gradient(90deg,#1a237e,#3949ab);"></div></div>""",
                unsafe_allow_html=True)
        with col2:
            st.markdown(f"**Heart Disease — {prob_pos:.1f}%**")
            st.markdown(f"""<div class="prob-wrap"><div class="prob-fill"
                style="width:{prob_pos:.1f}%;background:linear-gradient(90deg,#e53935,#ef5350);"></div></div>""",
                unsafe_allow_html=True)

        # Metrics
        m1, m2, m3 = st.columns(3)
        m1.metric("Final Prediction",    "Disease" if prediction == 1 else "No Disease")
        m2.metric("Disease Probability", f"{prob_pos:.1f}%")
        m3.metric("Confidence Level",
                  "High"     if max(prob_pos, prob_neg) > 70 else
                  "Moderate" if max(prob_pos, prob_neg) > 55 else "Low")

        # Base learner predictions
        st.markdown("#### 🧩 Base Learner Breakdown")
        base_names  = ['Random Forest', 'Decision Tree', 'KNN', 'AdaBoost']
        base_colors = ['#3949ab', '#1e88e5', '#039be5', '#e67e22']
        base_preds, base_probs = [], []

        for estimator in model.estimators_:
            bp = estimator.predict(input_scaled)[0]
            bprob = estimator.predict_proba(input_scaled)[0][1] * 100

            base_preds.append(bp)
            base_probs.append(bprob)

        cols = st.columns(4)
        for col, name, pred, prob, color in zip(cols, base_names, base_preds, base_probs, base_colors):
            badge = "🔴 Disease" if pred == 1 else "🟢 No Disease"
            col.markdown(f"""
            <div style="background:white;border:1px solid #e8eaf6;border-radius:10px;
                        padding:0.9rem;text-align:center;box-shadow:0 2px 6px rgba(0,0,0,0.05);">
                <div style="font-size:0.75rem;color:#888;font-weight:600;">{name}</div>
                <div style="font-size:1rem;font-weight:700;color:{color};margin:0.3rem 0;">{badge}</div>
                <div style="font-size:0.8rem;color:#555;">{prob:.1f}% disease prob.</div>
            </div>""", unsafe_allow_html=True)

        # Vote tally
        votes_disease = sum(base_preds)
        votes_healthy = len(base_preds) - votes_disease
        dis_pct = votes_disease / len(base_preds) * 100
        hlt_pct = votes_healthy / len(base_preds) * 100

        st.markdown(f"""
        <div style="margin-top:1rem;">
            <strong style="font-size:0.9rem;">Base Learner Vote Tally</strong>
            <div style="font-size:0.85rem;color:#555;margin:0.3rem 0;">
                🔴 Disease: <strong>{votes_disease}</strong> votes &nbsp;&nbsp;
                🔵 No Disease: <strong>{votes_healthy}</strong> votes
            </div>
            <div class="vote-bar-wrap">
                <div class="vote-disease" style="width:{dis_pct:.1f}%;"></div>
                <div class="vote-healthy" style="width:{hlt_pct:.1f}%;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Stacking info panel
        st.markdown(f"""
        <div class="stacking-info">
            🧩 <strong>Stacking Info</strong> &nbsp;|&nbsp;
            Base Learners: <strong>4</strong> (RF, DT, KNN, AdaBoost) &nbsp;·&nbsp;
            Meta Learner: <strong>Logistic Regression</strong> &nbsp;·&nbsp;
            CV Folds: <strong>5</strong> &nbsp;·&nbsp;
            Meta-features: <strong>4</strong> (one per base learner)
        </div>
        """, unsafe_allow_html=True)

        st.info("⚠️ **Disclaimer**: This tool is for educational purposes only and does not replace professional medical diagnosis.")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#aaa;font-size:0.8rem;'>"
    "Built with Streamlit · Stacking Classifier · Heart Disease Dataset"
    "</p>", unsafe_allow_html=True
)
