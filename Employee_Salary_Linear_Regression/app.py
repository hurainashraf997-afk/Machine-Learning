import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

st.set_page_config(
    page_title="Salary Insights | Employee Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- VISUAL THEME ----------
st.markdown("""
<style>
:root {
    --ink: #172033;
    --muted: #64748b;
    --green: #087f5b;
    --green-dark: #066247;
    --mint: #e8f7f1;
    --line: #e2e8f0;
    --surface: #ffffff;
    --soft: #f6f9fc;
}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background: #ffffff !important;
    color: var(--ink) !important;
}
[data-testid="stHeader"] { background: rgba(255,255,255,.92) !important; }
[data-testid="stSidebar"], [data-testid="stSidebar"] > div {
    background: #f4f8f6 !important;
    border-right: 1px solid #dce9e3;
}
.block-container {
    max-width: 1480px;
    padding: 2.2rem 3rem 3rem 3rem;
}
h1, h2, h3, h4, p, label, li, span, div {
    color: var(--ink);
}
h1 { font-size: 2.35rem !important; font-weight: 800 !important; letter-spacing: -.7px; }
h2 { font-size: 1.55rem !important; font-weight: 750 !important; }
h3 { font-size: 1.15rem !important; font-weight: 700 !important; }
p, label, .stMarkdown { line-height: 1.55; }
.hero {
    background: linear-gradient(115deg, #e9f7f1 0%, #f4f8ff 58%, #ffffff 100%);
    border: 1px solid #dcebe4;
    border-radius: 24px;
    padding: 2.35rem 2.6rem;
    margin: .4rem 0 2rem 0;
    box-shadow: 0 12px 35px rgba(15, 55, 42, .06);
}
.hero-kicker {
    color: #087f5b !important;
    text-transform: uppercase;
    letter-spacing: 2px;
    font-size: .78rem;
    font-weight: 800;
    margin-bottom: .6rem;
}
.hero-title {
    color: #14251f !important;
    font-size: 2.45rem;
    font-weight: 850;
    line-height: 1.12;
    margin: 0;
}
.hero-sub {
    color: #52645d !important;
    font-size: 1.05rem;
    margin-top: .85rem;
    max-width: 760px;
}
.section-intro {
    color: #64748b !important;
    font-size: .98rem;
    margin-top: -.45rem;
    margin-bottom: 1.25rem;
}
.panel {
    background: #ffffff;
    border: 1px solid #e3eaf0;
    border-radius: 18px;
    padding: 1.35rem 1.45rem;
    box-shadow: 0 7px 22px rgba(15, 23, 42, .045);
}
.panel-soft {
    background: #f5faf7;
    border: 1px solid #dcebe3;
    border-radius: 18px;
    padding: 1.35rem 1.45rem;
}
div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e1e9e5;
    border-radius: 16px;
    padding: 1.25rem 1.35rem;
    min-height: 125px;
    box-shadow: 0 6px 18px rgba(15, 23, 42, .04);
}
[data-testid="stMetricLabel"] { color: #64748b !important; font-size: .9rem !important; font-weight: 650 !important; }
[data-testid="stMetricValue"] { color: #14251f !important; font-size: 1.8rem !important; font-weight: 800 !important; }
[data-testid="stMetricDelta"] { font-size: .8rem !important; }
.stButton button, .stDownloadButton button {
    border-radius: 11px;
    min-height: 3rem;
    font-weight: 700;
    border: 1px solid #087f5b;
}
.stButton button[kind="primary"] {
    background: #087f5b;
    color: #ffffff !important;
}
.stButton button[kind="primary"]:hover {
    background: #066247;
    border-color: #066247;
}
.stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"] {
    border-radius: 10px;
}
[data-testid="stDataFrame"] {
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    overflow: hidden;
}
hr { border-color: #e6edf0 !important; }
[data-testid="stSidebar"] .stRadio label { font-weight: 650; }
.small-note { color: #64748b !important; font-size: .85rem; }
@media (max-width: 900px) {
    .block-container { padding: 1.2rem 1rem 2rem 1rem; }
    .hero { padding: 1.5rem; }
    .hero-title { font-size: 1.8rem; }
    h1 { font-size: 1.8rem !important; }
}
</style>
""", unsafe_allow_html=True)

# ---------- DATA + MODEL ----------
DATA_FILE = "Employee_Salaries.csv"
MODEL_FILE = "salary_model.joblib"

if not os.path.exists(DATA_FILE):
    st.error("Employee_Salaries.csv was not found. Keep it in the same folder as app.py.")
    st.stop()

if not os.path.exists(MODEL_FILE):
    st.warning("Saved model not found. Run `py train_model.py` in the terminal.")
    st.stop()

@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE)

df = load_data()
model = joblib.load(MODEL_FILE)

# ---------- SIDEBAR ----------
with st.sidebar:
    st.markdown("## 📊 Salary Insights")
    st.caption("EMPLOYEE ANALYTICS")
    st.divider()
    page = st.radio(
        "WORKSPACE",
        ["Salary Prediction", "Dataset Explorer", "Model Performance"],
        label_visibility="visible"
    )
    st.divider()
    st.markdown("**PROJECT DETAILS**")
    st.caption("Model · Linear Regression")
    st.caption("Input · Years of Experience")
    st.caption("Target · Salary")
    st.caption(f"Records · {len(df)} employees")
    st.divider()
    st.caption("Built with Python · Pandas · Scikit-learn · Streamlit")

# ---------- HEADER ----------
st.markdown("""
<div class="hero">
  <div class="hero-kicker">EMPLOYEE ANALYTICS / MACHINE LEARNING</div>
  <div class="hero-title">Salary Insights Dashboard</div>
  <div class="hero-sub">Explore employee salary patterns, estimate salaries with a trained Linear Regression model, and review model performance — all in one clean workspace.</div>
</div>
""", unsafe_allow_html=True)

# Common model evaluation
X = df[["YearsExperience"]]
y = df["Salary"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

# ---------- SALARY PREDICTION ----------
if page == "Salary Prediction":
    st.markdown("# Salary Prediction")
    st.markdown('<div class="section-intro">Enter an experience level and let the trained model estimate a salary.</div>', unsafe_allow_html=True)

    top1, top2, top3 = st.columns(3)
    top1.metric("Employees in dataset", f"{len(df):,}", "Dataset size")
    top2.metric("Average experience", f"{df['YearsExperience'].mean():.1f} yrs", "Across all records")
    top3.metric("Average salary", f"${df['Salary'].mean():,.0f}", "Dataset average")

    st.write("")
    input_col, result_col = st.columns([1, 1.35], gap="large")
    with input_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("### 🎯 Make a prediction")
        st.write("Adjust the experience value below.")
        experience = st.number_input(
            "Years of experience",
            min_value=0.0,
            max_value=50.0,
            value=3.0,
            step=0.5
        )
        predict_clicked = st.button("Calculate estimated salary  →", type="primary", use_container_width=True)
        st.markdown('<p class="small-note">The model uses one input feature: years of experience.</p>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with result_col:
        st.markdown('<div class="panel-soft">', unsafe_allow_html=True)
        st.markdown("### 📈 Prediction result")
        if predict_clicked:
            estimate = float(model.predict(pd.DataFrame({"YearsExperience": [experience]}))[0])
            st.markdown(f'<div style="font-size:.9rem;color:#52645d;font-weight:650">ESTIMATED SALARY</div><div style="font-size:2.8rem;line-height:1.25;font-weight:850;color:#087f5b;margin:.25rem 0">${estimate:,.2f}</div>', unsafe_allow_html=True)
            st.success(f"Estimated from {experience:g} years of experience.")
        else:
            st.markdown('<div style="font-size:2.55rem;line-height:1.3;font-weight:850;color:#087f5b;margin:.4rem 0">Ready to predict</div>', unsafe_allow_html=True)
            st.write("Your estimated salary will appear here after you select the button.")
        st.caption("Educational estimate only — not a guaranteed or market-verified salary.")
        st.markdown('</div>', unsafe_allow_html=True)

    st.write("")
    st.markdown("### Experience and salary relationship")
    st.markdown('<div class="section-intro">Each point represents an employee record. The trendline shows the overall linear relationship.</div>', unsafe_allow_html=True)
    fig = px.scatter(
        df, x="YearsExperience", y="Salary", trendline="ols",
        title="Salary generally rises with experience",
        labels={"YearsExperience": "Years of Experience", "Salary": "Salary ($)"},
        color_discrete_sequence=["#087f5b"]
    )
    fig.update_traces(marker=dict(size=12, opacity=.82, line=dict(width=1, color="#ffffff")))
    fig.update_layout(
        template="plotly_white", height=470,
        font=dict(family="Arial", color="#172033", size=13),
        title=dict(x=.03, font=dict(size=19)),
        paper_bgcolor="#ffffff", plot_bgcolor="#fbfdfc",
        margin=dict(l=35, r=35, t=75, b=45),
        xaxis=dict(showgrid=True, gridcolor="#edf2ef"),
        yaxis=dict(showgrid=True, gridcolor="#edf2ef")
    )
    st.plotly_chart(fig, use_container_width=True)

# ---------- DATASET EXPLORER ----------
elif page == "Dataset Explorer":
    st.markdown("# Dataset Explorer")
    st.markdown('<div class="section-intro">A closer look at the employee records used to train the model.</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Total records", f"{len(df):,}")
    c2.metric("Experience range", f"{df['YearsExperience'].min():.1f}–{df['YearsExperience'].max():.1f} yrs")
    c3.metric("Average salary", f"${df['Salary'].mean():,.0f}")

    st.write("")
    left, right = st.columns([1.25, .75], gap="large")
    with left:
        st.markdown("### Employee records")
        st.dataframe(df, use_container_width=True, height=430)
        st.download_button(
            "⬇ Download dataset (CSV)",
            df.to_csv(index=False).encode("utf-8"),
            "Employee_Salaries.csv",
            "text/csv",
            use_container_width=True
        )
    with right:
        st.markdown("### Dataset summary")
        summary = df.describe().T.round(2)
        st.dataframe(summary, use_container_width=True, height=330)
        st.markdown('<div class="panel-soft"><b>What the columns mean</b><p><b>YearsExperience</b> — employee experience in years.</p><p><b>Salary</b> — salary value used as the prediction target.</p></div>', unsafe_allow_html=True)

    st.write("")
    st.markdown("### Salary distribution")
    hist = px.histogram(
        df, x="Salary", nbins=12,
        title="How salary values are distributed",
        color_discrete_sequence=["#0d9470"]
    )
    hist.update_layout(
        template="plotly_white", height=390,
        font=dict(color="#172033"), paper_bgcolor="#ffffff",
        plot_bgcolor="#fbfdfc", margin=dict(l=30, r=30, t=70, b=40),
        xaxis=dict(showgrid=False), yaxis=dict(showgrid=True, gridcolor="#edf2ef")
    )
    st.plotly_chart(hist, use_container_width=True)

# ---------- MODEL PERFORMANCE ----------
else:
    st.markdown("# Model Performance")
    st.markdown('<div class="section-intro">Evaluation results on the held-out test portion of the dataset.</div>', unsafe_allow_html=True)

    a, b, c = st.columns(3)
    a.metric("R² score", f"{r2:.3f}", "Closer to 1 is better")
    b.metric("Mean Absolute Error", f"${mae:,.0f}", "Lower is better")
    c.metric("Root Mean Squared Error", f"${rmse:,.0f}", "Lower is better")

    st.write("")
    left, right = st.columns([1.2, .8], gap="large")
    with left:
        compare = pd.DataFrame({
            "Actual Salary": y_test.values,
            "Predicted Salary": y_pred
        })
        fig = px.scatter(
            compare, x="Actual Salary", y="Predicted Salary",
            title="Actual vs Predicted Salary",
            color_discrete_sequence=["#087f5b"]
        )
        lo = float(min(compare.min()))
        hi = float(max(compare.max()))
        fig.add_shape(
            type="line", x0=lo, y0=lo, x1=hi, y1=hi,
            line=dict(dash="dash", color="#e09f3e", width=2)
        )
        fig.update_traces(marker=dict(size=13, line=dict(width=1, color="#ffffff")))
        fig.update_layout(
            template="plotly_white", height=440,
            font=dict(color="#172033"), paper_bgcolor="#ffffff",
            plot_bgcolor="#fbfdfc", margin=dict(l=35, r=25, t=70, b=40),
            xaxis=dict(showgrid=True, gridcolor="#edf2ef"),
            yaxis=dict(showgrid=True, gridcolor="#edf2ef")
        )
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown('<div class="panel-soft"><h3>How to read these metrics</h3><p><b>R² score</b><br>Shows how much of the salary variation is explained by the model.</p><p><b>MAE</b><br>Average absolute difference between actual and predicted salary.</p><p><b>RMSE</b><br>Prediction error metric that gives larger errors extra weight.</p></div>', unsafe_allow_html=True)
        st.write("")
        st.markdown("### Test sample")
        st.dataframe(compare.round(2), use_container_width=True, height=245)

    st.caption("The model is trained using an 80/20 train-test split with random_state=42. This is a small educational sample, not a representative salary survey.")

st.divider()
st.markdown(
    '<div style="text-align:center;color:#7b8794;font-size:.82rem;padding:.5rem 0 1rem 0">SALARY INSIGHTS DASHBOARD · EDUCATIONAL MACHINE LEARNING PROJECT</div>',
    unsafe_allow_html=True
)
