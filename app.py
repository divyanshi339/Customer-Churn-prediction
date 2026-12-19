
import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

# ---------------- CONFIG ----------------

st.set_page_config(
    page_title="ChurnIQ | Customer Analytics",
    page_icon="📊",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0B1120;
    color: #F1F5F9;
}

.block-container {
    padding-top: 2rem;
    max-width: 1250px;
}

[data-testid="stSidebar"] {
    background: #111B2E;
}

.hero {
    background: linear-gradient(120deg,#172554,#312E81,#1E3A8A);
    padding: 30px;
    border-radius: 18px;
    border: 1px solid #334B85;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 36px;
    font-weight: 800;
}

.hero p {
    color: #CBD5E1;
    font-size: 15px;
}

.metric-card {
    background: #151F32;
    border: 1px solid #263751;
    padding: 22px;
    border-radius: 15px;
    min-height: 115px;
}

.metric-label {
    color: #94A3B8;
    font-size: 13px;
}

.metric-value {
    color: #F8FAFC;
    font-size: 25px;
    font-weight: 700;
    margin-top: 8px;
}

.section-card {
    background: #151F32;
    border: 1px solid #263751;
    padding: 25px;
    border-radius: 17px;
}

.stButton button {
    background: linear-gradient(90deg,#2563EB,#7C3AED);
    color: white;
    border: none;
    border-radius: 10px;
    height: 48px;
    font-weight: 700;
    width: 100%;
}

.stButton button:hover {
    border: 1px solid #93C5FD;
    color: white;
}

h1, h2, h3 {
    color: #F8FAFC !important;
}

label, p {
    color: #CBD5E1;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_artifacts():
    model = joblib.load("best_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

try:
    model, scaler = load_artifacts()
except Exception as e:
    st.error(f"Unable to load model or scaler: {e}")
    st.stop()

# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>📊 ChurnIQ</h1>
    <p>Customer Retention Intelligence Platform</p>
    <p>Predict customer churn. Understand customer risk. Make smarter decisions.</p>
</div>
""", unsafe_allow_html=True)

# ---------------- TOP METRICS ----------------

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">ML ALGORITHM</div>
        <div class="metric-value">Logistic Regression</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">MODEL ACCURACY</div>
        <div class="metric-value">88.5%</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">PREDICTION TYPE</div>
        <div class="metric-value">Binary Classification</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")
st.write("")

# ---------------- INPUT SECTION ----------------

left, right = st.columns([1, 1.15], gap="large")

with left:
    st.markdown("### 👤 Customer Information")
    st.caption("Enter customer details to analyze churn risk.")

    with st.container(border=True):
        age = st.number_input(
            "Customer Age",
            min_value=18,
            max_value=100,
            value=30
        )

        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=100,
            value=12
        )

        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            max_value=10000.0,
            value=50.0,
            step=5.0
        )

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        predict = st.button(
            "✨ Analyze Customer",
            use_container_width=True
        )

# ---------------- PREDICTION ----------------

with right:
    st.markdown("### 🎯 Churn Analysis")

    if predict:

        # IMPORTANT:
        # This preprocessing must match your training notebook.
        gender_value = 1 if gender == "Male" else 0

        input_data = pd.DataFrame(
            [[age, tenure, monthly_charges, gender_value]],
            columns=["Age", "Tenure", "MonthlyCharges", "Gender"]
        )

        try:
            # Verify feature order
            if hasattr(scaler, "feature_names_in_"):
                input_data = input_data[
                    list(scaler.feature_names_in_)
                ]

            scaled_data = scaler.transform(input_data)

            prediction = model.predict(scaled_data)[0]
            probability = model.predict_proba(scaled_data)[0][1]

            churn_percent = probability * 100

            # Gauge chart
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=churn_percent,
                number={
                    "suffix": "%",
                    "font": {"size": 35, "color": "white"}
                },
                title={
                    "text": "Churn Probability",
                    "font": {"color": "#CBD5E1", "size": 17}
                },
                gauge={
                    "axis": {
                        "range": [0, 100],
                        "tickcolor": "white"
                    },
                    "bar": {"color": "#818CF8"},
                    "bgcolor": "#151F32",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, 40], "color": "#14532D"},
                        {"range": [40, 70], "color": "#854D0E"},
                        {"range": [70, 100], "color": "#7F1D1D"}
                    ]
                }
            ))

            fig.update_layout(
                paper_bgcolor="#151F32",
                font_color="white",
                height=300,
                margin=dict(l=25, r=25, t=50, b=15)
            )

            st.plotly_chart(fig, use_container_width=True)

            if prediction == 1:
                st.error("⚠️ Customer Predicted to Churn")
                st.markdown(
                    "This customer is classified as likely to leave."
                )
                st.warning(
                    "Suggested action: Consider personalized "
                    "retention offers and customer engagement."
                )
            else:
                st.success("✅ Customer Predicted to Stay")
                st.markdown(
                    "This customer is classified as likely to stay."
                )
                st.info(
                    "Suggested action: Continue regular customer "
                    "engagement and satisfaction monitoring."
                )

            st.caption(
                "Probability is the model's estimated churn probability, "
                "not a guarantee of customer behavior."
            )

        except Exception as e:
            st.error(f"Prediction failed: {e}")

    else:
        st.markdown("""
        <div class="section-card">
            <h3>Welcome to ChurnIQ 👋</h3>
            <p>Enter customer information on the left.</p>
            <br>
            <p>Click <b>Analyze Customer</b> to generate:</p>
            <ul>
                <li>Churn probability</li>
                <li>Customer risk prediction</li>
                <li>Retention recommendation</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

# ---------------- FOOTER ----------------

st.write("")
st.divider()

st.markdown(
    "<center style='color:#64748B'>"
    "ChurnIQ | Built with Python, Scikit-learn & Streamlit"
    "</center>",
    unsafe_allow_html=True
)
