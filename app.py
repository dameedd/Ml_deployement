from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "customer_churn_model.joblib"
LOGO_PATH = BASE_DIR / "assets" / "damee_design.jpeg"

logo_img = Image.open(LOGO_PATH) if LOGO_PATH.exists() else "📊"

st.set_page_config(
    page_title="Customer Intelligence | Churn Prediction",
    page_icon=logo_img,
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "customer_churn_model.joblib"

PRESETS = {
    "Custom Input": None,
    "High-Risk New User": {
        "gender": "Female",
        "senior_citizen": 1,
        "partner": "No",
        "dependents": "No",
        "tenure": 2,
        "phone_service": "Yes",
        "multiple_lines": "No",
        "internet_service": "Fiber optic",
        "online_security": "No",
        "online_backup": "No",
        "device_protection": "No",
        "tech_support": "No",
        "streaming_tv": "Yes",
        "streaming_movies": "Yes",
        "contract": "Month-to-month",
        "paperless_billing": "Yes",
        "payment_method": "Electronic check",
        "monthly_charges": 94.5,
        "total_charges": 189.0,
    },
    "Loyal Long-Term VIP": {
        "gender": "Male",
        "senior_citizen": 0,
        "partner": "Yes",
        "dependents": "Yes",
        "tenure": 64,
        "phone_service": "Yes",
        "multiple_lines": "Yes",
        "internet_service": "DSL",
        "online_security": "Yes",
        "online_backup": "Yes",
        "device_protection": "Yes",
        "tech_support": "Yes",
        "streaming_tv": "No",
        "streaming_movies": "No",
        "contract": "Two year",
        "paperless_billing": "No",
        "payment_method": "Credit card (automatic)",
        "monthly_charges": 68.0,
        "total_charges": 4350.0,
    },
}


# =====================================================
# 2. CASCADING DESIGN SYSTEM & CSS FIXES
# =====================================================

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

:root {
    --bg-canvas: #EEF3F8;
    --bg-surface: #FFFFFF;
    --bg-subtle: #F8FAFC;
    --sidebar-bg: #0F2238;
    --sidebar-elev: #193554;
    --sidebar-border: rgba(255, 255, 255, 0.10);
    --text-primary: #0F2238;
    --text-secondary: #475569;
    --text-muted: #64748B;
    --accent-teal: #0D9488;
    --accent-navy: #155E75;
    --accent-amber: #D97706;
    --danger-bg: #FEF2F2;
    --danger-border: #FCA5A5;
    --danger-text: #991B1B;
    --success-bg: #ECFDF5;
    --success-border: #6EE7B7;
    --success-text: #065F46;
    --border-soft: #DCE5EF;
    --shadow-card: 0 6px 20px -6px rgba(15, 34, 56, 0.08);
}

/* Base typography & cascade root */
html, body, .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background: radial-gradient(circle at 12% 0%, #E6F4F1 0%, var(--bg-canvas) 42%, #E8EEF5 100%) !important;
    color: var(--text-primary) !important;
}

/* Layout spacing */
.block-container {
    max-width: 1400px;
    padding: 1.5rem 2.25rem 2.5rem 2.25rem;
}

/* Sidebar cascade */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, var(--sidebar-bg) 0%, #0B192B 100%) !important;
    border-right: 1px solid var(--sidebar-border) !important;
}

section[data-testid="stSidebar"] .stMarkdown,
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stCaption {
    color: #E2E8F0 !important;
}

section[data-testid="stSidebar"] hr {
    border-color: var(--sidebar-border) !important;
    margin: 1rem 0 !important;
}

/* Sidebar radio styled as clean nav pills */
section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 6px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 10px;
    padding: 10px 12px !important;
    margin: 0 !important;
    transition: all 0.18s ease;
    cursor: pointer;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background: rgba(255, 255, 255, 0.06);
    border-color: rgba(94, 234, 212, 0.25);
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"],
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background: var(--sidebar-elev) !important;
    border-left: 3px solid #2DD4BF !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

/* Hero banner */
.hero-card {
    background: linear-gradient(125deg, #0F2238 0%, #154360 58%, #0D9488 145%);
    border-radius: 18px;
    padding: 28px 32px;
    color: #FFFFFF;
    box-shadow: 0 14px 30px -10px rgba(15, 34, 56, 0.28);
    margin-bottom: 1.25rem;
    text-align: center;
}

.hero-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: #5EEAD4;
    font-weight: 600;
    margin-bottom: 8px;
}

.hero-title {
    font-size: clamp(1.65rem, 2.6vw, 2.25rem);
    font-weight: 800;
    letter-spacing: -0.02em;
    line-height: 1.15;
    margin: 0 0 8px 0;
    color: #FFFFFF;
}

.hero-subtitle {
    font-size: 0.98rem;
    color: #CBD5E1;
    margin: 0 auto;
    max-width: none;
    white-space: nowrap;
}

@media (max-width: 992px) {
    .hero-subtitle {
        white-space: normal;
        max-width: 60ch;
    }
}

/* KPI / Info cards */
.kpi-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-soft);
    border-top: 4px solid var(--accent-navy);
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: var(--shadow-card);
    height: 100%;
}

.kpi-card.teal { border-top-color: var(--accent-teal); }
.kpi-card.amber { border-top-color: var(--accent-amber); }

.kpi-label {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-muted);
}

.kpi-value {
    font-size: 1.12rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-top: 6px;
}

/* Form container */
div[data-testid="stForm"] {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-soft) !important;
    border-radius: 18px !important;
    padding: 24px 26px !important;
    box-shadow: var(--shadow-card);
}

/* Section containers inside form */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--bg-subtle) !important;
    border: 1px solid var(--border-soft) !important;
    border-radius: 14px !important;
    padding: 6px 8px;
}

/* Labels & inputs cascade */
[data-testid="stWidgetLabel"] p {
    color: #1E293B !important;
    font-weight: 600 !important;
    font-size: 13px !important;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 10px !important;
    min-height: 42px;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}

div[data-baseweb="select"] > div:focus-within,
div[data-baseweb="input"] > div:focus-within {
    border-color: var(--accent-teal) !important;
    box-shadow: 0 0 0 3px rgba(13, 148, 136, 0.16) !important;
}

div[data-baseweb="select"] span,
div[data-baseweb="input"] input {
    color: var(--text-primary) !important;
}

/* Fix dropdown popover contrast regardless of host theme */
div[data-baseweb="popover"] ul[role="listbox"] {
    background-color: #FFFFFF !important;
    color: var(--text-primary) !important;
}

div[data-baseweb="popover"] li[role="option"]:hover {
    background-color: #F0FDFA !important;
    color: #0F766E !important;
}

/* Submit button */
.stFormSubmitButton > button {
    background: linear-gradient(90deg, #0F766E 0%, #155E75 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 12px !important;
    height: 50px;
    font-weight: 700 !important;
    font-size: 15px !important;
    letter-spacing: 0.02em;
    box-shadow: 0 8px 18px -6px rgba(15, 118, 110, 0.45);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}

.stFormSubmitButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 12px 22px -6px rgba(15, 118, 110, 0.55);
}

/* Metric cards */
[data-testid="stMetric"] {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-soft) !important;
    border-radius: 14px !important;
    padding: 16px 20px !important;
    box-shadow: var(--shadow-card);
}

[data-testid="stMetricLabel"] {
    color: var(--text-muted) !important;
    font-weight: 600 !important;
}

[data-testid="stMetricValue"] {
    font-family: 'JetBrains Mono', monospace;
    color: var(--text-primary) !important;
    font-weight: 700 !important;
}

/* Custom probability meter */
.meter-track {
    position: relative;
    width: 100%;
    height: 16px;
    border-radius: 999px;
    background: linear-gradient(90deg, #10B981 0%, #F59E0B 55%, #EF4444 100%);
    overflow: visible;
    margin: 10px 0 14px 0;
}

.meter-marker {
    position: absolute;
    top: -5px;
    width: 4px;
    height: 26px;
    background: #0F2238;
    border: 2px solid #FFFFFF;
    border-radius: 2px;
    transform: translateX(-50%);
}

/* Decision banners */
.decision-banner {
    border-radius: 14px;
    padding: 18px 20px;
    border: 1px solid;
}

.decision-high {
    background: var(--danger-bg);
    border-color: var(--danger-border);
    color: var(--danger-text);
}

.decision-low {
    background: var(--success-bg);
    border-color: var(--success-border);
    color: var(--success-text);
}

/* Expanders & dataframe */
[data-testid="stExpander"],
[data-testid="stDataFrame"] {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-soft) !important;
    border-radius: 12px !important;
}

/* Clean chrome */
#MainMenu, footer, header[data-testid="stHeader"] {
    visibility: hidden;
}

@media (max-width: 768px) {
    .block-container {
        padding: 1rem 0.9rem 2rem 0.9rem;
    }
    .hero-card {
        padding: 20px;
    }
}
</style>
""",
    unsafe_allow_html=True,
)


# =====================================================
# 3. LOAD MACHINE LEARNING MODEL
# =====================================================

@st.cache_resource
def load_model():
    artifact = joblib.load(MODEL_PATH)
    return (
        artifact["model"],
        artifact["threshold"],
        artifact["model_name"],
        artifact["feature_names"],
    )


try:
    model, threshold, model_name, feature_names = load_model()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


# =====================================================
# 4. SIDEBAR & NAVIGATION STATE
# =====================================================

with st.sidebar:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=72)
    st.markdown(
        """
        <div style="padding: 4px 0 12px 0;">
            <div style="font-size: 20px; font-weight: 800; color: #FFFFFF; line-height: 1.15;">
                CUSTOMER <span style="color:#2DD4BF;">INTELLIGENCE</span>
            </div>
            <div style="font-size: 10px; letter-spacing: 0.16em; color: #94A3B8; margin-top: 6px;">
                PREDICTIVE ANALYTICS SUITE
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    page = st.radio(
        "Navigation",
        ["Prediction Dashboard", "Model Information"],
        label_visibility="collapsed",
    )

    st.divider()

    st.caption("QUICK SAMPLE PROFILES")
    preset_choice = st.selectbox(
        "Load Preset",
        list(PRESETS.keys()),
        label_visibility="collapsed",
    )

    st.divider()

    st.caption("MODEL CONFIGURATION")
    st.markdown(
        f"""
        <div style="
            background:#193554;
            border:1px solid rgba(255,255,255,0.10);
            border-radius:10px;
            padding:12px;
            color:#FFFFFF;
            font-size:13.5px;
            font-weight:600;
            margin-bottom:12px;">
            🤖 {model_name}
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.metric("Decision Threshold", f"{threshold:.2%}")

    st.divider()
    st.caption("Customer Retention Analytics · v1.1")


# Helper for preset defaults
preset_vals = PRESETS.get(preset_choice) or {}


def p_get(key, default):
    return preset_vals.get(key, default)


# =====================================================
# 5. HERO HEADER & KPI STRIP
# =====================================================

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-eyebrow">Analytics / Customer Retention</div>
        <h1 class="hero-title">Customer Churn Prediction</h1>
        <p class="hero-subtitle">
            Score individual accounts, benchmark risk against your model's decision threshold,
            and surface targeted retention actions before churn happens.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3 = st.columns(3, gap="medium")
with k1:
    st.markdown(
        """
        <div class="kpi-card">
            <div class="kpi-label">Application</div>
            <div class="kpi-value">Churn Risk Scoring</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""
        <div class="kpi-card teal">
            <div class="kpi-label">Active Estimator</div>
            <div class="kpi-value">{model_name}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class="kpi-card amber">
            <div class="kpi-label">Cutoff Threshold</div>
            <div class="kpi-value">{threshold:.2%} Probability</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")


# =====================================================
# 6. SECONDARY VIEW: MODEL INFORMATION
# =====================================================

if page == "Model Information":
    st.subheader("Model Metadata & Feature Contract")
    c1, c2, c3 = st.columns(3)
    c1.metric("Algorithm", model_name)
    c2.metric("Threshold", f"{threshold:.4f}")
    c3.metric("Expected Features", len(feature_names))

    st.dataframe(
        pd.DataFrame({"feature_index": range(1, len(feature_names) + 1), "feature_name": feature_names}),
        hide_index=True,
        use_container_width=True,
    )
    st.stop()


# =====================================================
# 7. CUSTOMER ASSESSMENT FORM
# =====================================================

st.subheader("Customer Assessment")
st.caption("Configure demographics, subscribed services, and billing details—or pick a preset in the sidebar.")

with st.form("customer_input_form"):
    st.markdown("#### 01 · Demographics & Tenure")
    with st.container(border=True):
        c1, c2, c3 = st.columns(3, gap="large")
        with c1:
            gender = st.selectbox("Gender", ["Female", "Male"], index=["Female", "Male"].index(p_get("gender", "Female")))
            senior_citizen = st.selectbox(
                "Senior Citizen",
                [0, 1],
                index=[0, 1].index(p_get("senior_citizen", 0)),
                format_func=lambda x: "Yes" if x == 1 else "No",
            )
        with c2:
            partner = st.selectbox("Partner", ["Yes", "No"], index=["Yes", "No"].index(p_get("partner", "Yes")))
            dependents = st.selectbox("Dependents", ["Yes", "No"], index=["Yes", "No"].index(p_get("dependents", "No")))
        with c3:
            tenure = st.number_input("Tenure (Months)", min_value=0, max_value=72, value=int(p_get("tenure", 12)))

    st.write("")
    st.markdown("#### 02 · Subscribed Services")
    with st.container(border=True):
        c1, c2, c3 = st.columns(3, gap="large")
        with c1:
            phone_service = st.selectbox("Phone Service", ["Yes", "No"], index=["Yes", "No"].index(p_get("phone_service", "Yes")))
            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["No", "Yes", "No phone service"],
                index=["No", "Yes", "No phone service"].index(p_get("multiple_lines", "No")),
            )
            internet_service = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"],
                index=["DSL", "Fiber optic", "No"].index(p_get("internet_service", "Fiber optic")),
            )
        with c2:
            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"],
                index=["Yes", "No", "No internet service"].index(p_get("online_security", "No")),
            )
            online_backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"],
                index=["Yes", "No", "No internet service"].index(p_get("online_backup", "No")),
            )
            device_protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"],
                index=["Yes", "No", "No internet service"].index(p_get("device_protection", "No")),
            )
        with c3:
            tech_support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"],
                index=["Yes", "No", "No internet service"].index(p_get("tech_support", "No")),
            )
            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"],
                index=["Yes", "No", "No internet service"].index(p_get("streaming_tv", "No")),
            )
            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"],
                index=["Yes", "No", "No internet service"].index(p_get("streaming_movies", "No")),
            )

    st.write("")
    st.markdown("#### 03 · Contract & Billing")
    with st.container(border=True):
        c1, c2, c3 = st.columns(3, gap="large")
        with c1:
            contract = st.selectbox(
                "Contract Type",
                ["Month-to-month", "One year", "Two year"],
                index=["Month-to-month", "One year", "Two year"].index(p_get("contract", "Month-to-month")),
            )
            paperless_billing = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"],
                index=["Yes", "No"].index(p_get("paperless_billing", "Yes")),
            )
        with c2:
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
                index=[
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ].index(p_get("payment_method", "Electronic check")),
            )
        with c3:
            monthly_charges = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                value=float(p_get("monthly_charges", 70.0)),
                step=1.0,
            )
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                value=float(p_get("total_charges", 840.0)),
                step=10.0,
            )

    st.write("")
    submitted = st.form_submit_button(
        "🔍  Analyze Customer & Predict Churn",
        type="primary",
        use_container_width=True,
    )


# =====================================================
# 8. PREDICTION PROCESS
# =====================================================

if submitted:
    customer_data = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": "No phone service" if phone_service == "No" else multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": "No internet service" if internet_service == "No" else online_security,
        "OnlineBackup": "No internet service" if internet_service == "No" else online_backup,
        "DeviceProtection": "No internet service" if internet_service == "No" else device_protection,
        "TechSupport": "No internet service" if internet_service == "No" else tech_support,
        "StreamingTV": "No internet service" if internet_service == "No" else streaming_tv,
        "StreamingMovies": "No internet service" if internet_service == "No" else streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }

    try:
        customer_df = pd.DataFrame([customer_data], columns=feature_names)
        churn_probability = float(model.predict_proba(customer_df)[0][1])
        prediction = int(churn_probability >= threshold)

        st.session_state["prediction_result"] = {
            "probability": churn_probability,
            "prediction": prediction,
            "customer_data": customer_df,
            "customer_values": customer_data,
        }
    except Exception as e:
        st.error(f"Prediction failed: {e}")


# =====================================================
# 9. PREDICTION RESULTS (SNAPSHOT-SAFE)
# =====================================================

if "prediction_result" in st.session_state:
    result = st.session_state["prediction_result"]
    probability = result["probability"]
    prediction = result["prediction"]
    vals = result["customer_values"]

    st.divider()
    st.subheader("Prediction Analysis")

    m1, m2, m3 = st.columns(3, gap="medium")
    m1.metric("Churn Probability", f"{probability:.2%}")
    m2.metric("Decision Threshold", f"{threshold:.2%}")
    m3.metric("Classification", "CHURN" if prediction == 1 else "NOT CHURN")

    st.write("")
    left, right = st.columns([1.85, 1.15], gap="large")

    with left:
        st.markdown("#### Risk Spectrum")
        pct_pos = max(0.0, min(100.0, probability * 100.0))
        thresh_pos = max(0.0, min(100.0, threshold * 100.0))
        st.markdown(
            f"""
            <div class="meter-track" title="Threshold at {thresh_pos:.1f}%">
                <div class="meter-marker" style="left:{pct_pos:.2f}%;"></div>
            </div>
            <div style="display:flex; justify-content:space-between; font-size:12px; color:#475569;">
                <span>Low Risk (0%)</span>
                <span>Threshold: <strong>{threshold:.1%}</strong></span>
                <span>High Risk (100%)</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        if prediction == 1:
            st.markdown(
                """
                <div class="decision-banner decision-high">
                    <div style="font-weight:800; font-size:15px;">⚠️ HIGH CHURN RISK</div>
                    <div style="font-size:13px; margin-top:4px;">Probability meets or exceeds threshold.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="decision-banner decision-low">
                    <div style="font-weight:800; font-size:15px;">✅ LOW CHURN RISK</div>
                    <div style="font-size:13px; margin-top:4px;">Account is within safe retention bounds.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    st.markdown("#### Retention Recommendations")

    if prediction == 1:
        recs = []
        if vals["Contract"] == "Month-to-month":
            recs.append("Offer a 1-year or 2-year contract incentive with a modest bill credit.")
        if vals["tenure"] <= 12:
            recs.append("Schedule an early-lifecycle check-in and guided onboarding call.")
        if vals["MonthlyCharges"] >= 80:
            recs.append("Audit add-ons and propose a right-sized bundle to lower monthly spend.")
        if vals["TechSupport"] == "No" and vals["InternetService"] != "No":
            recs.append("Provide a complimentary trial of Tech Support to reduce friction.")
        if not recs:
            recs.append("Reach out proactively to review recent billing or support tickets.")

        for idx, rec in enumerate(recs, 1):
            st.info(f"**Action {idx}:** {rec}")
    else:
        st.success("Maintain regular check-ins, service reliability, and loyalty perks.")

    with st.expander("View Technical Prediction Details"):
        st.write("**Selected Model:**", model_name)
        st.write("**Decision Threshold:**", f"{threshold:.6f}")
        st.write("**Churn Probability:**", f"{probability:.6f}")
        st.write("**Prediction:**", "Churn" if prediction == 1 else "Not Churn")
        st.dataframe(result["customer_data"], use_container_width=True, hide_index=True)

    st.caption("Predictions are probabilistic estimates and do not guarantee customer behavior.")


# =====================================================
# 10. FOOTER
# =====================================================

st.divider()
st.markdown(
    """
    <div style="text-align:center; padding:10px; color:#64748B; font-size:11px; letter-spacing:0.12em;">
        CUSTOMER INTELLIGENCE PLATFORM · MACHINE LEARNING ANALYTICS · RETENTION SUITE
    </div>
    """,
    unsafe_allow_html=True,
)
