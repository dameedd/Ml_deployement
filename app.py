
import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Customer Intelligence | Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "customer_churn_model.joblib"


# ============================================================
# 2. PROFESSIONAL UI THEME
# ============================================================

st.markdown("""
<style>

/* ---------- GLOBAL THEME ---------- */

.stApp {
    background-color: #F3F6FA;
    color: #172B45;
}

.block-container {
    max-width: 1500px;
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    padding-left: 2.5rem;
    padding-right: 2.5rem;
}

/* ---------- SIDEBAR ---------- */

[data-testid="stSidebar"] {
    background-color: #12263F;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label {
    color: #E5EDF5;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] hr {
    border-color: #40546B;
}

/* ---------- HEADINGS ---------- */

h1 {
    color: #12263F !important;
    font-size: 32px !important;
    font-weight: 750 !important;
}

h2 {
    color: #183B56 !important;
    font-size: 23px !important;
    font-weight: 700 !important;
}

h3 {
    color: #176B87 !important;
    font-size: 17px !important;
    font-weight: 700 !important;
}

/* ---------- TEXT ---------- */

p {
    color: #475569;
}

/* ---------- INPUTS ---------- */

div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border: 1px solid #D8E1EB !important;
    border-radius: 8px !important;
    min-height: 42px;
}

div[data-baseweb="input"] > div {
    background-color: #FFFFFF !important;
    border: 1px solid #D8E1EB !important;
    border-radius: 8px !important;
    min-height: 42px;
}

div[data-baseweb="select"] span,
div[data-baseweb="input"] input {
    color: #172B45 !important;
}

[data-testid="stWidgetLabel"] p {
    color: #34445A !important;
    font-size: 13px !important;
    font-weight: 600 !important;
}

/* ---------- FORM CONTAINERS ---------- */

[data-testid="stForm"] {
    background-color: #FFFFFF;
    border: 1px solid #E1E8F0;
    border-radius: 14px;
    padding: 22px;
}

/* ---------- METRIC CARDS ---------- */

[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E1E8F0;
    border-radius: 12px;
    padding: 18px;
}

[data-testid="stMetricLabel"] {
    color: #64748B !important;
}

[data-testid="stMetricValue"] {
    color: #12263F !important;
    font-weight: 750 !important;
}

/* ---------- BUTTONS ---------- */

.stFormSubmitButton button {
    background-color: #176B87 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9px !important;
    min-height: 48px;
    font-weight: 700 !important;
    font-size: 15px !important;
}

.stFormSubmitButton button:hover {
    background-color: #10536C !important;
    color: #FFFFFF !important;
}

/* ---------- PROGRESS ---------- */

.stProgress > div > div > div {
    background-color: #159B8B !important;
}

/* ---------- EXPANDERS ---------- */

[data-testid="stExpander"] {
    background-color: #FFFFFF;
    border: 1px solid #E1E8F0;
    border-radius: 10px;
}

/* ---------- DIVIDERS ---------- */

hr {
    border-color: #E1E8F0;
}

/* ---------- FOOTER ---------- */

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}

/* ---------- MOBILE RESPONSIVENESS ---------- */

@media (max-width: 768px) {

    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
        padding-top: 1rem;
    }

    h1 {
        font-size: 25px !important;
    }

    h2 {
        font-size: 20px !important;
    }

    [data-testid="stForm"] {
        padding: 12px;
    }
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. LOAD TRAINED MACHINE LEARNING MODEL
# ============================================================

@st.cache_resource
def load_model():

    artifact = joblib.load(MODEL_PATH)

    return (
        artifact["model"],
        artifact["threshold"],
        artifact["model_name"],
        artifact["feature_names"]
    )


try:

    model, threshold, model_name, feature_names = load_model()

except Exception as e:

    st.error(f"Unable to load trained model: {e}")
    st.stop()


# ============================================================
# 4. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("""
    <div style="padding: 8px 0 18px 0;">

        <div style="font-size:32px; margin-bottom:8px;">
            📊
        </div>

        <div style="
            font-size:19px;
            font-weight:800;
            color:#FFFFFF;">
            CUSTOMER
            <span style="color:#55D6C2;">
                INTELLIGENCE
            </span>
        </div>

        <div style="
            font-size:10px;
            letter-spacing:2px;
            color:#B7C8D9;
            margin-top:7px;">
            PREDICTIVE ANALYTICS PLATFORM
        </div>

    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### NAVIGATION")

    st.markdown("""
    <div style="
        background:#1D3B57;
        padding:12px;
        border-radius:8px;
        border-left:4px solid #55D6C2;
        color:#FFFFFF;
        font-weight:600;">
        ▣ &nbsp; Prediction Dashboard
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="padding:12px 8px; color:#D7E1EC;">
        ◉ &nbsp; Customer Assessment
    </div>

    <div style="padding:12px 8px; color:#D7E1EC;">
        ◈ &nbsp; Model Information
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### MODEL CONFIGURATION")

    st.caption("Selected Machine Learning Model")

    st.info(model_name)

    st.metric(
        "Decision Threshold",
        f"{threshold:.2%}"
    )

    st.divider()

    st.markdown("""
    <div style="
        font-size:11px;
        color:#B7C8D9;
        line-height:1.8;">
        CUSTOMER RETENTION ANALYTICS<br>
        MACHINE LEARNING APPLICATION<br>
        VERSION 1.0
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# 5. MAIN DASHBOARD HEADER
# ============================================================

st.markdown(
    "<p style='color:#159B8B; font-size:12px; "
    "font-weight:700; letter-spacing:2px; margin-bottom:5px;'>"
    "ANALYTICS / CUSTOMER RETENTION</p>",
    unsafe_allow_html=True
)

st.title("Customer Churn Prediction")

st.markdown(
    """
    <p style="
        color:#64748B;
        font-size:15px;
        margin-top:-10px;">
        Intelligent customer analytics and predictive
        retention management.
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# 6. DASHBOARD INFORMATION CARDS
# ============================================================

col1, col2, col3 = st.columns(3, gap="medium")

with col1:

    st.markdown("""
    <div style="
        background:#FFFFFF;
        border:1px solid #E1E8F0;
        border-left:4px solid #176B87;
        border-radius:12px;
        padding:17px;
        min-height:100px;">

        <div style="font-size:12px; color:#64748B;">
            APPLICATION
        </div>

        <div style="
            color:#12263F;
            font-size:18px;
            font-weight:700;
            margin-top:10px;">
            Customer Prediction
        </div>

    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown("""
    <div style="
        background:#FFFFFF;
        border:1px solid #E1E8F0;
        border-left:4px solid #159B8B;
        border-radius:12px;
        padding:17px;
        min-height:100px;">

        <div style="font-size:12px; color:#64748B;">
            ANALYTICS
        </div>

        <div style="
            color:#12263F;
            font-size:18px;
            font-weight:700;
            margin-top:10px;">
            Machine Learning
        </div>

    </div>
    """, unsafe_allow_html=True)

with col3:

    st.markdown("""
    <div style="
        background:#FFFFFF;
        border:1px solid #E1E8F0;
        border-left:4px solid #D69E36;
        border-radius:12px;
        padding:17px;
        min-height:100px;">

        <div style="font-size:12px; color:#64748B;">
            DECISION SUPPORT
        </div>

        <div style="
            color:#12263F;
            font-size:18px;
            font-weight:700;
            margin-top:10px;">
            Customer Retention
        </div>

    </div>
    """, unsafe_allow_html=True)


# ============================================================
# 7. CUSTOMER ASSESSMENT
# ============================================================

st.write("")

st.header("Customer Assessment")

st.caption(
    "Enter customer demographic, service and billing information "
    "to generate an individual churn prediction."
)


with st.form("customer_input_form"):

    # --------------------------------------------------------
    # SECTION 1: DEMOGRAPHICS
    # --------------------------------------------------------

    st.markdown("### 01 | Customer Demographics")

    with st.container(border=True):

        col1, col2, col3 = st.columns(3, gap="large")

        with col1:

            gender = st.selectbox(
                "Gender",
                ["Female", "Male"]
            )

            senior_citizen = st.selectbox(
                "Senior Citizen",
                [0, 1],
                format_func=lambda x:
                    "Yes" if x == 1 else "No"
            )

        with col2:

            partner = st.selectbox(
                "Partner",
                ["Yes", "No"]
            )

            dependents = st.selectbox(
                "Dependents",
                ["Yes", "No"]
            )

        with col3:

            tenure = st.number_input(
                "Customer Tenure (Months)",
                min_value=0,
                max_value=72,
                value=12,
                step=1
            )

    st.write("")

    # --------------------------------------------------------
    # SECTION 2: SERVICES
    # --------------------------------------------------------

    st.markdown("### 02 | Customer Services")

    with st.container(border=True):

        col1, col2, col3 = st.columns(3, gap="large")

        with col1:

            phone_service = st.selectbox(
                "Phone Service",
                ["Yes", "No"]
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["No", "Yes"]
            )

            internet_service = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

        with col2:

            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No"]
            )

            online_backup = st.selectbox(
                "Online Backup",
                ["Yes", "No"]
            )

            device_protection = st.selectbox(
                "Device Protection",
                ["Yes", "No"]
            )

        with col3:

            tech_support = st.selectbox(
                "Tech Support",
                ["Yes", "No"]
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No"]
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No"]
            )

    st.write("")

    # --------------------------------------------------------
    # SECTION 3: CONTRACT AND BILLING
    # --------------------------------------------------------

    st.markdown("### 03 | Contract and Billing")

    with st.container(border=True):

        col1, col2, col3 = st.columns(3, gap="large")

        with col1:

            contract = st.selectbox(
                "Contract Type",
                [
                    "Month-to-month",
                    "One year",
                    "Two year"
                ]
            )

            paperless_billing = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

        with col2:

            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

        with col3:

            monthly_charges = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                value=70.0,
                step=1.0
            )

            total_charges = st.number_input(
                "Total Charges",
                min_value=0.0,
                value=840.0,
                step=10.0
            )

    st.write("")

    submitted = st.form_submit_button(
        "🔍  ANALYZE CUSTOMER & PREDICT CHURN",
        type="primary",
        use_container_width=True
    )


# ============================================================
# 8. CUSTOMER PREDICTION
# ============================================================

if submitted:

    customer_data = {

        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,

        "PhoneService": phone_service,

        "MultipleLines": (
            "No phone service"
            if phone_service == "No"
            else multiple_lines
        ),

        "InternetService": internet_service,

        "OnlineSecurity": (
            "No internet service"
            if internet_service == "No"
            else online_security
        ),

        "OnlineBackup": (
            "No internet service"
            if internet_service == "No"
            else online_backup
        ),

        "DeviceProtection": (
            "No internet service"
            if internet_service == "No"
            else device_protection
        ),

        "TechSupport": (
            "No internet service"
            if internet_service == "No"
            else tech_support
        ),

        "StreamingTV": (
            "No internet service"
            if internet_service == "No"
            else streaming_tv
        ),

        "StreamingMovies": (
            "No internet service"
            if internet_service == "No"
            else streaming_movies
        ),

        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    try:

        customer_df = pd.DataFrame(
            [customer_data],
            columns=feature_names
        )

        churn_probability = model.predict_proba(
            customer_df
        )[0][1]

        prediction = int(
            churn_probability >= threshold
        )

        st.session_state["prediction_result"] = {
            "probability": float(churn_probability),
            "prediction": prediction,
            "customer_data": customer_df,
            "customer_values": customer_data
        }

    except Exception as e:

        st.error(f"Prediction failed: {e}")


# ============================================================
# 9. PREDICTION RESULTS
# ============================================================

if "prediction_result" in st.session_state:

    result = st.session_state["prediction_result"]

    probability = result["probability"]
    prediction = result["prediction"]

    st.divider()

    st.header("Prediction Analysis")

    st.caption(
        "Machine learning results and customer retention insights."
    )

    # --------------------------------------------------------
    # PREDICTION METRICS
    # --------------------------------------------------------

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:

        st.metric(
            "Churn Probability",
            f"{probability:.2%}"
        )

    with col2:

        st.metric(
            "Decision Threshold",
            f"{threshold:.2%}"
        )

    with col3:

        st.metric(
            "Classification",
            "CHURN" if prediction == 1 else "NOT CHURN"
        )

    st.write("")

    # --------------------------------------------------------
    # PROBABILITY VISUALIZATION
    # --------------------------------------------------------

    col1, col2 = st.columns([2, 1], gap="large")

    with col1:

        st.subheader("Churn Probability")

        st.progress(
            probability,
            text=f"Estimated churn probability: {probability:.2%}"
        )

        st.caption(
            "The model compares this probability with its "
            "selected classification threshold."
        )

    with col2:

        st.subheader("Prediction Decision")

        if prediction == 1:

            st.error(
                "⚠️ HIGH CHURN RISK\n\n"
                "The model predicts CHURN."
            )

        else:

            st.success(
                "✅ CUSTOMER RETENTION\n\n"
                "The model predicts NOT CHURN."
            )

    # --------------------------------------------------------
    # RETENTION RECOMMENDATIONS
    # --------------------------------------------------------

    st.divider()

    st.subheader("Customer Retention Recommendations")

    if prediction == 1:

        recommendations = []

        if contract == "Month-to-month":

            recommendations.append(
                "Offer an appropriate long-term contract "
                "with suitable customer benefits."
            )

        if tenure <= 12:

            recommendations.append(
                "Provide early-stage customer engagement "
                "and onboarding support."
            )

        if monthly_charges >= 80:

            recommendations.append(
                "Review pricing and identify suitable "
                "cost-saving opportunities."
            )

        if tech_support == "No" and internet_service != "No":

            recommendations.append(
                "Consider offering technical support services."
            )

        if not recommendations:

            recommendations.append(
                "Contact the customer and investigate "
                "potential dissatisfaction."
            )

        for i, recommendation in enumerate(recommendations, 1):

            st.info(
                f"**Recommendation {i}:** {recommendation}"
            )

    else:

        st.success(
            "Continue regular customer engagement, monitor "
            "customer satisfaction and maintain service quality."
        )

    # --------------------------------------------------------
    # TECHNICAL MODEL INFORMATION
    # --------------------------------------------------------

    with st.expander("🔬 View Technical Prediction Details"):

        st.markdown("#### Model Configuration")

        st.write("**Selected Model:**", model_name)

        st.write(
            "**Decision Threshold:**",
            f"{threshold:.6f}"
        )

        st.write(
            "**Predicted Probability:**",
            f"{probability:.6f}"
        )

        st.write(
            "**Classification:**",
            "Churn" if prediction == 1 else "Not Churn"
        )

        st.markdown("#### Customer Input Information")

        st.dataframe(
            result["customer_data"],
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "Note: Machine learning predictions are estimates "
        "and do not guarantee actual customer behavior."
    )


# ============================================================
# 10. FOOTER
# ============================================================

st.divider()

st.markdown("""
<div style="
    text-align:center;
    padding:15px 5px;
    color:#8290A0;
    font-size:11px;
    letter-spacing:1px;">

    CUSTOMER INTELLIGENCE PLATFORM
    &nbsp; | &nbsp;
    MACHINE LEARNING ANALYTICS
    &nbsp; | &nbsp;
    CUSTOMER RETENTION

</div>
""", unsafe_allow_html=True)
