
import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

# =====================================================
# 1. APPLICATION CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Customer Intelligence | Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "customer_churn_model.joblib"


# =====================================================
# 2. PROFESSIONAL UI DESIGN
# =====================================================

st.markdown("""
<style>

/* Main application background */
.stApp {
    background: #F3F6FA;
    color: #172B45;
}

/* Main content alignment */
.block-container {
    max-width: 1450px;
    padding-top: 1.8rem;
    padding-bottom: 2rem;
    padding-left: 2.5rem;
    padding-right: 2.5rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #12263F;
    border-right: 1px solid #263D57;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 2rem;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label {
    color: #FFFFFF;
}

/* Sidebar divider */
[data-testid="stSidebar"] hr {
    border-color: #40546B;
}

/* Main headings */
h1 {
    color: #12263F !important;
    font-size: 32px !important;
    font-weight: 750 !important;
}

h2 {
    color: #183B56 !important;
    font-size: 23px !important;
}

h3 {
    color: #176B87 !important;
    font-size: 17px !important;
}

/* General text */
p, label {
    color: #334155;
}

/* Input fields */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background: #FFFFFF !important;
    border: 1px solid #D9E2EC !important;
    border-radius: 8px !important;
    min-height: 42px;
}

/* Input text */
div[data-baseweb="select"] span,
div[data-baseweb="input"] input {
    color: #172B45 !important;
}

/* Input labels */
[data-testid="stWidgetLabel"] p {
    color: #34445A !important;
    font-weight: 600 !important;
    font-size: 13px !important;
}

/* Form cards */
[data-testid="stForm"] {
    background: #FFFFFF;
    border: 1px solid #E1E8F0;
    border-radius: 14px;
    padding: 22px;
}

/* Regular containers */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF;
    border: 1px solid #E1E8F0;
    border-radius: 12px;
}

/* Primary buttons */
.stFormSubmitButton button {
    background: #176B87 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9px !important;
    height: 48px;
    font-weight: 700;
    font-size: 15px;
}

.stFormSubmitButton button:hover {
    background: #10536C !important;
    color: #FFFFFF !important;
}

/* Metrics */
[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E1E8F0;
    border-radius: 12px;
    padding: 18px;
}

[data-testid="stMetricLabel"] {
    color: #64748B !important;
}

[data-testid="stMetricValue"] {
    color: #12263F !important;
    font-weight: 750;
}

/* Progress */
.stProgress > div > div > div {
    background: #159B8B !important;
}

/* Expanders */
[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #E1E8F0;
    border-radius: 10px;
}

/* Tables */
[data-testid="stDataFrame"] {
    border: 1px solid #E1E8F0;
    border-radius: 10px;
}

/* Hide unnecessary Streamlit toolbar */
#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

/* Mobile responsive spacing */
@media (max-width: 768px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
        padding-top: 1rem;
    }

    h1 {
        font-size: 25px !important;
    }
}

</style>
""", unsafe_allow_html=True)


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
        artifact["feature_names"]
    )


try:

    model, threshold, model_name, feature_names = load_model()

except Exception as e:

    st.error(f"Model loading failed: {e}")
    st.stop()


# =====================================================
# 4. SIDEBAR DESIGN
# =====================================================

with st.sidebar:

    st.markdown("""
    <div style="padding: 8px 0 18px 0;">

        <div style="
            font-size: 30px;
            margin-bottom: 8px;">
            📊
        </div>

        <div style="
            font-size: 20px;
            font-weight: 800;
            color: #FFFFFF;">
            CUSTOMER
            <span style="color:#55D6C2;">
            INTELLIGENCE
            </span>
        </div>

        <div style="
            font-size: 10px;
            letter-spacing: 2px;
            color: #B7C8D9;
            margin-top: 6px;">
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
        color:white;
        font-weight:600;">
        ▣ &nbsp; Prediction Dashboard
    </div>

    <div style="
        padding:13px;
        color:#D7E1EC;">
        ◉ &nbsp; Customer Assessment
    </div>

    <div style="
        padding:13px;
        color:#D7E1EC;">
        ◈ &nbsp; Model Information
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### MODEL CONFIGURATION")

    st.caption("Selected Algorithm")

    st.markdown(
        f"""
        <div style="
            background:#1D3B57;
            border-radius:8px;
            padding:12px;
            color:white;
            font-size:14px;
            font-weight:600;">
            🤖 {model_name}
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    st.metric(
        "Decision Threshold",
        f"{threshold:.2%}"
    )

    st.divider()

    st.markdown("""
    <div style="
        font-size:11px;
        color:#AABBCD;
        line-height:1.8;">
        CUSTOMER RETENTION ANALYTICS<br>
        MACHINE LEARNING APPLICATION<br><br>
        Version 1.0
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 5. MAIN HEADER
# =====================================================

st.markdown("""
<div style="margin-bottom:8px;">

    <div style="
        font-size:12px;
        font-weight:700;
        color:#159B8B;
        letter-spacing:2px;">
        ANALYTICS / CUSTOMER RETENTION
    </div>

    <h1 style="margin-top:8px;">
        Customer Churn Prediction
    </h1>

    <p style="
        color:#64748B;
        font-size:15px;
        margin-top:-8px;">
        Intelligent customer analytics and predictive
        retention management.
    </p>

</div>
""", unsafe_allow_html=True)

st.divider()


# =====================================================
# 6. INFORMATION CARDS
# =====================================================

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown("""
    <div style="
        background:white;
        padding:17px;
        border-radius:12px;
        border:1px solid #E1E8F0;
        border-left:4px solid #176B87;
        min-height:95px;">

        <div style="color:#64748B;font-size:12px;">
        APPLICATION
        </div>

        <div style="
            color:#12263F;
            font-size:17px;
            font-weight:700;
            margin-top:8px;">
        Churn Prediction
        </div>

    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown("""
    <div style="
        background:white;
        padding:17px;
        border-radius:12px;
        border:1px solid #E1E8F0;
        border-left:4px solid #159B8B;
        min-height:95px;">

        <div style="color:#64748B;font-size:12px;">
        ANALYTICS
        </div>

        <div style="
            color:#12263F;
            font-size:17px;
            font-weight:700;
            margin-top:8px;">
        Predictive Machine Learning
        </div>

    </div>
    """, unsafe_allow_html=True)

with col3:

    st.markdown("""
    <div style="
        background:white;
        padding:17px;
        border-radius:12px;
        border:1px solid #E1E8F0;
        border-left:4px solid #D69E36;
        min-height:95px;">

        <div style="color:#64748B;font-size:12px;">
        DECISION SUPPORT
        </div>

        <div style="
            color:#12263F;
            font-size:17px;
            font-weight:700;
            margin-top:8px;">
        Customer Retention
        </div>

    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 7. CUSTOMER ASSESSMENT FORM
# =====================================================

st.markdown("## Customer Assessment")

st.caption(
    "Enter the customer's profile, service and billing information."
)

with st.form("customer_input_form"):

    # -----------------------------------------------
    # DEMOGRAPHICS
    # -----------------------------------------------

    st.markdown("### 01. Customer Demographics")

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
                "Tenure (Months)",
                min_value=0,
                max_value=72,
                value=12
            )

    st.write("")

    # -----------------------------------------------
    # SERVICES
    # -----------------------------------------------

    st.markdown("### 02. Customer Services")

    with st.container(border=True):

        col1, col2, col3 = st.columns(3, gap="large")

        with col1:

            phone_service = st.selectbox(
                "Phone Service",
                ["Yes", "No"]
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["No", "Yes", "No phone service"]
            )

            internet_service = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

        with col2:

            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

            online_backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

            device_protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

        with col3:

            tech_support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

    st.write("")

    # -----------------------------------------------
    # CONTRACT AND BILLING
    # -----------------------------------------------

    st.markdown("### 03. Contract and Billing")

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


# =====================================================
# 9. PREDICTION RESULTS
# =====================================================

if "prediction_result" in st.session_state:

    result = st.session_state["prediction_result"]

    probability = result["probability"]
    prediction = result["prediction"]

    st.divider()

    st.markdown("## Prediction Analysis")

    st.caption(
        "Machine learning assessment and customer retention insights."
    )

    # -----------------------------------------------
    # METRIC CARDS
    # -----------------------------------------------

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

    # -----------------------------------------------
    # VISUAL PROBABILITY
    # -----------------------------------------------

    col1, col2 = st.columns([2, 1], gap="large")

    with col1:

        st.markdown("### Churn Probability")

        st.progress(
            float(probability),
            text=f"Estimated probability: {probability:.2%}"
        )

        st.caption(
            "The probability is compared against the selected "
            "model's decision threshold."
        )

    with col2:

        st.markdown("### Model Decision")

        if prediction == 1:

            st.error("⚠️ HIGH CHURN RISK")

        else:

            st.success("✅ NOT CHURN")

    st.write("")

    # -----------------------------------------------
    # RETENTION RECOMMENDATIONS
    # -----------------------------------------------

    st.markdown("### Customer Retention Recommendations")

    customer_values = result["customer_values"]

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
            "Continue regular customer engagement, "
            "monitor customer satisfaction and maintain "
            "service quality."
        )

    # -----------------------------------------------
    # TECHNICAL INFORMATION
    # -----------------------------------------------

    with st.expander("View Technical Prediction Details"):

        st.write("**Selected Model:**", model_name)

        st.write(
            "**Decision Threshold:**",
            f"{threshold:.6f}"
        )

        st.write(
            "**Churn Probability:**",
            f"{probability:.6f}"
        )

        st.write(
            "**Prediction:**",
            "Churn" if prediction == 1 else "Not Churn"
        )

        st.markdown("#### Customer Input Information")

        st.dataframe(
            result["customer_data"],
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "Predictions are machine learning estimates and "
        "do not guarantee actual customer behavior."
    )


# =====================================================
# 10. FOOTER
# =====================================================

st.divider()

st.markdown("""
<div style="
    text-align:center;
    padding:12px;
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
