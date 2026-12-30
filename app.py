
import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

# ==================================================
# 1. APPLICATION CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Customer Intelligence | Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "customer_churn_model.joblib"


# ==================================================
# 2. CUSTOM DESIGN
# ==================================================

st.markdown("""
<style>

/* Main application */
.stApp {
    background-color: #F5F7FB;
}

/* Main content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #10243A;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

/* Headings */
h1, h2, h3 {
    color: #142B45;
}

/* Input fields */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    border-radius: 8px;
}

/* Buttons */
.stButton button,
.stFormSubmitButton button {
    background-color: #176B87;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    padding: 0.65rem;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background-color: #10536C;
    color: white;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E5EAF0;
    padding: 18px;
    border-radius: 12px;
}

/* Progress bar */
.stProgress > div > div > div {
    background-color: #176B87;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. LOAD MACHINE LEARNING MODEL
# ==================================================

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

    st.error(f"Unable to load machine learning model: {e}")
    st.stop()


# ==================================================
# 4. SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown("## 📊 Customer Intelligence")

    st.caption("PREDICTIVE ANALYTICS PLATFORM")

    st.divider()

    st.markdown("### Navigation")

    st.markdown("""
    - 🏠 Prediction Dashboard
    - 👤 Customer Assessment
    - 🤖 Model Information
    """)

    st.divider()

    st.markdown("### Model Configuration")

    st.write("**Selected Algorithm**")
    st.info(model_name)

    st.write("**Decision Threshold**")
    st.metric(
        "Threshold",
        f"{threshold:.2%}"
    )

    st.divider()

    st.caption(
        "Machine Learning Powered Customer Retention Analytics"
    )


# ==================================================
# 5. APPLICATION HEADER
# ==================================================

st.markdown(
    "<h1 style='margin-bottom:0;'>Customer Churn Prediction</h1>",
    unsafe_allow_html=True
)

st.markdown(
    """
    <p style='color:#68778A; font-size:16px;'>
    Intelligent customer analytics and predictive retention management.
    Assess customer characteristics and identify potential churn risks
    using machine learning.
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()


# ==================================================
# 6. CUSTOMER INPUT FORM
# ==================================================

st.markdown("## 👤 Customer Assessment")

st.caption(
    "Provide the customer's information to generate a churn prediction."
)

with st.form("customer_input_form"):

    # ----------------------------------------------
    # Customer demographics
    # ----------------------------------------------

    st.markdown("### 1. Customer Demographics")

    with st.container(border=True):

        col1, col2, col3 = st.columns(3)

        with col1:

            gender = st.selectbox(
                "Gender",
                ["Female", "Male"]
            )

            senior_citizen = st.selectbox(
                "Senior Citizen",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        with col2:

            partner = st.selectbox(
                "Has Partner",
                ["Yes", "No"]
            )

            dependents = st.selectbox(
                "Has Dependents",
                ["Yes", "No"]
            )

        with col3:

            tenure = st.number_input(
                "Customer Tenure (Months)",
                min_value=0,
                max_value=72,
                value=12
            )

    # ----------------------------------------------
    # Customer services
    # ----------------------------------------------

    st.markdown("### 2. Customer Services")

    with st.container(border=True):

        col1, col2, col3 = st.columns(3)

        with col1:

            phone_service = st.selectbox(
                "Phone Service",
                ["Yes", "No"]
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["No", "Yes"],
                disabled=(phone_service == "No")
            )

            internet_service = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

        internet_options = (
            ["No internet service"]
            if internet_service == "No"
            else ["Yes", "No"]
        )

        with col2:

            online_security = st.selectbox(
                "Online Security",
                internet_options
            )

            online_backup = st.selectbox(
                "Online Backup",
                internet_options
            )

            device_protection = st.selectbox(
                "Device Protection",
                internet_options
            )

        with col3:

            tech_support = st.selectbox(
                "Tech Support",
                internet_options
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                internet_options
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                internet_options
            )

    # ----------------------------------------------
    # Contract and billing
    # ----------------------------------------------

    st.markdown("### 3. Contract and Billing")

    with st.container(border=True):

        col1, col2, col3 = st.columns(3)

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

    st.divider()

    submitted = st.form_submit_button(
        "🔍  Analyze Customer & Predict Churn",
        type="primary",
        use_container_width=True
    )


# ==================================================
# 7. MACHINE LEARNING PREDICTION
# ==================================================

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
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,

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
            "threshold": float(threshold)
        }

    except Exception as e:

        st.error(f"Prediction failed: {e}")


# ==================================================
# 8. DISPLAY PREDICTION RESULTS
# ==================================================

if "prediction_result" in st.session_state:

    result = st.session_state["prediction_result"]

    probability = result["probability"]
    prediction = result["prediction"]

    st.divider()

    st.markdown("## 📈 Customer Prediction Results")

    st.caption(
        "Machine learning assessment based on the submitted customer profile."
    )

    # ----------------------------------------------
    # Main result cards
    # ----------------------------------------------

    col1, col2, col3 = st.columns(3)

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
            "Prediction Status",
            "CHURN" if prediction == 1 else "NOT CHURN"
        )

    st.write("### Churn Probability Visualization")

    st.progress(
        float(probability),
        text=f"Estimated churn probability: {probability:.2%}"
    )

    st.caption(
        f"Probability is compared against the model threshold of {threshold:.2%}."
    )

    # ----------------------------------------------
    # Prediction decision
    # ----------------------------------------------

    if prediction == 1:

        st.error(
            "⚠️ HIGH CHURN RISK — The model predicts that this customer "
            "is likely to churn."
        )

    else:

        st.success(
            "✅ CUSTOMER RETENTION — The model predicts that this customer "
            "is unlikely to churn."
        )

    # ----------------------------------------------
    # Retention recommendations
    # ----------------------------------------------

    st.markdown("### 🎯 Customer Retention Recommendations")

    if prediction == 1:

        recommendations = []

        if contract == "Month-to-month":

            recommendations.append(
                "Offer an appropriate long-term contract with suitable benefits."
            )

        if tenure <= 12:

            recommendations.append(
                "Provide early-stage customer engagement and onboarding support."
            )

        if monthly_charges >= 80:

            recommendations.append(
                "Review pricing and identify suitable cost-saving options."
            )

        if tech_support == "No":

            recommendations.append(
                "Consider offering technical support services."
            )

        if not recommendations:

            recommendations.append(
                "Contact the customer to investigate potential dissatisfaction."
            )

        for i, recommendation in enumerate(recommendations, 1):

            st.info(f"**{i}.** {recommendation}")

    else:

        st.success(
            "Continue regular customer engagement, monitor satisfaction "
            "and maintain service quality."
        )

    # ----------------------------------------------
    # Technical details
    # ----------------------------------------------

    with st.expander("🔬 View Technical Prediction Details"):

        st.write("**Machine Learning Algorithm:**")
        st.write(model_name)

        st.write("**Decision Threshold:**")
        st.write(f"{threshold:.6f}")

        st.write("**Predicted Probability:**")
        st.write(f"{probability:.6f}")

        st.write("**Model Classification:**")
        st.write(
            "Churn" if prediction == 1 else "Not Churn"
        )

        st.write("**Customer Input Data:**")

        st.dataframe(
            result["customer_data"],
            use_container_width=True
        )

    st.caption(
        "Disclaimer: Predictions are estimates generated by a trained "
        "machine learning model and are not guaranteed customer outcomes."
    )


# ==================================================
# 9. FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style='text-align:center; color:#8290A0; font-size:12px;'>
        CUSTOMER INTELLIGENCE PLATFORM |
        MACHINE LEARNING CUSTOMER CHURN PREDICTION
    </div>
    """,
    unsafe_allow_html=True
)
