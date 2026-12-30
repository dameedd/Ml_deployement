
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. CUSTOM CSS
#    Uses CSS only for styling. No HTML cards are required.
# ============================================================

st.markdown(
    """
    <style>
    /* Main application background */
    .stApp {
        background-color: #F3F6FA;
    }

    /* Main content spacing */
    .block-container {
        max-width: 1450px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #12263F;
    }

    section[data-testid="stSidebar"] * {
        color: #FFFFFF;
    }

    section[data-testid="stSidebar"] .stCaption {
        color: #CBD5E1 !important;
    }

    /* Main headings */
    h1, h2, h3 {
        color: #12263F !important;
    }

    /* General text */
    .stApp p,
    .stApp label,
    .stApp span {
        color: #334155;
    }

    /* Input labels */
    div[data-testid="stWidgetLabel"] p {
        color: #334155 !important;
        font-weight: 600;
    }

    /* Input fields */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        background-color: #FFFFFF;
        border-color: #CBD5E1;
        border-radius: 8px;
    }

    /* Number input */
    input {
        color: #12263F !important;
    }

    /* Buttons */
    div.stButton > button,
    div.stFormSubmitButton > button {
        background-color: #176B87;
        color: #FFFFFF !important;
        border: none;
        border-radius: 8px;
        padding: 0.65rem 1.4rem;
        font-weight: 600;
        min-height: 44px;
    }

    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover {
        background-color: #12566D;
        color: #FFFFFF !important;
        border: none;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 18px;
    }

    div[data-testid="stMetricLabel"] {
        color: #64748B !important;
    }

    div[data-testid="stMetricValue"] {
        color: #12263F !important;
    }

    /* Containers */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border-radius: 12px;
        border-color: #E2E8F0;
    }

    /* Dividers */
    hr {
        border-color: #E2E8F0;
    }

    /* Form spacing */
    div[data-testid="stForm"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 22px;
    }

    /* Alerts */
    div[data-testid="stAlert"] {
        border-radius: 10px;
    }

    /* Progress bar */
    div[data-testid="stProgressBar"] > div > div {
        background-color: #176B87;
    }

    /* Dataframe */
    div[data-testid="stDataFrame"] {
        border: 1px solid #E2E8F0;
        border-radius: 8px;
    }

    /* Footer */
    .app-footer {
        color: #64748B;
        text-align: center;
        font-size: 12px;
        padding-top: 25px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 3. MODEL FILE LOCATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "customer_churn_model.joblib"
)


# ============================================================
# 4. LOAD TRAINED MODEL
# ============================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    artifact = joblib.load(MODEL_PATH)

    model = artifact["model"]
    threshold = float(artifact["threshold"])
    model_name = artifact.get(
        "model_name",
        "Logistic Regression | Class Weighted"
    )
    feature_names = artifact["feature_names"]

    return model, threshold, model_name, feature_names


try:
    model, threshold, model_name, feature_names = load_model()

except Exception as error:
    st.error(f"Unable to load the prediction model: {error}")
    st.stop()


# ============================================================
# 5. SIDEBAR
# ============================================================

with st.sidebar:

    st.title("📊 Customer Analytics")

    st.caption("MACHINE LEARNING APPLICATION")

    st.divider()

    st.subheader("Application")

    st.write("Customer Churn Prediction")

    st.write("Predict customer churn probability using a trained machine learning model.")

    st.divider()

    st.subheader("Model Information")

    st.write(f"**Model:** {model_name}")

    st.write(
        f"**Decision threshold:** {threshold:.2%}"
    )

    st.write(
        f"**Input features:** {len(feature_names)}"
    )

    st.divider()

    st.subheader("Purpose")

    st.write(
        "Support customer retention decisions by identifying "
        "customers who may be at risk of leaving."
    )

    st.divider()

    st.caption("Customer Retention Analytics")
    st.caption("Model-driven decision support")


# ============================================================
# 6. APPLICATION HEADER
# ============================================================

st.title("Customer Churn Prediction")

st.write(
    "Analyze customer information and estimate the likelihood "
    "of customer churn using a trained machine learning model."
)

st.write("")

# Three information cards using native Streamlit containers
col1, col2, col3 = st.columns(3)

with col1:
    with st.container(border=True):
        st.caption("APPLICATION")
        st.subheader("Customer Prediction")
        st.caption("Individual customer assessment")

with col2:
    with st.container(border=True):
        st.caption("ANALYTICS")
        st.subheader("Machine Learning")
        st.caption("Trained predictive model")

with col3:
    with st.container(border=True):
        st.caption("DECISION SUPPORT")
        st.subheader("Customer Retention")
        st.caption("Risk identification and action")


st.write("")


# ============================================================
# 7. CUSTOMER INPUT FORM
# ============================================================

st.header("Customer Information")

st.write(
    "Enter the customer's information below to generate "
    "a churn prediction."
)


with st.form("customer_prediction_form"):

    # --------------------------------------------------------
    # A. DEMOGRAPHIC INFORMATION
    # --------------------------------------------------------

    st.subheader("1. Demographic Information")

    d1, d2, d3 = st.columns(3)

    with d1:
        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

    with d2:
        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

    with d3:
        partner = st.selectbox(
            "Partner",
            ["Yes", "No"]
        )

    d4, d5 = st.columns(2)

    with d4:
        dependents = st.selectbox(
            "Dependents",
            ["Yes", "No"]
        )

    with d5:
        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=72,
            value=12,
            step=1
        )

    st.divider()

    # --------------------------------------------------------
    # B. SERVICE INFORMATION
    # --------------------------------------------------------

    st.subheader("2. Customer Services")

    s1, s2, s3 = st.columns(3)

    with s1:
        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

    with s2:
        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["No", "Yes"]
        )

    with s3:
        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

    s4, s5, s6 = st.columns(3)

    with s4:
        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No"]
        )

    with s5:
        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No"]
        )

    with s6:
        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No"]
        )

    s7, s8, s9 = st.columns(3)

    with s7:
        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No"]
        )

    with s8:
        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No"]
        )

    with s9:
        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No"]
        )

    st.divider()

    # --------------------------------------------------------
    # C. CONTRACT AND BILLING
    # --------------------------------------------------------

    st.subheader("3. Contract and Billing Information")

    b1, b2, b3 = st.columns(3)

    with b1:
        contract = st.selectbox(
            "Contract",
            [
                "Month-to-month",
                "One year",
                "Two year"
            ]
        )

    with b2:
        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

    with b3:
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    b4, b5 = st.columns(2)

    with b4:
        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=70.0,
            step=1.0,
            format="%.2f"
        )

    with b5:
        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=840.0,
            step=1.0,
            format="%.2f"
        )

    st.write("")

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        use_container_width=True
    )


# ============================================================
# 8. PREDICTION PROCESSING
# ============================================================

if submitted:

    # --------------------------------------------------------
    # Apply original Telco dataset category conventions
    # --------------------------------------------------------

    if phone_service == "No":
        multiple_lines = "No phone service"

    if internet_service == "No":

        online_security = "No internet service"
        online_backup = "No internet service"
        device_protection = "No internet service"
        tech_support = "No internet service"
        streaming_tv = "No internet service"
        streaming_movies = "No internet service"

    # --------------------------------------------------------
    # Create customer input
    # --------------------------------------------------------

    customer_data = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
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

        # Ensure the input follows the model's feature order
        missing_features = [
            feature
            for feature in feature_names
            if feature not in customer_data
        ]

        if missing_features:
            raise ValueError(
                f"Missing model features: {missing_features}"
            )

        customer_df = pd.DataFrame(
            [customer_data],
            columns=feature_names
        )

        # ----------------------------------------------------
        # Validate model class for churn probability
        # ----------------------------------------------------

        if not hasattr(model, "classes_"):
            raise ValueError(
                "The loaded model does not expose classes_. "
                "Check the saved model artifact."
            )

        classes = list(model.classes_)

        if 1 not in classes:
            raise ValueError(
                f"Expected churn class 1, but model classes are {classes}."
            )

        churn_class_index = classes.index(1)

        # ----------------------------------------------------
        # Predict probability
        # ----------------------------------------------------

        probabilities = model.predict_proba(customer_df)[0]

        churn_probability = float(
            probabilities[churn_class_index]
        )

        prediction = int(
            churn_probability >= threshold
        )

        # Save result in session state
        st.session_state["prediction_result"] = {
            "customer_df": customer_df,
            "probability": churn_probability,
            "prediction": prediction,
            "threshold": threshold
        }

    except Exception as error:
        st.error(f"Prediction failed: {error}")


# ============================================================
# 9. DISPLAY PREDICTION RESULT
# ============================================================

if "prediction_result" in st.session_state:

    result = st.session_state["prediction_result"]

    churn_probability = result["probability"]
    prediction = result["prediction"]
    customer_df = result["customer_df"]

    st.divider()

    st.header("Prediction Results")

    st.write(
        "The following result is generated from the customer "
        "information submitted above."
    )

    # --------------------------------------------------------
    # Result metrics
    # --------------------------------------------------------

    r1, r2, r3 = st.columns(3)

    with r1:
        st.metric(
            "Churn Probability",
            f"{churn_probability:.2%}"
        )

    with r2:
        st.metric(
            "Decision Threshold",
            f"{threshold:.2%}"
        )

    with r3:
        st.metric(
            "Prediction",
            "CHURN" if prediction == 1 else "NOT CHURN"
        )

    st.write("")

    # --------------------------------------------------------
    # Classification message
    # --------------------------------------------------------

    if prediction == 1:

        st.error(
            "HIGHER CHURN RISK: The predicted churn probability "
            "is at or above the model's decision threshold."
        )

    else:

        st.success(
            "LOWER CHURN RISK: The predicted churn probability "
            "is below the model's decision threshold."
        )

    # --------------------------------------------------------
    # Probability visualization
    # --------------------------------------------------------

    st.subheader("Churn Probability Analysis")

    st.write(
        f"Predicted probability: {churn_probability:.2%}"
    )

    st.progress(
        min(max(churn_probability, 0.0), 1.0)
    )

    st.caption(
        f"Classification threshold: {threshold:.2%}. "
        "A probability at or above this value is classified as churn."
    )

    st.divider()

    # --------------------------------------------------------
    # Retention recommendations
    # --------------------------------------------------------

    st.subheader("Recommended Retention Actions")

    if prediction == 1:

        recommendations = []

        if contract == "Month-to-month":
            recommendations.append(
                "Offer a suitable one-year or two-year contract "
                "to encourage longer-term customer commitment."
            )

        if tenure <= 12:
            recommendations.append(
                "Prioritize early-stage customer engagement, "
                "onboarding, and follow-up."
            )

        if monthly_charges >= 80:
            recommendations.append(
                "Review the customer's pricing and consider "
                "appropriate service packages or offers."
            )

        if tech_support == "No":
            recommendations.append(
                "Consider offering technical support services "
                "if they address the customer's needs."
            )

        if not recommendations:
            recommendations.append(
                "Contact the customer to understand satisfaction "
                "and identify potential reasons for leaving."
            )

        for index, recommendation in enumerate(
            recommendations,
            start=1
        ):
            st.write(f"{index}. {recommendation}")

    else:

        st.info(
            "Continue regular customer engagement, monitor "
            "customer satisfaction, and maintain service quality."
        )

    st.divider()

    # --------------------------------------------------------
    # Technical details
    # --------------------------------------------------------

    with st.expander("View Submitted Customer Data"):

        st.dataframe(
            customer_df,
            use_container_width=True,
            hide_index=True
        )

    with st.expander("Model Decision Details"):

        st.write(f"**Model:** {model_name}")

        st.write(
            f"**Predicted churn probability:** "
            f"{churn_probability:.4f}"
        )

        st.write(
            f"**Decision threshold:** {threshold:.4f}"
        )

        st.write(
            f"**Predicted class:** {prediction}"
        )

        st.write(
            f"**Model features:** {len(feature_names)}"
        )


# ============================================================
# 10. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div class="app-footer">
        Customer Churn Prediction | Machine Learning
        <br>
        Decision Support for Customer Retention
    </div>
    """,
    unsafe_allow_html=True
)
