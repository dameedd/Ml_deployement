
import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. Application configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "customer_churn_model.joblib"


# --------------------------------------------------
# 2. Load trained model
# --------------------------------------------------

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
    st.error(f"Could not load the model: {e}")
    st.stop()


# --------------------------------------------------
# 3. Application header
# --------------------------------------------------

st.title("📊 Customer Churn Prediction System")

st.markdown(
    """
    Predict customer churn using the trained machine learning model.
    Enter customer information below to estimate churn probability
    and identify possible customer retention actions.
    """
)

st.caption(f"Selected model: {model_name}")


# --------------------------------------------------
# 4. Customer input interface
# --------------------------------------------------

st.header("Customer Information")

with st.form("customer_input_form"):

    col1, col2, col3 = st.columns(3)

    # Customer demographics
    with col1:
        st.subheader("Customer Demographics")

        gender = st.selectbox(
            "Gender", ["Female", "Male"]
        )

        senior_citizen = st.selectbox(
            "Senior Citizen", [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        partner = st.selectbox(
            "Has Partner", ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Has Dependents", ["Yes", "No"]
        )

        tenure = st.number_input(
            "Tenure (months)",
            min_value=0,
            max_value=72,
            value=12
        )

    # Services
    with col2:
        st.subheader("Customer Services")

        phone_service = st.selectbox(
            "Phone Service", ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"],
            index=0,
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

        online_security = st.selectbox(
            "Online Security", internet_options
        )

        online_backup = st.selectbox(
            "Online Backup", internet_options
        )

        device_protection = st.selectbox(
            "Device Protection", internet_options
        )

        tech_support = st.selectbox(
            "Tech Support", internet_options
        )

        streaming_tv = st.selectbox(
            "Streaming TV", internet_options
        )

        streaming_movies = st.selectbox(
            "Streaming Movies", internet_options
        )

    # Contract and billing
    with col3:
        st.subheader("Contract and Billing")

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing", ["Yes", "No"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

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

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        type="primary",
        use_container_width=True
    )


# --------------------------------------------------
# 5. Prediction
# --------------------------------------------------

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

    customer_df = pd.DataFrame(
        [customer_data],
        columns=feature_names
    )

    try:
        churn_probability = model.predict_proba(
            customer_df
        )[0][1]

        prediction = int(
            churn_probability >= threshold
        )

        st.divider()
        st.header("Prediction Results")

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.metric(
                "Churn Probability",
                f"{churn_probability:.2%}"
            )

            st.progress(
                float(churn_probability)
            )

        with result_col2:
            st.metric(
                "Decision Threshold",
                f"{threshold:.2%}"
            )

            if prediction == 1:
                st.error("⚠️ Prediction: CHURN")
            else:
                st.success("✅ Prediction: NOT CHURN")

        # Retention recommendations
        st.subheader("Retention Recommendations")

        if prediction == 1:

            recommendations = []

            if contract == "Month-to-month":
                recommendations.append(
                    "Offer an appropriate long-term contract."
                )

            if tenure <= 12:
                recommendations.append(
                    "Provide early-stage customer engagement."
                )

            if monthly_charges >= 80:
                recommendations.append(
                    "Review pricing and available cost-saving options."
                )

            if tech_support == "No":
                recommendations.append(
                    "Consider offering technical support."
                )

            if not recommendations:
                recommendations.append(
                    "Contact the customer and investigate potential dissatisfaction."
                )

            for recommendation in recommendations:
                st.write(f"- {recommendation}")

        else:
            st.info(
                "Continue regular customer engagement and monitor "
                "customer satisfaction."
            )

        with st.expander("View Customer Input Details"):
            st.dataframe(
                customer_df,
                use_container_width=True
            )

        st.caption(
            "The prediction is based on the selected model and "
            "decision threshold. It is an estimate, not a guarantee."
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")
