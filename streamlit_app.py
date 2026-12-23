
import streamlit as st
import os
import requests
from datetime import date, timedelta

# Page configuration
st.set_page_config(
    page_title="No-Show Prediction System",
    page_icon="🏥",
    layout="centered"
)

# Application title
st.title("🏥 Medical Appointment No-Show Prediction")

st.write(
    "Predict the likelihood of a patient "
    "missing their medical appointment."
)

# FastAPI URL
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.subheader("Patient Appointment Details")

# Patient information
gender = st.selectbox(
    "Gender",
    ["F", "M"]
)

age = st.number_input(
    "Age",
    min_value=0,
    max_value=110,
    value=35
)

neighbourhood = st.text_input(
    "Neighbourhood",
    value="JARDIM CAMBURI"
)

scholarship = st.selectbox(
    "Scholarship",
    [0, 1]
)

hypertension = st.selectbox(
    "Hypertension",
    [0, 1]
)

diabetes = st.selectbox(
    "Diabetes",
    [0, 1]
)

alcoholism = st.selectbox(
    "Alcoholism",
    [0, 1]
)

handicap = st.selectbox(
    "Handicap",
    [0, 1, 2, 3, 4]
)

# Appointment dates
st.subheader("Appointment Dates")

scheduled_day = st.date_input(
    "Scheduled Date",
    value=date.today()
)

appointment_day = st.date_input(
    "Appointment Date",
    value=date.today() + timedelta(days=10),
    min_value=scheduled_day
)

# Prediction button
if st.button("Predict No-Show", type="primary"):

    if not neighbourhood.strip():
        st.error("Please enter the neighbourhood.")

    elif appointment_day < scheduled_day:
        st.error("Appointment date cannot be before scheduled date.")

    else:

        # Data sent to FastAPI
        data = {
            "Gender": gender,
            "Age": int(age),
            "Neighbourhood": neighbourhood.strip(),
            "Scholarship": scholarship,
            "Hipertension": hypertension,
            "Diabetes": diabetes,
            "Alcoholism": alcoholism,
            "Handcap": handicap,
            "ScheduledDay": scheduled_day.isoformat(),
            "AppointmentDay": appointment_day.isoformat()
        }

        try:

            with st.spinner("Generating prediction..."):

                response = requests.post(
                    API_URL + "/predict",
                    json=data,
                    timeout=30
                )

            if response.status_code == 200:

                result = response.json()

                probability = result[
                    "no_show_probability"
                ]

                st.success(
                    "Prediction generated successfully!"
                )

                st.subheader("Prediction Result")

                st.metric(
                    "No-Show Probability",
                    f"{probability * 100:.2f}%"
                )

                st.progress(probability)

                if result["no_show_prediction"] == 1:
                    st.warning("Prediction: Likely No-Show")
                else:
                    st.success("Prediction: Likely to Attend")

                st.write(
                    "**Risk Level:**",
                    result["risk_level"]
                )

                st.write(
                    "**Calculated Waiting Days:**",
                    result["waiting_days"]
                )

            else:

                st.error(
                    f"API Error: {response.status_code}"
                )

                st.code(response.text)

        except requests.exceptions.RequestException as e:

            st.error(
                f"API connection failed: {str(e)}"
            )
