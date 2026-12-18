from pathlib import Path

import pandas as pd
import joblib
import streamlit as st

from train_model import load_data, prepare_data, build_model

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "random_forest.joblib"

st.set_page_config(
    page_title="Predictive Maintenance System",
    page_icon="⚙️",
    layout="wide"
)


@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)

    df = load_data()

    X_train, _, y_train, _ = prepare_data(df)

    model = build_model()
    model.fit(X_train, y_train)

    return model


st.title("⚙️ Predictive Maintenance System")

st.write(
    "Machine learning-based equipment failure detection "
    "using industrial sensor measurements."
)

st.caption(
    "Developed by Jacob Arocha | Python | Random Forest"
)


model = load_model()

st.sidebar.header("Equipment Sensor Inputs")

machine_type = st.sidebar.selectbox(
    "Machine Type", ["L", "M", "H"]
)

air_temp = st.sidebar.number_input(
    "Air Temperature (K)",
    min_value=290.0,
    max_value=310.0,
    value=300.0
)

process_temp = st.sidebar.number_input(
    "Process Temperature (K)",
    min_value=300.0,
    max_value=320.0,
    value=310.0
)

rpm = st.sidebar.number_input(
    "Rotational Speed (RPM)",
    min_value=1000,
    max_value=3000,
    value=1500
)

torque = st.sidebar.number_input(
    "Torque (Nm)",
    min_value=0.0,
    max_value=80.0,
    value=40.0
)

tool_wear = st.sidebar.number_input(
    "Tool Wear (Minutes)",
    min_value=0,
    max_value=250,
    value=100
)

input_data = pd.DataFrame([{
    "Type": machine_type,
    "Air temperature [K]": air_temp,
    "Process temperature [K]": process_temp,
    "Rotational speed [rpm]": rpm,
    "Torque [Nm]": torque,
    "Tool wear [min]": tool_wear
}])

st.subheader("Current Equipment Measurements")

st.dataframe(
    input_data,
    width="stretch",
    hide_index=True
)

if st.button("Analyze Equipment", type="primary"):

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    failure_score = probabilities[1]

    st.subheader("Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Failure Model Score",
            f"{failure_score:.1%}"
        )

    with col2:
        st.metric(
            "Predicted Status",
            "Failure" if prediction == 1 else "Normal"
        )

    st.progress(float(failure_score))

    if prediction == 1:
        st.warning("Potential equipment failure detected.")
    else:
        st.success("Model predicts normal operation.")

st.divider()

st.caption(
    "Educational prototype trained on synthetic UCI AI4I "
    "2020 data. Model scores are not calibrated failure "
    "probabilities. Not intended for real-world safety "
    "or maintenance decisions."
)
