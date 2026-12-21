import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# 1. Page Configuration
st.set_page_config(page_title="EcoPulse AI | Carbon & Failure Optimizer", layout="wide")
st.title("EcoPulse AI: Predictive Maintenance & Carbon Waste Optimizer")
st.markdown("Detecting early industrial equipment degradation to cut unplanned downtime and excess CO₂ emissions.")

# 2. Load the saved ML brain
model = joblib.load("pdm_model.pkl")

# 3. Create two interactive tabs
tab1, tab2 = st.tabs(["Live Virtual Sensor Simulator", "Factory Batch Log Analyzer"])

with tab1:
    st.sidebar.header("Adjust Virtual Machine Sensors")
    air_temp = st.sidebar.slider("Air Temperature [K]", 295.0, 305.0, 300.0, 0.1)
    proc_temp = st.sidebar.slider("Process Temperature [K]", 305.0, 315.0, 310.0, 0.1)
    rpm = st.sidebar.slider("Rotational Speed [rpm]", 1150, 2900, 1500, 10)
    torque = st.sidebar.slider("Torque [Nm]", 3.0, 80.0, 40.0, 0.5)
    tool_wear = st.sidebar.slider("Tool Wear [min]", 0, 260, 100, 5)

    # Calculate engineered physics features on the fly
    temp_diff = proc_temp - air_temp
    power_w = torque * (rpm * 2 * 3.1416 / 60)
    power_kw = power_w / 1000.0

    # Baseline healthy power for this speed is ~6.28 kW; calculate excess energy & CO2
    baseline_kw = 6.28
    excess_kw = max(0.0, power_kw - baseline_kw)
    # India grid emission factor ~0.71 kg CO2 per kWh
    excess_co2_hr = excess_kw * 0.71

    # Assemble single-row dataframe matching exact training column order
    input_df = pd.DataFrame([{
        "Air temperature [K]": air_temp,
        "Process temperature [K]": proc_temp,
        "Rotational speed [rpm]": rpm,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
        "Temp_Diff": temp_diff,
        "Power_W": power_w
    }])

    # Predict failure probability (column 1 = probability of class '1' Failure)
    fail_prob = model.predict_proba(input_df)[0][1]

    # Top KPI Metric Cards
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Failure Risk Probability", f"{fail_prob * 100:.1f}%")
    c2.metric("Thermal Delta (ΔT)", f"{temp_diff:.1f} K")
    c3.metric("Mechanical Power Draw", f"{power_kw:.2f} kW")
    c4.metric("Avoidable CO₂ Waste", f"{excess_co2_hr:.2f} kg/hr")

    # Actionable Alert Banner
    if fail_prob >= 0.65:
        st.error("CRITICAL DEGRADATION ALERT: High failure risk and excess energy draw detected. Schedule immediate maintenance to prevent breakdown and carbon waste.")
    elif fail_prob >= 0.30:
        st.warning("EARLY DRIFT WARNING: Friction/thermal anomaly rising. Inspect lubrication and tool wear.")
    else:
        st.success("OPTIMAL EFFICIENCY: Machine operating within healthy thermal and carbon thresholds.")

    # Explainable AI Chart: Which sensor caused this prediction?
    imp_df = pd.DataFrame({
        "Parameter": input_df.columns,
        "Importance": model.feature_importances_
    }).sort_values(by="Importance", ascending=True)

    fig = px.bar(
        imp_df,
        x="Importance",
        y="Parameter",
        orientation="h",
        height=380,
        title="Explainable AI: Which Sensor Parameter Drives Failure Risk Most?"
    )
    fig.update_yaxes(dtick=1)
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Upload Sensor Log CSV for Plant-Wide Anomaly Audit")
    uploaded = st.file_uploader("Upload telemetry CSV (e.g., ai4i2020.csv)", type=["csv"])
    if uploaded:
        batch_df = pd.read_csv(uploaded)
        req_cols = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
        if all(col in batch_df.columns for col in req_cols):
            batch_df["Temp_Diff"] = batch_df["Process temperature [K]"] - batch_df["Air temperature [K]"]
            batch_df["Power_W"] = batch_df["Torque [Nm]"] * (batch_df["Rotational speed [rpm]"] * 2 * 3.1416 / 60)
            features = req_cols + ["Temp_Diff", "Power_W"]

            batch_df["Failure Risk (%)"] = (model.predict_proba(batch_df[features])[:, 1] * 100).round(1)
            anomalies = batch_df[batch_df["Failure Risk (%)"] >= 50.0]

            st.write(f"Audit Complete: Flagged **{len(anomalies)}** high-risk machines out of {len(batch_df)} records.")
            st.dataframe(anomalies[["UDI", "Type", "Torque [Nm]", "Tool wear [min]", "Failure Risk (%)"]].head(25))
        else:
            st.error("CSV is missing required sensor columns.")
