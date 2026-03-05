import pandas as pd
import streamlit as st

st.set_page_config(page_title="Power Plant Monitoring Dashboard", layout="wide")

st.title("Power Plant Energy Output Monitoring")
st.caption("Engineering data analysis + ML forecasting (Combined Cycle Power Plant dataset)")

# Load dashboard dataset produced by training
df = pd.read_csv("dashboard_data.csv")

# ----------------------------
# KPI row
# ----------------------------
st.subheader("Fleet / Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

mae = df["Error_PE"].abs().mean()
rmse = (df["Error_PE"] ** 2).mean() ** 0.5
avg_true = df["True_PE"].mean()
avg_pred = df["Predicted_PE"].mean()

col1.metric("MAE (MW)", f"{mae:.2f}")
col2.metric("RMSE (MW)", f"{rmse:.2f}")
col3.metric("Avg True PE (MW)", f"{avg_true:.2f}")
col4.metric("Avg Predicted PE (MW)", f"{avg_pred:.2f}")

st.divider()

# ----------------------------
# Filters (simulate operational ranges)
# ----------------------------
st.subheader("Operational Filters")

c1, c2, c3, c4 = st.columns(4)

at_min, at_max = float(df["AT"].min()), float(df["AT"].max())
v_min, v_max = float(df["V"].min()), float(df["V"].max())
ap_min, ap_max = float(df["AP"].min()), float(df["AP"].max())
rh_min, rh_max = float(df["RH"].min()), float(df["RH"].max())

AT = c1.slider("AT — Ambient Temperature", at_min, at_max, (at_min, at_max))
V = c2.slider("V — Exhaust Vacuum", v_min, v_max, (v_min, v_max))
AP = c3.slider("AP — Ambient Pressure", ap_min, ap_max, (ap_min, ap_max))
RH = c4.slider("RH — Relative Humidity", rh_min, rh_max, (rh_min, rh_max))

filtered = df[
    (df["AT"].between(AT[0], AT[1])) &
    (df["V"].between(V[0], V[1])) &
    (df["AP"].between(AP[0], AP[1])) &
    (df["RH"].between(RH[0], RH[1]))
].copy()

st.write(f"Rows after filter: {len(filtered)}")

st.divider()

# ----------------------------
# Forecast monitoring
# ----------------------------
st.subheader("Forecast Monitoring")

left, right = st.columns([1.2, 1])

with left:
    st.write("Predicted vs True Output (sample of filtered rows)")
    st.line_chart(filtered[["True_PE", "Predicted_PE"]].head(120))

with right:
    st.write("Absolute error distribution (MW)")
    abs_err = filtered["Error_PE"].abs().round(2)
    st.bar_chart(abs_err.value_counts().sort_index().head(25))

st.divider()

# ----------------------------
# Engineering insights panel
# ----------------------------
st.subheader("Engineering Insight Summary")

# quick insight: temperature impact
avg_pe_low_temp = filtered[filtered["AT"] <= filtered["AT"].median()]["Predicted_PE"].mean() if len(filtered) else 0
avg_pe_high_temp = filtered[filtered["AT"] > filtered["AT"].median()]["Predicted_PE"].mean() if len(filtered) else 0

if len(filtered) > 0:
    st.info(
        f"Temperature has the strongest influence on output in this dataset. "
        f"Within your filtered range, predicted average output is "
        f"{avg_pe_low_temp:.2f} MW at lower temperatures vs {avg_pe_high_temp:.2f} MW at higher temperatures."
    )
else:
    st.warning("No rows match the current filter ranges. Expand the sliders to see results.")

st.divider()

# ----------------------------
# Table + Downloads
# ----------------------------
st.subheader("Filtered Results Table")
st.dataframe(filtered.head(300), use_container_width=True)

st.download_button(
    label="Download Filtered Results (CSV)",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name="filtered_power_output_predictions.csv",
    mime="text/csv"
)

st.download_button(
    label="Download Full Dashboard Dataset (CSV)",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="dashboard_data.csv",
    mime="text/csv"
)

st.caption(
    "Note: This is a demonstration project using benchmark data. "
    "In real deployments, models are validated under site-specific constraints and operational safety requirements."
)