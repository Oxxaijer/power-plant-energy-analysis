# Power Plant Energy Output Analysis & Forecasting

## Overview

This project analyses operational data from a **Combined Cycle Power Plant** and builds a machine learning model to **predict net electrical power output (PE)** based on ambient conditions.

It demonstrates an engineering-focused workflow:
- Data loading and validation
- Exploratory analysis with visual insight
- Regression modelling and evaluation
- Monitoring-style dashboard for operational use

Dataset: **UCI Combined Cycle Power Plant Dataset**  
Features: Ambient Temperature (AT), Exhaust Vacuum (V), Ambient Pressure (AP), Relative Humidity (RH)  
Target: Net Electrical Output (PE)

---

## Key Results

A Random Forest regression model was trained to predict power output.

**Model Performance (Test Split):**
- **MAE:** 2.316 MW  
- **RMSE:** 3.228 MW  
- **R²:** 0.9641  

**Feature Importance (Model):**
- AT (Ambient Temperature) is the dominant driver of power output in this dataset.

---

## Quick Start (Dashboard)

Run the interactive monitoring dashboard locally:

```bash
python3 -m streamlit run app.py
```

Open: `http://localhost:8501`

The dashboard provides:
- KPI summary (MAE, RMSE, average output)
- Operational filters (AT, V, AP, RH)
- Predicted vs True monitoring charts
- Error distribution view
- CSV export (filtered results + full dataset)

---

## Visual Analysis

### Temperature vs Power Output
![Temperature vs Power Output](assets/temperature_vs_power.png)

### Exhaust Vacuum vs Power Output
![Vacuum vs Power Output](assets/vacuum_vs_power.png)

### Feature Correlation with Power Output
![Feature Correlation](assets/feature_correlation.png)

### Power Output Distribution
![Power Distribution](assets/power_distribution.png)

### Predicted vs True Power Output
![Predicted vs True Power](assets/pred_vs_true_power.png)

---

## Project Structure

```
power-plant-energy-analysis
│
├── assets
│   ├── temperature_vs_power.png
│   ├── vacuum_vs_power.png
│   ├── feature_correlation.png
│   ├── power_distribution.png
│   └── pred_vs_true_power.png
│
├── data
│   └── Folds5x2_pp.xlsx
│
├── src
│   ├── load_data.py
│   ├── make_charts.py
│   ├── train_model.py
│   └── evaluate_model.py
│
├── app.py
├── dashboard_data.csv
└── README.md
```

---

## Installation

Install dependencies:

```bash
python3 -m pip install pandas numpy scikit-learn matplotlib streamlit openpyxl
```

---

## How to Run

1) Load and validate the dataset:

```bash
python3 src/load_data.py
```

2) Generate charts:

```bash
python3 src/make_charts.py
```

3) Train the model and export dashboard data:

```bash
python3 src/train_model.py
```

4) Generate predicted vs true plot:

```bash
python3 src/evaluate_model.py
```

5) Run the dashboard:

```bash
python3 -m streamlit run app.py
```

---

## Notes

This is a demonstration project using benchmark data. In real power plant deployments, thresholds and models are validated using site-specific constraints, operational safety requirements, and long-term monitoring.

---

## Author

**Jerry Ossai Chukwunedu**  
