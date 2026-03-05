import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from load_data import load_data


def main():
    df = load_data()

    # Features (inputs) and target (output)
    features = ["AT", "V", "AP", "RH"]
    target = "PE"

    X = df[features]
    y = df[target]

    # Split into train/test for evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Model: Random Forest Regression (strong baseline for tabular energy data)
    model = RandomForestRegressor(
        n_estimators=400,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Metrics
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print("\n✅ Power Output Prediction Model (Random Forest)")
    print(f"MAE:  {mae:.3f} MW")
    print(f"RMSE: {rmse:.3f} MW")
    print(f"R²:   {r2:.4f}")

    # Feature importance (engineering interpretation)
    importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
    print("\nTop Feature Importances:")
    print(importances)

    # Export dashboard-ready data
    dashboard = X_test.copy()
    dashboard["True_PE"] = y_test.values
    dashboard["Predicted_PE"] = y_pred
    dashboard["Error_PE"] = dashboard["Predicted_PE"] - dashboard["True_PE"]

    dashboard.to_csv("dashboard_data.csv", index=False)
    print("\n✅ Exported dashboard dataset → dashboard_data.csv")


if __name__ == "__main__":
    main()