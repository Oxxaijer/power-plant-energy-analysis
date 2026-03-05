import os
import pandas as pd
import matplotlib.pyplot as plt

def main():
    df = pd.read_csv("dashboard_data.csv")

    os.makedirs("assets", exist_ok=True)

    # Scatter: predicted vs true
    plt.figure()
    plt.scatter(df["True_PE"], df["Predicted_PE"], s=10)
    plt.xlabel("True Power Output (PE)")
    plt.ylabel("Predicted Power Output (PE)")
    plt.title("Predicted vs True Power Output")
    plt.tight_layout()
    plt.savefig("assets/pred_vs_true_power.png", dpi=200)
    plt.close()

    print("✅ Saved: assets/pred_vs_true_power.png")

if __name__ == "__main__":
    main()