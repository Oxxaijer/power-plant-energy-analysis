import os
import pandas as pd
import matplotlib.pyplot as plt
from load_data import load_data

# Folder where charts will be saved
OUTPUT_FOLDER = "assets"


def save_plot(filename):
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    path = os.path.join(OUTPUT_FOLDER, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def main():

    df = load_data()

    # 1 Temperature vs Power Output
    plt.figure()
    plt.scatter(df["AT"], df["PE"], s=8)
    plt.xlabel("Ambient Temperature (AT)")
    plt.ylabel("Net Electrical Output (PE)")
    plt.title("Temperature vs Power Output")
    save_plot("temperature_vs_power.png")

    # 2 Exhaust Vacuum vs Power
    plt.figure()
    plt.scatter(df["V"], df["PE"], s=8)
    plt.xlabel("Exhaust Vacuum (V)")
    plt.ylabel("Net Electrical Output (PE)")
    plt.title("Vacuum vs Power Output")
    save_plot("vacuum_vs_power.png")

    # 3 Correlation heatmap (simple bar version)
    corr = df.corr(numeric_only=True)["PE"].sort_values()

    plt.figure()
    plt.barh(corr.index, corr.values)
    plt.xlabel("Correlation with Power Output")
    plt.title("Feature Correlation with Power Output")
    save_plot("feature_correlation.png")

    # 4 Power Output distribution
    plt.figure()
    plt.hist(df["PE"], bins=30)
    plt.xlabel("Power Output (PE)")
    plt.ylabel("Frequency")
    plt.title("Distribution of Power Output")
    save_plot("power_distribution.png")

    print("Charts generated successfully")
    print("Saved in assets/ folder")


if __name__ == "__main__":
    main()