import pandas as pd

DATA_PATH = "data/Folds5x2_pp.xlsx"

def load_data():
    # load Excel dataset
    df = pd.read_excel(DATA_PATH)

    # rename columns for clarity
    df.columns = ["AT", "V", "AP", "RH", "PE"]

    return df


if __name__ == "__main__":
    df = load_data()

    print("Dataset Loaded Successfully")
    print("Shape:", df.shape)
    print("\nFirst 5 rows:")
    print(df.head())

    print("\nStatistics:")
    print(df.describe())