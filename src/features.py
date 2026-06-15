import pandas as pd
import numpy as np


def extract_features():

    data = pd.read_csv("data/raw/raw_data.csv")

    if "Datetime" in data.columns:
        data["Datetime"] = pd.to_datetime(data["Datetime"], errors="coerce")

    # correct rolling windows
    data["MA_5"] = data["Close"].rolling(window=5).mean()
    data["MA_10"] = data["Close"].rolling(window=10).mean()

    # lag features
    data["close_lag_1"] = data["Close"].shift(1)
    data["close_lag_5"] = data["Close"].shift(5)

    # target (next-step direction)
    data["Target"] = (data["Close"].shift(-1) -
                      data["Close"] > 0.5).astype(int)

    # remove empty/invalid rows properly
    data = data.dropna(subset=[
        "MA_5",
        "MA_10",
        "close_lag_1",
        "close_lag_5",
        "Target",
        "Datetime"
    ])

    # reset index for clean downstream usage
    data = data.reset_index(drop=True)

    # save clean dataset
    data.to_csv("data/processed/feature_dataset.csv", index=False)


def cnn_features():

    data = pd.read_csv("data/raw/raw_data.csv")

    if "Datetime" in data.columns:
        data["Datetime"] = pd.to_datetime(data["Datetime"], errors="coerce")

    data["Target"] = (data["Close"].shift(-1) -
                      data["Close"] > 0.5).astype(int)

    data = data.dropna(subset=["Target", "Datetime"]).reset_index(drop=True)

    data.to_csv("data/processed/cnn_feature_dataset.csv", index=False)


print("Extracting features...")
extract_features()
cnn_features()
print("Features extracted and saved for both models.")
