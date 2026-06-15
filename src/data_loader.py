import yfinance as yf


def load_data():
    """Loads the raw data used for the CNN model and the feature engineering for XGBoost."""

    data = yf.download("SPCX", period="1d",
                       interval="5m", progress=False)
    data.to_csv("data/raw/raw_data.csv")


print("Loading raw data...")
load_data()
print("Raw data loaded and saved to raw_data.csv!")
