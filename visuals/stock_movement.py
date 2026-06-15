import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def load_spx():

    df = pd.read_csv("data/processed/feature_dataset.csv")

    if "Datetime" in df.columns:
        df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
        df = df.sort_values("Datetime")

    df = df.dropna(subset=["Close", "Open", "MA_5", "MA_10"])

    plt.figure(figsize=(14, 6))

    sns.lineplot(data=df, x="Datetime", y="Close", label="Close")
    sns.lineplot(data=df, x="Datetime", y="Open", label="Open")
    sns.lineplot(data=df, x="Datetime", y="MA_5", label="MA_5")
    sns.lineplot(data=df, x="Datetime", y="MA_10", label="MA_10")

    plt.title("Price Trend")
    plt.xlabel("Time")
    plt.ylabel("Price")

    plt.xticks(rotation=45)
    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    plt.savefig("visuals/images/price_trend.png", dpi=300)
    plt.show()


print("Loading SPX movements...")
load_spx()
print("Movement chart successfully saved.")
