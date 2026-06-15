from sklearn.linear_model import LogisticRegression
import pandas as pd
import pickle


def train_logistic():

    data = pd.read_csv("data/processed/feature_dataset.csv")

    data.dropna()

    X = data.drop(columns=["Datetime", "Target"]).values
    y = data["Target"].values

    split_index = int(len(X) * 0.8)
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]

    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    with open('models/logistic_regression_model.pkl', 'wb') as file:
        pickle.dump(model, file)

    with open('test_data/x_test.pkl', 'wb') as file:
        pickle.dump(X_test, file)

    with open('test_data/y_test.pkl', 'wb') as file:
        pickle.dump(y_test, file)


print("Training the logistic regression model...")
train_logistic()
print("Logistic regression model training completed.")
