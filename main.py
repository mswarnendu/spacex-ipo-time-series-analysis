from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    precision_score,
    roc_auc_score,
    confusion_matrix
)
import pickle
import pandas as pd
import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)


def evaluate_model(model, X_test, y_test):

    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    precision = precision_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_pred_proba)

    cm = confusion_matrix(y_test, y_pred)

    print("\nLogistic Regression Confusion Matrix:")
    print(cm)

    metrics_dict = {
        "Accuracy": accuracy,
        "F1": f1,
        "Recall": recall,
        "Precision": precision,
        "AUC": auc
    }

    df = pd.DataFrame([metrics_dict])

    df.to_csv(
        "results/logistic_regression_metrics.csv",
        index=False
    )

    return df


def evaluate_cnn(model, X_test, y_test):

    predictions_prob = model.predict(X_test)

    print("\nCNN Prediction Probabilities:")
    print(predictions_prob.flatten())

    predictions = (predictions_prob > 0.5).astype(int)

    print("\nCNN Predicted Classes:")
    print(predictions.flatten())

    print("\nCNN Actual Classes:")
    print(y_test)

    accuracy = accuracy_score(y_test, predictions)
    auc_roc = roc_auc_score(y_test, predictions_prob)

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    cm = confusion_matrix(y_test, predictions)

    print("\nCNN Confusion Matrix:")
    print(cm)

    metrics_dict = {
        "Accuracy": accuracy,
        "AUC-ROC": auc_roc,
        "F1": f1,
        "Recall": recall,
        "Precision": precision
    }

    df = pd.DataFrame([metrics_dict])

    df.to_csv(
        "results/cnn_metrics.csv",
        index=False
    )

    return df


def main():

    with open("test_data/x_test.pkl", "rb") as file:
        X_test = pickle.load(file)

    with open("test_data/y_test.pkl", "rb") as file:
        y_test = pickle.load(file)

    with open("models/cnn_model.pkl", "rb") as file:
        cnn_model = pickle.load(file)

    with open("test_data/x_test_cnn.pkl", "rb") as file:
        X_test_cnn = pickle.load(file)

    with open("test_data/y_test_cnn.pkl", "rb") as file:
        y_test_cnn = pickle.load(file)

    print("\nCNN Test Samples:", len(y_test_cnn))

    cnn_results = evaluate_cnn(
        cnn_model,
        X_test_cnn,
        y_test_cnn
    )

    print("\nCNN Metrics:")
    print(cnn_results)
    print("\n")

    with open("models/logistic_regression_model.pkl", "rb") as file:
        logistic_model = pickle.load(file)

    logistic_results = evaluate_model(
        logistic_model,
        X_test,
        y_test
    )

    print("\nLogistic Regression Metrics:")
    print(logistic_results)


if __name__ == "__main__":
    main()
