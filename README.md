# SpaceX IPO Market Signal Analysis: CNN vs Logistic Regression

This project analyzes short-term market behavior following the SpaceX IPO using machine learning models applied to early-stage price data.

It compares a baseline statistical model (Logistic Regression) with a deep learning model (1D Convolutional Neural Network) to evaluate whether complex architectures can extract meaningful predictive signal from highly volatile, early-market financial data.

---

## Context: SpaceX IPO

The dataset used in this project is derived from early trading activity following the SpaceX IPO event.

This period is characterized by:

- High volatility
- Limited price history
- Rapid regime shifts
- Weak structural patterns

This makes it a challenging environment for predictive modeling.

---

## Price Trend (Post-IPO Movement)

![Price Trend](visuals/images/price_trend.png)

Shows early price discovery behavior following the SpaceX IPO, highlighting strong directional movement and regime instability.

---

## Objective

This project investigates:

- Whether short-term price movements after IPO events contain learnable patterns
- Whether nonlinear models outperform linear baselines in early-market conditions
- How predictive stability behaves under high volatility regimes

---

## Models Used

### 1. Logistic Regression (Baseline)

- Linear classification model
- Uses engineered features (moving averages, lagged values)
- Serves as a stability baseline

### 2. 1D Convolutional Neural Network (CNN)

- Processes sequential price data
- Designed to capture local temporal patterns
- Sensitive to short-term regime changes

---

## Feature Engineering

From raw OHLCV data, the following features are generated:

- Moving Averages:
  - MA_5
  - MA_10

- Lag Features:
  - close_lag_1
  - close_lag_5

- Target Variable:
  - Binary classification of next-step price movement

---

## Evaluation Metrics

Models are evaluated using:

- Accuracy
- F1 Score
- Recall
- Precision
- ROC-AUC
- Confusion Matrix

---

## Results Summary

### Logistic Regression

- Accuracy: ~0.55
- AUC: ~0.61
- Stable but limited predictive power

### CNN Model

- Accuracy: ~0.50–0.83 (varies across runs)
- AUC: ~0.33–0.77
- Exhibits unstable convergence behavior

In multiple runs, CNN outputs cluster around ~0.47 probability, indicating weak class separation under current feature representation.

---

## Key Observations

- Early IPO data is highly non-stationary
- Both models struggle to consistently outperform a weak baseline
- CNN sometimes collapses to near-constant probability outputs
- Logistic regression is more stable despite lower complexity
- Predictive signal appears weak at current feature resolution

---

## CNN Training Behavior

![CNN Predictions](visuals/images/training_history.png)

Model outputs cluster near ~0.5 probability, indicating weak class separation and limited learnable structure in current feature space.

---

## Conclusion

This project demonstrates that:

> Increasing model complexity does not guarantee improved performance in early-stage financial markets.

The SpaceX IPO dataset reflects:

- Rapid regime shifts
- High noise-to-signal ratio
- Limited short-term predictability

Under these conditions, both linear and nonlinear models show limited predictive capability.

---

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- TensorFlow / Keras
- Matplotlib
- Seaborn

---

## How to Run

```bash
pip install -r requirements.txt
python main.py
```
