from sklearn.utils import class_weight
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from tensorflow.keras.models import Sequential
from tensorflow.keras.regularizers import l2
import numpy as np
import pandas as pd
import pickle
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'


def train_cnn(X_train, Y_train, sequence_length, num_features):
    model = Sequential([
        Conv1D(filters=8, kernel_size=3, activation='relu',
               kernel_regularizer=l2(0.01),
               input_shape=(sequence_length, num_features)),
        MaxPooling1D(pool_size=2),
        Flatten(),
        Dense(16, activation='relu', kernel_regularizer=l2(0.01)),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy',
                  metrics=['accuracy'])

    weights = class_weight.compute_class_weight(
        'balanced', classes=np.unique(Y_train), y=Y_train)
    class_weight_dict = dict(enumerate(weights))

    history = model.fit(
        X_train, Y_train,
        epochs=40,
        batch_size=16,
        validation_split=0.2,
        class_weight=class_weight_dict,
        verbose=1
    )

    df = pd.DataFrame(history.history)
    df.to_csv("results/training_log.csv", index=False)

    os.makedirs("models", exist_ok=True)
    with open("models/cnn_model.pkl", 'wb') as f:
        pickle.dump(model, f)

    return model


data = pd.read_csv("data/processed/cnn_feature_dataset.csv")

X = data.drop(columns=["Datetime", "Target"]).values
y = data["Target"].values

split_index = int(len(X) * 0.8)
X_train_raw = X[:split_index]
y_train_raw = y[:split_index]
X_test_raw = X[split_index:]
y_test_raw = y[split_index:]

scaler = MinMaxScaler(feature_range=(0, 1))
X_train_scaled = scaler.fit_transform(X_train_raw)
X_test_scaled = scaler.transform(X_test_raw)

lookback = 5

X_scenes_train = []
Y_scenes_train = []
for i in range(len(X_train_scaled) - lookback):
    X_scenes_train.append(X_train_scaled[i: i + lookback])
    Y_scenes_train.append(y_train_raw[i + lookback])

X_train_cnn = np.array(X_scenes_train)
Y_train_cnn = np.array(Y_scenes_train)

X_scenes_test = []
Y_scenes_test = []
for i in range(len(X_test_scaled) - lookback):
    X_scenes_test.append(X_test_scaled[i: i + lookback])
    Y_scenes_test.append(y_test_raw[i + lookback])

X_test_cnn = np.array(X_scenes_test)
Y_test_cnn = np.array(Y_scenes_test)

print("Starting scaled CNN training loop...")
trained_model = train_cnn(X_train_cnn, Y_train_cnn,
                          lookback, X_train_cnn.shape[2])
print("Finished training CNN model.")

predictions_prob = trained_model.predict(X_test_cnn)
predictions = (predictions_prob > 0.5).astype(int)

with open("test_data/x_test_cnn.pkl", 'wb') as f:
    pickle.dump(X_test_cnn, f)

with open("test_data/y_test_cnn.pkl", 'wb') as f:
    pickle.dump(Y_test_cnn, f)
