"""
SignLearn - Train Sign Classifier
------------------------------------
Reads landmarks_data.csv (produced by collect_landmarks.py) and trains
a small neural network to classify hand signs from 21 MediaPipe hand
landmarks (63 coordinate values: x, y, z per landmark).

Exports the trained model to TensorFlow Lite (model.tflite) plus a
labels.txt file mapping class indices to sign names, ready to use in
your Flask backend or browser app.

INSTALL (run once):
    pip install tensorflow scikit-learn pandas numpy

RUN:
    python train_model.py

OUTPUT:
    model.tflite      - the trained, exported model
    labels.txt        - one label per line, in the same order the
                         model outputs predictions (index 0 = line 1)
    training_plot.png - accuracy/loss curves, useful for your report
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

CSV_PATH = "landmarks_data.csv"
MODEL_PATH = "model.tflite"
LABELS_PATH = "labels.txt"
PLOT_PATH = "training_plot.png"


def load_data():
    df = pd.read_csv(CSV_PATH)
    X = df.drop(columns=["label"]).values.astype("float32")
    y_raw = df["label"].values

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)

    return X, y, encoder.classes_


def build_model(input_dim, num_classes):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(history.history["accuracy"], label="train")
    axes[0].plot(history.history["val_accuracy"], label="val")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="train")
    axes[1].plot(history.history["val_loss"], label="val")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(PLOT_PATH)
    print(f"Saved training curves to {PLOT_PATH}")


def main():
    print("Loading data...")
    X, y, class_names = load_data()
    print(f"Loaded {len(X)} samples across {len(class_names)} signs: {list(class_names)}")

    if len(X) < 30:
        print("WARNING: Very little data. Consider collecting more samples "
              "(30-50+ per sign) before training for a reliable model.")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_model(input_dim=X.shape[1], num_classes=len(class_names))
    model.summary()

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True
    )

    print("\nTraining...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=16,
        callbacks=[early_stop],
        verbose=1,
    )

    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"\nFinal validation accuracy: {val_acc * 100:.1f}%")

    plot_history(history)

    # Export to TensorFlow Lite
    print("\nConverting to TensorFlow Lite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    with open(MODEL_PATH, "wb") as f:
        f.write(tflite_model)
    print(f"Saved {MODEL_PATH}")

    # Save labels in class index order
    with open(LABELS_PATH, "w") as f:
        for name in class_names:
            f.write(f"{name}\n")
    print(f"Saved {LABELS_PATH}")

    print("\nDone! Use model.tflite + labels.txt in your Flask app to run predictions.")


if __name__ == "__main__":
    main()