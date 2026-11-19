"""
SignLearn - Dynamic Sign Trainer
----------------------------------
Trains a small 1D-convolutional network on the clips recorded by
collect_dynamic.py and exports it to TensorFlow Lite.

RUN (in the TRAINING venv, same one as train_model.py):
    python train_dynamic.py

INPUT:   dynamic_data/<label>/*.npy      (each clip is 30 x 126)
OUTPUT:  model_dynamic.tflite
         labels_dynamic.txt
         training_plot_dynamic.png

Why Conv1D and not LSTM? It converts to TFLite cleanly (LSTMs often need
extra "select ops"), trains fast on small datasets, and is plenty for
1.5 second hand-motion clips.
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split

from dynamic_config import SEQ_LEN, FEATURES, MAX_HANDS, DATA_DIR

AUG_COPIES = 5          # augmented copies made of every TRAINING clip
SEED = 42
rng = np.random.default_rng(SEED)
tf.random.set_seed(SEED)


def load_clips():
    labels = sorted(d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d)))
    X, y = [], []
    for idx, lab in enumerate(labels):
        for f in os.listdir(os.path.join(DATA_DIR, lab)):
            if not f.endswith(".npy"):
                continue
            clip = np.load(os.path.join(DATA_DIR, lab, f))
            if clip.shape != (SEQ_LEN, FEATURES):
                print(f"  skipping {lab}/{f}: shape {clip.shape} != {(SEQ_LEN, FEATURES)}")
                continue
            X.append(clip)
            y.append(idx)
    return np.array(X, dtype=np.float32), np.array(y), labels


def augment(clip):
    """Small random shift, scale and noise. Missing hands (all zeros) stay zero."""
    c = clip.reshape(SEQ_LEN, MAX_HANDS, 21, 3).copy()
    present = np.any(c != 0, axis=(2, 3), keepdims=True)           # (T, hands, 1, 1)

    shift = rng.uniform(-0.06, 0.06, size=(1, 1, 1, 2))            # move in x / y
    scale = rng.uniform(0.9, 1.1)                                  # closer / farther
    noise = rng.normal(0, 0.004, size=c.shape)

    c[..., :2] = (c[..., :2] - 0.5) * scale + 0.5 + shift
    c = c + noise
    c = np.where(present, c, 0.0)
    return c.reshape(SEQ_LEN, FEATURES).astype(np.float32)


def build_model(num_classes):
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(SEQ_LEN, FEATURES)),
        tf.keras.layers.Conv1D(64, 3, padding="same", activation="relu"),
        tf.keras.layers.Conv1D(64, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.Conv1D(128, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.Flatten(),                 # keeps time ORDER (up vs down, etc.)
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])


def main():
    if not os.path.isdir(DATA_DIR):
        print(f"No '{DATA_DIR}' folder found. Run collect_dynamic.py first.")
        return

    X, y, labels = load_clips()
    print(f"\nLoaded {len(X)} clips across {len(labels)} signs: {labels}")
    counts = np.bincount(y, minlength=len(labels))
    for lab, n in zip(labels, counts):
        print(f"  {lab}: {n} clips")

    if len(labels) < 2:
        print("Need at least 2 different signs to train.")
        return
    if counts.min() < 5:
        print("Each sign needs at least 5 clips (30+ recommended).")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)

    # Augment TRAINING clips only, so the test score stays honest.
    X_aug = [X_train]
    y_aug = [y_train]
    for _ in range(AUG_COPIES):
        X_aug.append(np.array([augment(c) for c in X_train]))
        y_aug.append(y_train)
    X_train = np.concatenate(X_aug)
    y_train = np.concatenate(y_aug)
    print(f"\nTraining on {len(X_train)} clips (with augmentation), testing on {len(X_test)}")

    model = build_model(len(labels))
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=60, batch_size=32, verbose=2,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True)],
    )

    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest accuracy: {acc*100:.1f}%")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    with open("model_dynamic.tflite", "wb") as f:
        f.write(tflite_model)
    with open("labels_dynamic.txt", "w") as f:
        f.write("\n".join(labels))
    print("Saved model_dynamic.tflite and labels_dynamic.txt")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(history.history["accuracy"], label="train")
    ax[0].plot(history.history["val_accuracy"], label="test")
    ax[0].set_title("Accuracy"); ax[0].legend()
    ax[1].plot(history.history["loss"], label="train")
    ax[1].plot(history.history["val_loss"], label="test")
    ax[1].set_title("Loss"); ax[1].legend()
    plt.tight_layout()
    plt.savefig("training_plot_dynamic.png")
    print("Saved training_plot_dynamic.png")


if __name__ == "__main__":
    main()
