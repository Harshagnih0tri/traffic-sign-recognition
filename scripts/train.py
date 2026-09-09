"""
Train a CNN traffic-sign classifier on GTSRB.

Two stages, both requested explicitly as follow-ups in the original exploratory
notebook ("Homework": try keras-tuner for filters/kernel size/activation/units,
and try batch_size=128 with 30 epochs + early stopping):

  1. A bounded keras-tuner RandomSearch over the conv/dense architecture to pick
     reasonable hyperparameters instead of guessing them by hand.
  2. A final training run of the best architecture with batch_size=128, up to
     30 epochs, and EarlyStopping on val_loss.

Usage:
    python scripts/train.py               # tuner search + final training
    python scripts/train.py --skip-tuner  # use DEFAULT_HP below, skip the search
"""

import argparse
import json
import os
import time

import numpy as np
import keras_tuner as kt
import tensorflow as tf
from keras.callbacks import EarlyStopping
from keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    MaxPooling2D,
)
from keras.models import Sequential

from prepare_data import NUM_CLASSES, load_cached

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "models", "traffic_sign_cnn.keras")
TUNER_DIR = os.path.join(ROOT, "cache", "keras_tuner")
BEST_HP_PATH = os.path.join(ROOT, "models", "best_hyperparameters.json")

# Fallback architecture if --skip-tuner is used (roughly the tuner's usual pick).
DEFAULT_HP = {
    "filters_1": 32, "kernel_size_1": 3, "activation_1": "relu",
    "filters_2": 64, "dropout_1": 0.2,
    "dense_units": 256, "dropout_2": 0.4, "learning_rate": 1e-3,
}


def build_model(hp):
    model = Sequential()
    model.add(Conv2D(
        hp.Int("filters_1", 16, 64, step=16),
        (hp.Choice("kernel_size_1", [3, 5]),) * 2,
        activation=hp.Choice("activation_1", ["relu", "tanh"]),
        input_shape=(32, 32, 3),
    ))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2, 2)))
    model.add(Dropout(hp.Float("dropout_1", 0.1, 0.4, step=0.1)))

    model.add(Conv2D(hp.Int("filters_2", 32, 128, step=32), (3, 3), activation="relu"))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2, 2)))

    model.add(Flatten())
    model.add(Dense(hp.Int("dense_units", 128, 512, step=128), activation="relu"))
    model.add(Dropout(hp.Float("dropout_2", 0.2, 0.5, step=0.1)))
    model.add(Dense(NUM_CLASSES, activation="softmax"))

    lr = hp.Float("learning_rate", 1e-4, 1e-2, sampling="log")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_from_hp_dict(hp_values):
    """Build the same architecture as build_model(), but from a plain dict of
    fixed values instead of a live HyperParameters search object."""
    hp = kt.HyperParameters()
    for k, v in hp_values.items():
        hp.values[k] = v
    return build_model(hp)


def run_tuner_search(x_train, y_train, x_val, y_val, max_trials=5, search_epochs=6):
    tuner = kt.RandomSearch(
        build_model,
        objective="val_accuracy",
        max_trials=max_trials,
        directory=TUNER_DIR,
        project_name="gtsrb_cnn",
        overwrite=True,
    )
    stop_early = EarlyStopping(monitor="val_loss", patience=2)
    tuner.search(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=search_epochs,
        batch_size=128,
        callbacks=[stop_early],
        verbose=2,
    )
    best_hp = tuner.get_best_hyperparameters(num_trials=1)[0]
    return best_hp.values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-tuner", action="store_true")
    parser.add_argument("--max-trials", type=int, default=5)
    parser.add_argument("--search-epochs", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    print("Loading cached GTSRB arrays...")
    x_train, y_train, x_val, y_val, x_test, y_test = load_cached()
    print(f"train={x_train.shape} val={x_val.shape} test={x_test.shape}")

    if args.skip_tuner:
        hp_values = DEFAULT_HP
        print("Skipping tuner search, using DEFAULT_HP:", hp_values)
    else:
        print(f"\nRunning keras-tuner RandomSearch "
              f"({args.max_trials} trials x up to {args.search_epochs} epochs)...")
        t0 = time.time()
        hp_values = run_tuner_search(
            x_train, y_train, x_val, y_val,
            max_trials=args.max_trials, search_epochs=args.search_epochs,
        )
        print(f"Tuner search done in {time.time() - t0:.0f}s. Best hyperparameters:")
        print(json.dumps(hp_values, indent=2))

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(BEST_HP_PATH, "w") as f:
        json.dump(hp_values, f, indent=2)

    print(f"\nFinal training: batch_size={args.batch_size}, up to {args.epochs} epochs, "
          f"early stopping on val_loss (patience=5)...")
    model = build_from_hp_dict(hp_values)
    model.summary()

    early_stop = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    t0 = time.time()
    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[early_stop],
        verbose=2,
    )
    train_time = time.time() - t0
    print(f"Final training took {train_time:.0f}s over {len(history.history['loss'])} epochs")

    model.save(MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nHeld-out GTSRB test set: loss={test_loss:.4f} accuracy={test_acc:.4f}")

    with open(os.path.join(ROOT, "models", "training_summary.json"), "w") as f:
        json.dump({
            "hyperparameters": hp_values,
            "epochs_run": len(history.history["loss"]),
            "batch_size": args.batch_size,
            "train_time_seconds": round(train_time, 1),
            "test_loss": float(test_loss),
            "test_accuracy": float(test_acc),
            "final_val_accuracy": float(history.history["val_accuracy"][-1]),
        }, f, indent=2)


if __name__ == "__main__":
    main()
