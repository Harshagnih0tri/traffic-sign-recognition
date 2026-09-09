"""
Run the trained model on a single image (or a random handful from the test set).

Usage:
    python scripts/predict.py path/to/sign.jpg
    python scripts/predict.py --random 5        # sample 5 random test images instead
"""

import argparse
import os
import random

import cv2
import numpy as np
from tensorflow import keras

from prepare_data import IMG_SIZE, load_class_names

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "models", "traffic_sign_cnn.keras")
DATA_DIR = os.path.join(ROOT, "data")


def preprocess(img_path):
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return img.astype("float32") / 255.0


def predict_one(model, names, img_path, true_class=None):
    x = np.expand_dims(preprocess(img_path), axis=0)
    probs = model.predict(x, verbose=0)[0]
    pred = int(np.argmax(probs))
    line = f"{os.path.basename(img_path):20s} -> [{pred:2d}] {names[pred]:45s} (confidence {probs[pred]:.3f})"
    if true_class is not None:
        mark = "OK" if pred == true_class else "WRONG"
        line += f"   true=[{true_class}] {names[true_class]}  [{mark}]"
    print(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", nargs="?", help="path to a single traffic sign image")
    parser.add_argument("--random", type=int, help="sample N random images from data/Test instead")
    args = parser.parse_args()

    model = keras.models.load_model(MODEL_PATH)
    names = load_class_names()

    if args.image:
        predict_one(model, names, args.image)
        return

    n = args.random or 5
    import pandas as pd
    test_csv = pd.read_csv(os.path.join(DATA_DIR, "Test.csv"))
    sample = test_csv.sample(n, random_state=random.randint(0, 10_000))
    for _, row in sample.iterrows():
        predict_one(model, names, os.path.join(DATA_DIR, row["Path"]), true_class=int(row["ClassId"]))


if __name__ == "__main__":
    main()
