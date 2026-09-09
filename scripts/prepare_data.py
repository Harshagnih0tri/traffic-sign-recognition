"""
Data loading & preprocessing for the German Traffic Sign Recognition Benchmark (GTSRB).

The raw dataset (not committed to this repo - see README for the download link) is
expected to sit under data/ as:

    data/Train/<class_id>/*.png   (39,209 images, one folder per class, 0-42)
    data/Test/*.png                (12,630 held-out benchmark images)
    data/Train.csv, data/Test.csv  (Width,Height,Roi.*,ClassId,Path columns)
    data/Meta/*.png                 (one reference sign image per class)

This module resizes every image to IMG_SIZE x IMG_SIZE, scales pixels to [0, 1],
and returns numpy arrays ready for Keras. Train.csv is split into train/validation
here (stratified by class) rather than shipping a pre-split "myData"-style folder -
that way anyone who re-downloads the raw Kaggle dataset can reproduce the split.
"""

import os
import numpy as np
import pandas as pd
import cv2
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

IMG_SIZE = 32
NUM_CLASSES = 43
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def _load_split(csv_name, limit_per_class=None):
    """Load images listed in a GTSRB csv file (Train.csv or Test.csv)."""
    df = pd.read_csv(os.path.join(DATA_DIR, csv_name))

    if limit_per_class is not None and "ClassId" in df.columns:
        df = (
            df.groupby("ClassId", group_keys=False)
            .apply(lambda g: g.sample(min(len(g), limit_per_class), random_state=42))
            .reset_index(drop=True)
        )

    images, labels = [], []
    for _, row in df.iterrows():
        img_path = os.path.join(DATA_DIR, row["Path"])
        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        images.append(img)
        labels.append(int(row["ClassId"]))

    return np.array(images, dtype="float32") / 255.0, np.array(labels)


def load_train_val(val_size=0.2, limit_per_class=None, seed=42):
    """Returns (x_train, y_train, x_val, y_val), one-hot encoded, stratified by class."""
    x, y = _load_split("Train.csv", limit_per_class=limit_per_class)
    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=val_size, random_state=seed, stratify=y
    )
    return (
        x_train,
        to_categorical(y_train, NUM_CLASSES),
        x_val,
        to_categorical(y_val, NUM_CLASSES),
    )


def load_test(limit_per_class=None):
    """Returns (x_test, y_test) - the official disjoint 12,630-image GTSRB test set."""
    x, y = _load_split("Test.csv", limit_per_class=limit_per_class)
    return x, to_categorical(y, NUM_CLASSES)


def load_class_names():
    """Class id -> human readable sign name, from the standard GTSRB label mapping."""
    names = {
        0: "Speed limit (20km/h)", 1: "Speed limit (30km/h)", 2: "Speed limit (50km/h)",
        3: "Speed limit (60km/h)", 4: "Speed limit (70km/h)", 5: "Speed limit (80km/h)",
        6: "End of speed limit (80km/h)", 7: "Speed limit (100km/h)", 8: "Speed limit (120km/h)",
        9: "No passing", 10: "No passing for vehicles over 3.5 metric tons",
        11: "Right-of-way at the next intersection", 12: "Priority road", 13: "Yield",
        14: "Stop", 15: "No vehicles", 16: "Vehicles over 3.5 metric tons prohibited",
        17: "No entry", 18: "General caution", 19: "Dangerous curve to the left",
        20: "Dangerous curve to the right", 21: "Double curve", 22: "Bumpy road",
        23: "Slippery road", 24: "Road narrows on the right", 25: "Road work",
        26: "Traffic signals", 27: "Pedestrians", 28: "Children crossing",
        29: "Bicycles crossing", 30: "Beware of ice/snow", 31: "Wild animals crossing",
        32: "End of all speed and passing limits", 33: "Turn right ahead",
        34: "Turn left ahead", 35: "Ahead only", 36: "Go straight or right",
        37: "Go straight or left", 38: "Keep right", 39: "Keep left",
        40: "Roundabout mandatory", 41: "End of no passing",
        42: "End of no passing by vehicles over 3.5 metric tons",
    }
    return names


CACHE_PATH = os.path.join(DATA_DIR, "..", "cache", "gtsrb_arrays.npz")


def load_cached(force_rebuild=False):
    """Load train/val/test arrays from a local .npz cache, building it on first run.

    Re-reading and resizing 39k+12.6k PNGs from disk every time a script starts is
    slow, so we cache the processed numpy arrays once (this cache is git-ignored,
    same as the raw images - see .gitignore).
    """
    if not force_rebuild and os.path.exists(CACHE_PATH):
        data = np.load(CACHE_PATH)
        return (
            data["x_train"], data["y_train"],
            data["x_val"], data["y_val"],
            data["x_test"], data["y_test"],
        )

    x_train, y_train, x_val, y_val = load_train_val()
    x_test, y_test = load_test()

    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    np.savez_compressed(
        CACHE_PATH,
        x_train=x_train, y_train=y_train,
        x_val=x_val, y_val=y_val,
        x_test=x_test, y_test=y_test,
    )
    return x_train, y_train, x_val, y_val, x_test, y_test


if __name__ == "__main__":
    x_train, y_train, x_val, y_val, x_test, y_test = load_cached()
    print("train:", x_train.shape, y_train.shape)
    print("val:  ", x_val.shape, y_val.shape)
    print("test: ", x_test.shape, y_test.shape)
