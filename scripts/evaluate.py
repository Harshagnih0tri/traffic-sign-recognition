"""
Evaluate the saved model on the official GTSRB test set and save a confusion
matrix + classification report to outputs/.

Usage:
    python scripts/evaluate.py
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from tensorflow import keras

from prepare_data import load_cached, load_class_names

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "models", "traffic_sign_cnn.keras")
OUT_DIR = os.path.join(ROOT, "outputs")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    model = keras.models.load_model(MODEL_PATH)
    _, _, _, _, x_test, y_test = load_cached()

    y_pred_probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)

    report = classification_report(y_true, y_pred, output_dict=True)
    with open(os.path.join(OUT_DIR, "classification_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(classification_report(y_true, y_pred))

    fig, ax = plt.subplots(figsize=(14, 14))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, colorbar=False)
    ax.set_title("Confusion matrix - GTSRB test set (43 classes)")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"), dpi=150)
    print(f"Saved confusion matrix to {OUT_DIR}/confusion_matrix.png")

    # which classes does the model actually struggle with?
    names = load_class_names()
    per_class_acc = {
        cid: report[str(cid)]["recall"] for cid in range(43) if str(cid) in report
    }
    worst = sorted(per_class_acc.items(), key=lambda kv: kv[1])[:5]
    print("\nWorst-performing classes:")
    for cid, acc in worst:
        print(f"  [{cid:2d}] {names[cid]:45s} recall={acc:.3f}")


if __name__ == "__main__":
    main()
