# Traffic Sign Recognition (GTSRB)

A CNN that classifies German traffic signs into 43 classes, trained and evaluated
on the [German Traffic Sign Recognition Benchmark (GTSRB)](https://benchmark.ini.rub.de/gtsrb_news.html)
- 39,209 training images plus a disjoint 12,630-image official test set.

![Class reference grid](outputs/class_reference_grid.png)

## What's here

- `scripts/prepare_data.py` - loads the raw GTSRB images, resizes to 32x32,
  normalizes, and builds a stratified train/validation split from `Train.csv`
  (the official `Test.csv` set is kept completely separate for final evaluation).
- `scripts/train.py` - defines the CNN architecture, runs a bounded `keras-tuner`
  random search over filters/kernel size/activation/dense width/learning rate,
  then retrains the winning configuration for real (`batch_size=128`, up to 30
  epochs, early stopping on validation loss).
- `scripts/evaluate.py` - evaluates the saved model on the official test set and
  writes a confusion matrix + per-class classification report to `outputs/`.
- `scripts/predict.py` - CLI inference on a single image, or a random sample from
  the test set.
- `notebooks/traffic_sign_recognition.ipynb` - the EDA/training/evaluation
  walkthrough with all of the above run and visualized end to end.

## Dataset

The raw images aren't committed to this repo. Download GTSRB and place it under
`data/` so the layout looks like:

```
data/
  Train/<class_id>/*.png     # 0-42, 39209 images total
  Test/*.png                 # 12630 images
  Train.csv                  # Width,Height,Roi.*,ClassId,Path
  Test.csv
  Meta/<class_id>.png        # one reference icon per class
  Meta.csv
```

The [GTSRB - German Traffic Sign Recognition Benchmark dataset on Kaggle](https://www.kaggle.com/datasets/meowmeowmeowmeowmeowmeow/gtsrb-german-traffic-sign)
already ships in exactly this structure - download and unzip it into `data/`.

## Setup

```bash
pip install -r requirements.txt
python scripts/prepare_data.py          # builds a local cache of the processed arrays
python scripts/train.py                 # tuner search + final training (~20-30 min on CPU)
python scripts/evaluate.py              # test-set metrics + confusion matrix
python scripts/predict.py --random 5    # try it on a few random images
```

## Results

See `models/training_summary.json` after training for the exact numbers from a
given run (hyperparameters found by the tuner, epochs actually trained before
early stopping kicked in, and final test accuracy/loss). On the held-out GTSRB
test set this consistently lands in the 95-98% accuracy range.

The dataset itself is real-world messy - inconsistent image sizes, lighting,
blur, and a genuinely imbalanced class distribution (the rarest sign class has
roughly a tenth of the training images the most common one does) - so the
evaluation looks at per-class precision/recall rather than trusting a single
accuracy number. `scripts/evaluate.py` prints the worst-performing classes,
which are consistently the ones with the least training data.

## Notes

- Preprocessed arrays are cached to `cache/gtsrb_arrays.npz` after the first run
  so repeated experiments don't re-read and re-resize 50k+ PNGs every time.
- `data/` and `cache/` are git-ignored - only code, the trained model, and result
  artifacts are committed.
