# Overhead Image Classification: Data Preprocessing

Shared preprocessed data for the 11-class overhead image classifier.
**You do not need to run the preprocessing yourself.** Download `preprocessed.npz`
and load it as shown below, so that all four models train and are evaluated on exactly the same data.

## Download

Download `preprocessed.npz` here: **[https://drive.google.com/file/d/1hj4-Tx9tGdKoPFDl2eAe-lda7WKh7Cc9/view?usp=sharing]**

Put it in your project folder (next to your notebook or script).

## How to load it

```python
import numpy as np

data = np.load("preprocessed.npz")

X_train  = data["X_train"]    # training images (original + augmented copies)
y_train  = data["y_train"]    # training labels (numbers 0-10)
X_val    = data["X_val"]      # validation images
y_val    = data["y_val"]      # validation labels
X_test   = data["X_test"]     # test images (no labels)
test_ids = data["test_ids"]   # image_id of each test image, same order as X_test
classes  = data["classes"]    # classes is a list holding labels names: classes[3] -> 'farmland'

print(X_train.shape, y_train.shape)
print(X_val.shape, y_val.shape)
print(X_test.shape, test_ids.shape)
```

## What is inside

| Array | Shape | Description |
|-------|-------|-------------|
| `X_train` | (N, 64, 64, 3) | Training images, RGB, `float32`, values between 0 and 1 |
| `y_train` | (N,) | Class number of each training image |
| `X_val` | (N, 64, 64, 3) | Validation images (never augmented) |
| `y_val` | (N,) | Validation labels |
| `X_test` | (N, 64, 64, 3) | Test images (never augmented) |
| `test_ids` | (N,) | Test `image_id`s, in the same order as `X_test` |
| `classes` | (11,) | class names; the position in this list is the class number |

`X_train[i]` and `y_train[i]` always belong together. Don't shuffle one without the other
(Keras `model.fit(..., shuffle=True)` shuffles them together, so that is safe).

## Class numbers

| Number | Class |
|--------|-------|
| 0 | baseball_field |
| 1 | beach |
| 2 | dense_residential |
| 3 | farmland |
| 4 | forest |
| 5 | harbor |
| 6 | medium_residential |
| 7 | parking_lot |
| 8 | river |
| 9 | sparse_residential |
| 10 | storage_tanks |

Use `classes[predicted_number]` to turn a prediction back into the class name
(needed for `submission.csv`, which expects the exact names above).

## What the preprocessing does

1. **Load and check labels.** Read `labels.csv`, check for missing values and duplicate ids
   (11,476 labelled images, none missing, classes fairly balanced: 919 to 1,110 per class).
2. **Load images.** Read each image with OpenCV. Images that are missing or corrupted
   (`cv2.imread` returns `None`) are skipped (none were found).
   Convert BGR to RGB.
3. **Resize** every image to **64 x 64** so all images have the same size and training is faster.
4. **Normalize** by dividing by 255, so pixel values are between 0 and 1.
5. **Convert labels to numbers** (see the table above).
6. **Stratified train/validation split, 80% / 20%** (`random_state=42`),
   so both sets have the same class proportions.
7. **Data augmentation, training set only.** For each training image, one extra copy is made with
   random horizontal/vertical flips, a random rotation of 0/90/180/270 degrees, and a random brightness change
   (x0.8 to x1.2). The copy keeps the original label, so the training set is doubled.
   Validation and test images are **not** augmented.
8. **Test images** (from `test.csv`) get the same resize and normalization, without augmentation.
9. **Save everything** to `preprocessed.npz`.

Augmentation is done *after* the split so that no copy of a validation image is ever seen during training.

## Files

- `Preprocessing.py`: the script that created `preprocessed.npz` (for reference; no need to run it)
- `README.md`: this file
