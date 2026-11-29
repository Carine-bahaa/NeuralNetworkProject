import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

IMG_SIZE = 64
VALIDATION_SPLIT = 0.2
SEED = 42

np.random.seed(SEED)

#load labels
df = pd.read_csv("Data/labels.csv")

print("Number of rows:", len(df))
print("Missing values:\n", df.isnull().sum())
print("Images per class:\n", df["label"].value_counts())

df = df.dropna()                          # drop rows with missing values
df = df.drop_duplicates("image_id")       # drop repeated id

#load images
def load_images(folder,img_ids):
    images,good_img_ids = [],[]
    for img_id in img_ids:
        img = cv2.imread(f"{folder}/{img_id}.jpg")
        if img is None: # if image id is in the lables.csv file but it is not mapped to any existing image (missing / corrupted) then we skip it
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # convert to RGB
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))  # resize to image 64 x 64
        images.append(img)
        good_img_ids.append(img_id)
    print(f"{folder}: loaded {len(good_img_ids)}, skipped {len(img_ids) - len(good_img_ids)}")
    return np.array(images),good_img_ids

X,good_img_ids = load_images("Data/data",df["image_id"])
X = X.astype("float32") / 255.0  # normalize using division by maximum pixel value
df = df[df["image_id"].isin(good_img_ids)] # only keep the images with good id (not missing or corrupted)

#convert labels into numbers
classes = sorted(df["label"].unique())
label_to_number = {}
for i in range(len(classes)):
    name = classes[i]
    label_to_number[name] = i
print(label_to_number)

Y = df["label"].map(label_to_number).values   # one number/label for each image

#split data into train and validation (80/20 split)
X_train, X_val, Y_train, Y_val = train_test_split(X, Y, test_size=VALIDATION_SPLIT, stratify=Y, random_state=SEED)
print("Train:", X_train.shape, " Validation:", X_val.shape)

#augmentation of training images so models can train better
def augmentation(images):
    # Random flips / 90 degree rotations / brightness change
    out = []
    for img in images:
        if np.random.rand() < 0.5:
            img = np.fliplr(img)                           # horizontal flip
        if np.random.rand() < 0.5:
            img = np.flipud(img)                           # vertical flip
        img = np.rot90(img, np.random.randint(0, 4))       # rotate 0/90/180/270
        img = np.clip(img * np.random.uniform(0.8, 1.2), 0, 1)   # brightness
        out.append(img)
    return np.array(out, dtype="float32")

X_train = np.concatenate([X_train, augmentation(X_train)])
Y_train = np.concatenate([Y_train, Y_train])
print("Train after augmentation:", X_train.shape)

#load test files and normalize using pixel maximum value
test_df = pd.read_csv("Data/test.csv")
X_test, test_ids = load_images("Data/test", test_df["image_id"])
X_test = X_test.astype("float32") / 255.0

#save everything so all models use the same data
np.savez_compressed(
    "preprocessed.npz",
    X_train=X_train, y_train=Y_train,
    X_val=X_val, y_val=Y_val,
    X_test=X_test, test_ids=np.array(test_ids),
    classes=np.array(classes),
)
print("Saved preprocessed.npz")

plt.figure(figsize=(14, 6))
for i, name in enumerate(classes):
    idx = np.where(Y_train == i)[0][0]
    plt.subplot(3, 4, i + 1)
    plt.imshow(X_train[idx])
    plt.title(name, fontsize=9)
    plt.axis("off")
plt.tight_layout()
plt.show()




