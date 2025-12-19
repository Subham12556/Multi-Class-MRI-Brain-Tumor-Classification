# ================================================================
# EfficientNet-B1 Brain Tumor Classification (With Charts + Saving)
# ================================================================

import os, glob, gc, time, pickle, warnings, random
warnings.filterwarnings("ignore")
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

import numpy as np
import tensorflow as tf
import h5py, cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, average_precision_score, log_loss
)
import matplotlib.pyplot as plt
import seaborn as sns

# ================================================================
# PATHS & SETTINGS
# ================================================================

DATA_DIR = "/kaggle/input/mat-file-brain-tumor/dataset/data"

SAVE_MODEL_PATH = "efficientnet_b1_brain_tumor.h5"
SAVE_HISTORY_PATH = "efficientnet_b1_history.pkl"
SAVE_CM_PATH = "efficientnet_b1_confusion_matrix.png"

LABEL_MAP = {1: "meningioma", 2: "glioma", 3: "pituitary"}

IMG_SIZE = 240       #  EfficientNet-B1 input size
BATCH = 16
EPOCHS_PHASE1 = 15
EPOCHS_PHASE2 = 8
LR1 = 1e-3
LR2 = 1e-4
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ================================================================
# STEP 1 — HARDWARE SETUP
# ================================================================

def setup_hardware():
    try:
        tpu = tf.distribute.cluster_resolver.TPUClusterResolver.connect()
        print(" TPU detected")
        return tf.distribute.TPUStrategy(tpu)
    except:
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            print(f" GPU detected ({len(gpus)} available)")
            for g in gpus:
                tf.config.experimental.set_memory_growth(g, True)
            return tf.distribute.get_strategy()
        print("⚠️ CPU detected")
        return tf.distribute.get_strategy()

STRATEGY = setup_hardware()

# ================================================================
# STEP 2 — LOAD .MAT FILES
# ================================================================

def load_mat(fp):
    try:
        with h5py.File(fp, "r") as f:
            cj = f["cjdata"]
            img = np.array(cj["image"]).astype(np.float32)
            label = int(np.array(cj["label"])[0][0])
            return img, LABEL_MAP.get(label)
    except:
        return None, None

def normalize(img):
    img = img.astype(np.float32)
    if img.max() != img.min():
        img = (img - img.min()) / (img.max() - img.min())
    if img.ndim == 2:
        img = np.stack([img]*3, axis=-1)
    return img

def resize(img):
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE))

print("\n Loading dataset…")
X, Y = [], []
files = sorted(glob.glob(os.path.join(DATA_DIR, "*.mat")))

for fp in files:
    img, lab = load_mat(fp)
    if img is None: continue
    X.append(resize(normalize(img)))
    Y.append(lab)

X = np.array(X, dtype=np.float32)
Y = np.array(Y)

print(" Samples Loaded:", len(X))

# Encode labels
le = LabelEncoder()
y_int = le.fit_transform(Y)
NUM_CLASSES = len(le.classes_)

# ================================================================
# STEP 3 — TRAIN/VAL/TEST SPLIT
# ================================================================

idx = np.arange(len(X))
idx_train, idx_test = train_test_split(idx, test_size=0.2, stratify=y_int, random_state=SEED)
idx_train, idx_val = train_test_split(idx_train, test_size=0.15, stratify=y_int[idx_train], random_state=SEED)

def make_ds(idxs, augment=False):
    xs = X[idxs]
    ys = tf.keras.utils.to_categorical(y_int[idxs], NUM_CLASSES)

    ds = tf.data.Dataset.from_tensor_slices((xs, ys))
    if augment:
        ds = ds.map(lambda a, b: (tf.image.random_flip_left_right(a), b))
    ds = ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)
    return ds

train_ds = make_ds(idx_train, True)
val_ds = make_ds(idx_val)
test_ds = make_ds(idx_test)

# ================================================================
# STEP 4 — EfficientNet-B1 MODEL
# ================================================================

def build_model():
    with STRATEGY.scope():
        base = tf.keras.applications.EfficientNetB1(
            include_top=False,
            weights="imagenet",
            input_shape=(IMG_SIZE, IMG_SIZE, 3)
        )
        base.trainable = False

        inp = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
        x = base(inp, training=False)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dropout(0.3)(x)
        x = tf.keras.layers.Dense(128, activation="relu")(x)
        x = tf.keras.layers.Dropout(0.2)(x)
        out = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)

        model = tf.keras.Model(inp, out)
        return model, base

model, base = build_model()

# ================================================================
# STEP 5 — TRAINING (TWO PHASES)
# ================================================================

history_total = {}

# ------- Phase 1 -------
with STRATEGY.scope():
    model.compile(optimizer=tf.keras.optimizers.Adam(LR1),
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])

print("\n🚀 Phase 1 Training")
hist1 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_PHASE1, verbose=1)

# ------- Phase 2 -------
base.trainable = True
for l in base.layers[:150]:    #  B1 is deeper than B0 → freeze more layers
    l.trainable = False

with STRATEGY.scope():
    model.compile(optimizer=tf.keras.optimizers.Adam(LR2),
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])

print("\n🚀 Phase 2 Training")
hist2 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_PHASE2, verbose=1)

# Merge histories
for key in hist1.history:
    history_total[key] = hist1.history[key] + hist2.history[key]

# ================================================================
# STEP 6 — SAVE MODEL + HISTORY
# ================================================================

model.save(SAVE_MODEL_PATH)
print(f"\n Model saved as: {SAVE_MODEL_PATH}")

with open(SAVE_HISTORY_PATH, "wb") as f:
    pickle.dump(history_total, f)
print(f" Training history saved as: {SAVE_HISTORY_PATH}")

# ================================================================
# STEP 7 — TRAINING CHARTS
# ================================================================

plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(history_total["accuracy"], label="Train Accuracy")
plt.plot(history_total["val_accuracy"], label="Val Accuracy")
plt.title("Training vs Validation Accuracy (B1)")
plt.legend()

plt.subplot(1,2,2)
plt.plot(history_total["loss"], label="Train Loss")
plt.plot(history_total["val_loss"], label="Val Loss")
plt.title("Training vs Validation Loss (B1)")
plt.legend()
plt.show()

# ================================================================
# STEP 8 — TEST & CONFUSION MATRIX
# ================================================================

def evaluate(model, ds):
    y_true, y_pred, y_proba = [], [], []
    for xb, yb in ds:
        pr = model(xb, training=False).numpy()
        y_proba.append(pr)
        y_true.extend(np.argmax(yb.numpy(), axis=1))
        y_pred.extend(np.argmax(pr, axis=1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted"),
        "recall": recall_score(y_true, y_pred, average="weighted"),
        "f1": f1_score(y_true, y_pred, average="weighted"),
    }, y_true, y_pred

metrics, y_true, y_pred = evaluate(model, test_ds)

print("\n TEST RESULTS (B1)")
print(metrics)

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title("Confusion Matrix — EfficientNet-B1")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.savefig(SAVE_CM_PATH)
plt.show()

print(f" Confusion matrix saved as: {SAVE_CM_PATH}")
