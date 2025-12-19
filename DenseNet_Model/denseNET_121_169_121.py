# =====================================================================
#  Brain Tumor Classification using DenseNet (121, 169, 201)
# =====================================================================

import os, glob, gc, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import cv2, h5py, scipy.io
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, log_loss,
                             confusion_matrix, classification_report)

import matplotlib.pyplot as plt
import seaborn as sns

# ==================== PATHS ====================
DATA_DIR = "/kaggle/input/mat-file-brain-tumor/dataset/data"
CVIND_PATH = "/kaggle/input/mat-file-brain-tumor/dataset/cvind.mat"

LABEL_MAP = {1: "meningioma", 2: "glioma", 3: "pituitary"}
NUM_CLASSES = 3
IMG_SIZE = 224

# ==================== HARDWARE ====================
def detect_hardware():
    print("="*70)
    print("Detecting Hardware...")
    try:
        tpu = tf.distribute.cluster_resolver.TPUClusterResolver.connect()
        strategy = tf.distribute.TPUStrategy(tpu)
        print("TPU Detected")
        return strategy, "TPU"
    except:
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            for g in gpus: tf.config.experimental.set_memory_growth(g, True)
            print(f"{len(gpus)} GPU(s) Detected")
            return tf.distribute.get_strategy(), "GPU"
        else:
            print("Using CPU")
            return tf.distribute.get_strategy(), "CPU"

strategy, HW = detect_hardware()

CFG = {
    "batch": 16 if HW == "GPU" else 8,
    "epochs1": 25,
    "epochs2": 15,
    "lr1": 1e-3,
    "lr2": 1e-4,
}

# ==================== LOAD .MAT ====================
def load_mat(path):
    try:
        with h5py.File(path, "r") as f:
            cj = f['cjdata']

            img = np.array(cj['image']).astype("float32")
            if img.max() > img.min():
                img = (img - img.min()) / (img.max() - img.min())

            if img.ndim == 2:
                img = np.stack([img]*3, axis=-1)

            label = LABEL_MAP[int(np.array(cj['label']).squeeze())]
            return img, label
    except:
        return None, None

def resize(img, size):
    return cv2.resize(img, (size, size))

# ==================== LOAD DATASET ====================
files = sorted(glob.glob(DATA_DIR + "/*.mat"))
print("Found files:", len(files))

def build_dataset(files):
    X, labels = [], []

    for i, fpath in enumerate(files):
        img, lab = load_mat(fpath)
        if img is None: continue
        X.append(resize(img, IMG_SIZE))
        labels.append(lab)

    X = np.array(X, dtype=np.float32)
    le = LabelEncoder()
    y = le.fit_transform(labels)
    y_cat = tf.keras.utils.to_categorical(y, NUM_CLASSES)

    class_weights = {i: len(y)/(NUM_CLASSES*np.bincount(y)[i]) for i in range(NUM_CLASSES)}

    return X, y_cat, le, class_weights

X, y_cat, label_encoder, class_weights = build_dataset(files)

# ==================== SPLIT ====================
def stratified(y):
    idx = np.arange(len(y))
    tr, ts = train_test_split(idx, test_size=0.2, stratify=y.argmax(1))
    tr, val = train_test_split(tr, test_size=0.15, stratify=y[tr].argmax(1))
    return tr, val, ts

train_idx, val_idx, test_idx = stratified(y_cat)

# ==================== DenseNet MODELS ====================
DENSENETS = {
    "D121": tf.keras.applications.DenseNet121,
    "D169": tf.keras.applications.DenseNet169,
    "D201": tf.keras.applications.DenseNet201,
}

def build_densenet(model_key):
    base_class = DENSENETS[model_key]
    with strategy.scope():
        base = base_class(include_top=False, weights="imagenet",
                          input_shape=(IMG_SIZE, IMG_SIZE, 3))
        base.trainable = False

        inp = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))
        x = base(inp, training=False)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dropout(0.3)(x)
        x = tf.keras.layers.Dense(128, activation='relu')(x)
        x = tf.keras.layers.Dropout(0.2)(x)
        out = tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')(x)
        model = tf.keras.Model(inp, out)

    return model, base

# ==================== TRAINING ====================
def callbacks(name):
    return [
        tf.keras.callbacks.EarlyStopping(patience=6, monitor="val_accuracy",
                                         restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(patience=3, monitor="val_accuracy"),
        tf.keras.callbacks.ModelCheckpoint(f"{name}.keras", save_best_only=True,
                                           monitor="val_accuracy")
    ]

def build_dataset_tf(idxs):
    from tensorflow.keras.applications.densenet import preprocess_input
    ds = tf.data.Dataset.from_tensor_slices((X[idxs], y_cat[idxs]))
    ds = ds.map(lambda a,b: (preprocess_input(tf.cast(a, tf.float32)), b),
                num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(CFG["batch"]).prefetch(tf.data.AUTOTUNE)

def train_model(model_key):
    print(f"\n====================== {model_key} ======================")

    train_ds = build_dataset_tf(train_idx)
    val_ds = build_dataset_tf(val_idx)
    test_ds = build_dataset_tf(test_idx)

    model, base = build_densenet(model_key)

    # ---------- Phase 1 ----------
    with strategy.scope():
        model.compile(optimizer=tf.keras.optimizers.Adam(CFG["lr1"]),
                      loss="categorical_crossentropy", metrics=["accuracy"])
    print("Phase 1 Training...")
    model.fit(train_ds, validation_data=val_ds,
              epochs=CFG["epochs1"], callbacks=callbacks(model_key+"_p1"),
              class_weight=class_weights, verbose=1)

    # ---------- Phase 2 ----------
    print("Fine-tuning Phase 2...")
    base.trainable = True
    for l in base.layers[:100]: l.trainable = False

    with strategy.scope():
        model.compile(optimizer=tf.keras.optimizers.Adam(CFG["lr2"]),
                      loss="categorical_crossentropy", metrics=["accuracy"])

    model.fit(train_ds, validation_data=val_ds,
              epochs=CFG["epochs2"], callbacks=callbacks(model_key+"_p2"),
              class_weight=class_weights, verbose=1)

    # ---------- Testing ----------
    y_true = []
    y_pred = []
    y_prob = []

    for imgs, labs in test_ds:
        p = model(imgs).numpy()
        y_prob.append(p)
        y_true.extend(np.argmax(labs.numpy(), 1))
        y_pred.extend(np.argmax(p, 1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.vstack(y_prob)

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='weighted')
    roc = roc_auc_score(y_true, y_prob, multi_class='ovr')
    cm = confusion_matrix(y_true, y_pred)

    print(f"\n✔ {model_key} Accuracy: {acc:.4f} | F1: {f1:.4f} | ROC-AUC: {roc:.4f}")

    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=label_encoder.classes_,
                yticklabels=label_encoder.classes_)
    plt.title(f"Confusion Matrix – {model_key}")
    plt.show()

    return model, acc, f1, roc, cm

# ==================== RUN ALL ====================
results = {}

for model_key in ["D121", "D169", "D201"]:
    results[model_key] = train_model(model_key)
    gc.collect()

# ==================== SUMMARY TABLE ====================
rows = []
for k, v in results.items():
    rows.append({
        "Model": k,
        "Accuracy": v[1],
        "F1 Score": v[2],
        "ROC-AUC": v[3],
        "Params": v[0].count_params()
    })

df = pd.DataFrame(rows).sort_values("Accuracy", ascending=False)
display(df)

best = df.iloc[0]
print("\n BEST DENSENET MODEL:", best["Model"])
print(f"Accuracy: {best['Accuracy']:.4f}, F1: {best['F1 Score']:.4f}")
