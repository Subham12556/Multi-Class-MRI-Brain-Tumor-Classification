# =====================================================================
#    Brain Tumor Classification with ResNet (50, 101, 152)
#  + Training Curves, Confusion Matrix, ROC Curves, Prediction Grid
# =====================================================================

import os, glob, gc, time, random, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import cv2, h5py, scipy.io
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    confusion_matrix, classification_report, f1_score, accuracy_score,
    precision_score, recall_score, roc_auc_score, average_precision_score, log_loss,
    roc_curve, auc
)
import matplotlib.pyplot as plt
import seaborn as sns

# ========================== PATHS ==========================
DATA_DIR = "/kaggle/input/mat-file-brain-tumor/dataset/data"
CVIND_PATH = "/kaggle/input/mat-file-brain-tumor/dataset/cvind.mat"  # optional (ignored by default below)
SAVE_DIR = "/kaggle/working/saved_resnet_data"

LABEL_MAP = {1: 'meningioma', 2: 'glioma', 3: 'pituitary'}
NUM_CLASSES = 3
IMG_SIZE = 224
SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

# ========================== HARDWARE ==========================
def detect_and_setup_hardware():
    print("="*80)
    print("Hardware Detection and TF Setup")
    print("="*80)
    print(f"TensorFlow Version: {tf.__version__}")
    try:
        tpu = tf.distribute.cluster_resolver.TPUClusterResolver.connect()
        strategy = tf.distribute.TPUStrategy(tpu)
        print(" TPU detected")
        hw = "TPU"
    except Exception:
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            for g in gpus:
                try: tf.config.experimental.set_memory_growth(g, True)
                except: pass
            strategy = tf.distribute.MirroredStrategy() if len(gpus) > 1 else tf.distribute.get_strategy()
            hw = "GPU"
            print(f" {len(gpus)} GPU(s) found")
        else:
            strategy = tf.distribute.get_strategy()
            hw = "CPU"
            print(" CPU in use")
    print(f"Strategy: {strategy.__class__.__name__}")
    return strategy, hw

strategy, HW = detect_and_setup_hardware()

CFG = {
    "batch": 16 if HW=="GPU" else 8,
    "epochs_phase1": 25,
    "epochs_phase2": 15,
    "lr1": 1e-3,
    "lr2": 1e-4,
    "es_patience": 6,
    "rlr_patience": 3,
}

os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'

# ========================== DATA LOADING ==========================
def load_cjdata_mat(path):
    try:
        with h5py.File(path, 'r') as f:
            if 'cjdata' not in f:
                return None, None
            cj = f['cjdata']
            img = np.array(cj['image']).astype(np.float32)
            if img.max() > img.min():
                img = (img - img.min()) / (img.max() - img.min())
            if img.ndim == 2:
                img = np.stack([img]*3, axis=-1)
            lab_raw = np.array(cj['label']).squeeze()
            label = LABEL_MAP.get(int(lab_raw), 'unknown')
            return img, label
    except Exception as e:
        print(f" Error reading {os.path.basename(path)}: {e}")
        return None, None

def resize_img(img, size):
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)

def load_all_metadata(data_dir):
    files = sorted(glob.glob(os.path.join(data_dir, "*.mat")))
    if not files:
        raise FileNotFoundError(f"No .mat files in {data_dir}")
    print(f"Found {len(files)} .mat files")
    return files

def build_dataset_arrays(files, target_size=224):
    images, labels = [], []
    for i, fpath in enumerate(files):
        if (i+1) % 200 == 0:
            print(f"Loading {i+1}/{len(files)}…")
            gc.collect()
        img, lab = load_cjdata_mat(fpath)
        if img is None or lab == 'unknown': 
            continue
        img = resize_img(img, target_size)
        images.append(img)
        labels.append(lab)
    X = np.array(images, dtype=np.float32)
    le = LabelEncoder()
    y_enc = le.fit_transform(labels)
    y_cat = tf.keras.utils.to_categorical(y_enc, NUM_CLASSES)
    # class weights
    counts = np.bincount(y_enc)
    weights = {i: len(y_enc)/(NUM_CLASSES*counts[i]) for i in range(NUM_CLASSES)}
    print("✅ Data ready:", X.shape, "\nClasses:", list(le.classes_))
    print("Class counts:", dict(zip(le.classes_, counts)))
    return X, y_cat, np.array(labels), le, weights

# ========================== SPLITS ==========================
def stratified_split(y_cat, test_size=0.2, val_size=0.15, seed=SEED):
    idx = np.arange(len(y_cat))
    train_idx, test_idx = train_test_split(idx, test_size=test_size, random_state=seed,
                                           stratify=y_cat.argmax(1))
    train_idx, val_idx = train_test_split(train_idx, test_size=val_size, random_state=seed,
                                          stratify=y_cat[train_idx].argmax(1))
    return train_idx, val_idx, test_idx

# ========================== RESNET MODEL ==========================
RESNETS = {
    "R50" : tf.keras.applications.ResNet50,
    "R101": tf.keras.applications.ResNet101,
    "R152": tf.keras.applications.ResNet152,
}

def build_resnet(variant, input_size, n_classes=NUM_CLASSES):
    base_cls = RESNETS[variant]
    with strategy.scope():
        base = base_cls(include_top=False, weights="imagenet", input_shape=(input_size, input_size, 3))
        base.trainable = False
        inp = tf.keras.Input(shape=(input_size, input_size, 3))
        x = base(inp, training=False)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dropout(0.3)(x)
        x = tf.keras.layers.Dense(128, activation='relu')(x)
        x = tf.keras.layers.Dropout(0.2)(x)
        out = tf.keras.layers.Dense(n_classes, activation='softmax')(x)
        model = tf.keras.Model(inp, out)
    return model, base

def compile_phase1(model, lr=CFG["lr1"]):
    with strategy.scope():
        opt = tf.keras.optimizers.Adam(lr)
        model.compile(optimizer=opt, loss="categorical_crossentropy", metrics=["accuracy"])

def compile_phase2(model, base, lr=CFG["lr2"], unfreeze_from=100):
    with strategy.scope():
        base.trainable = True
        for l in base.layers[:unfreeze_from]:
            l.trainable = False
        opt = tf.keras.optimizers.Adam(lr)
        model.compile(optimizer=opt, loss="categorical_crossentropy", metrics=["accuracy"])

def callbacks(name):
    return [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=CFG["es_patience"], restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_accuracy", patience=CFG["rlr_patience"], factor=0.2, min_lr=1e-7),
        tf.keras.callbacks.ModelCheckpoint(f"{name}_best.keras", monitor="val_accuracy", save_best_only=True),
        tf.keras.callbacks.LambdaCallback(on_epoch_end=lambda e, l: gc.collect())
    ]

# ========================== PLOTS ==========================
def plot_training_curves(history, title_prefix=""):
    """history: dict with keys 'loss','val_loss','accuracy','val_accuracy' combined."""
    plt.figure(figsize=(12,4))
    # Loss
    plt.subplot(1,2,1)
    plt.plot(history['loss'], label='Train')
    plt.plot(history['val_loss'], label='Val')
    plt.title(f'{title_prefix} Loss')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.grid(alpha=0.3); plt.legend()
    # Accuracy
    plt.subplot(1,2,2)
    plt.plot(history['accuracy'], label='Train')
    plt.plot(history['val_accuracy'], label='Val')
    plt.title(f'{title_prefix} Accuracy')
    plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.grid(alpha=0.3); plt.legend()
    plt.tight_layout(); plt.show()

def plot_confusion(cm, class_names, title="Confusion Matrix"):
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title); plt.xlabel("Predicted"); plt.ylabel("True"); plt.tight_layout(); plt.show()

def plot_multiclass_roc(y_true, y_proba, class_names):
    """y_true: int labels; y_proba: (N, C) probabilities."""
    y_onehot = tf.keras.utils.to_categorical(y_true, num_classes=len(class_names))
    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(len(class_names)):
        fpr[i], tpr[i], _ = roc_curve(y_onehot[:, i], y_proba[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # micro / macro
    fpr["micro"], tpr["micro"], _ = roc_curve(y_onehot.ravel(), y_proba.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(len(class_names))]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(len(class_names)):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= len(class_names)
    fpr["macro"] = all_fpr
    tpr["macro"] = mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

    plt.figure(figsize=(7,6))
    plt.plot(fpr["micro"], tpr["micro"], linestyle='--', label=f"micro-average (AUC = {roc_auc['micro']:.3f})")
    plt.plot(fpr["macro"], tpr["macro"], linestyle='--', label=f"macro-average (AUC = {roc_auc['macro']:.3f})")
    for i, name in enumerate(class_names):
        plt.plot(fpr[i], tpr[i], label=f"{name} (AUC = {roc_auc[i]:.3f})")
    plt.plot([0,1],[0,1], 'k:', label='Chance')
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curves (One-vs-Rest)"); plt.grid(alpha=0.3); plt.legend(loc="lower right"); plt.tight_layout()
    plt.show()

def show_prediction_grid(images, y_true, y_pred, y_proba, class_names, k=12, title="Test Predictions"):
    """images are raw [0..1] RGB; y_* are aligned arrays."""
    k = min(k, len(images))
    idxs = np.random.RandomState(SEED).choice(len(images), k, replace=False)
    cols, rows = 4, int(np.ceil(k/4))
    plt.figure(figsize=(4*cols, 3*rows))
    for j, s in enumerate(idxs):
        plt.subplot(rows, cols, j+1)
        img = images[s]
        if img.max() > 1: 
            img = (img - img.min())/(img.max()-img.min()+1e-8)
        plt.imshow(img)
        pred = class_names[y_pred[s]]; true = class_names[y_true[s]]
        conf = np.max(y_proba[s])
        ok = (y_pred[s] == y_true[s])
        plt.title(f"T:{true}\nP:{pred} ({conf:.2f})", color=("green" if ok else "red"), fontsize=10)
        plt.axis('off')
    plt.suptitle(title, fontsize=14, fontweight='bold'); plt.tight_layout(); plt.show()

# ========================== TRAIN + EVAL ONE VARIANT ==========================
def train_and_test_resnet(variant, X, y_cat, le, weights):
    size = IMG_SIZE
    train_idx, val_idx, test_idx = stratified_split(y_cat)

    # datasets (with proper preprocess)
    from tensorflow.keras.applications.resnet import preprocess_input
    def map_fn(x, y):
        x = tf.cast(x, tf.float32)
        return preprocess_input(x), y

    def make_ds(idxs, shuffle=False):
        ds = tf.data.Dataset.from_tensor_slices((X[idxs], y_cat[idxs])).map(map_fn, num_parallel_calls=tf.data.AUTOTUNE)
        if shuffle:
            ds = ds.shuffle(1024, seed=SEED)
        return ds.batch(CFG["batch"]).prefetch(tf.data.AUTOTUNE)

    train_ds = make_ds(train_idx, True)
    val_ds   = make_ds(val_idx)
    test_ds  = make_ds(test_idx)

    # model
    model, base = build_resnet(variant, size)

    # phase 1
    compile_phase1(model)
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=CFG["epochs_phase1"],
                   callbacks=callbacks(f"ResNet{variant}_p1"), class_weight=weights, verbose=1)

    # phase 2
    compile_phase2(model, base)
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=CFG["epochs_phase2"],
                   callbacks=callbacks(f"ResNet{variant}_p2"), class_weight=weights, verbose=1)

    # combine history
    hist = {}
    for k in h1.history.keys():
        hist[k] = h1.history[k] + h2.history.get(k, [])

    # Evaluate on TEST (we'll also use raw arrays to make grids)
    # Predict using dataset for speed
    y_true, y_pred, y_proba = [], [], []
    for imgs, labs in test_ds:
        p = model(imgs, training=False).numpy()
        y_proba.append(p)
        y_true.extend(np.argmax(labs.numpy(), axis=1))
        y_pred.extend(np.argmax(p, axis=1))
    y_true = np.array(y_true); y_pred = np.array(y_pred); y_proba = np.vstack(y_proba)

    acc = accuracy_score(y_true, y_pred)
    f1w = f1_score(y_true, y_pred, average='weighted')
    prec = precision_score(y_true, y_pred, average='weighted')
    rec  = recall_score(y_true, y_pred, average='weighted')
    try:
        roc = roc_auc_score(y_true, y_proba, multi_class='ovr', average='weighted')
    except Exception:
        roc = 0.0
    try:
        ll  = log_loss(y_true, y_proba)
    except Exception:
        ll = 0.0

    cm = confusion_matrix(y_true, y_pred)

    # For prediction grid we need the raw test images; keep them aligned to predictions
    X_test_raw = X[test_idx]  # un-preprocessed images

    return {
        "model": model,
        "history": hist,
        "metrics": {"acc": acc, "f1": f1w, "prec": prec, "rec": rec, "roc": roc, "logloss": ll},
        "cm": cm,
        "class_names": list(le.classes_),
        "test_raw_images": X_test_raw,
        "test_idx": test_idx,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_proba": y_proba
    }

# ========================== MAIN ==========================
files = load_all_metadata(DATA_DIR)
X, y_cat, y_labels, le, weights = build_dataset_arrays(files, IMG_SIZE)

results = {}
for variant in ["R50", "R101", "R152"]:
    print("\n" + "="*80)
    print(f"🚀 Training {variant}")
    print("="*80)
    res = train_and_test_resnet(variant, X, y_cat, le, weights)
    results[variant] = res
    gc.collect()

# ========================== SUMMARY & BEST MODEL ==========================
summary = pd.DataFrame([
    {"Model": k, **v["metrics"], "Params": v["model"].count_params()} for k, v in results.items()
]).sort_values("acc", ascending=False)
display(summary)

plt.figure(figsize=(8,5))
plt.bar(summary["Model"], summary["acc"])
plt.title("ResNet Model Comparison (Accuracy)")
plt.ylabel("Accuracy"); plt.grid(alpha=0.3); plt.show()

best_key = summary.iloc[0]["Model"]
best = results[best_key]
print(f"\n Best Model: {best_key}")
print(f"Accuracy: {best['metrics']['acc']:.4f} | F1: {best['metrics']['f1']:.4f} | ROC-AUC: {best['metrics']['roc']:.4f}")

# ========================== GRAPHS FOR THE BEST MODEL ==========================
# 1) Training curves
plot_training_curves(best["history"], title_prefix=f"{best_key} Training")

# 2) Confusion matrix
plot_confusion(best["cm"], best["class_names"], title=f"Confusion Matrix — {best_key}")

# 3) ROC curves (multi-class)
plot_multiclass_roc(best["y_true"], best["y_proba"], best["class_names"])

# 4) Test prediction grid with confidence
show_prediction_grid(best["test_raw_images"], best["y_true"], best["y_pred"], best["y_proba"],
                     best["class_names"], k=12, title=f"Sample Test Predictions — {best_key}")
