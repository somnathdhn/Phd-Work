# %% [markdown]
# Knee osteoarthritis classification with external OAI evaluation and XAI.
#
# Dataset A (the source directory below) is split into a fitting subset and
# a small internal validation subset used for early stopping. The external
# OAI (Osteoarthritis Initiative) dataset is held out for test-on-B reporting.
# Optional stratified cross-validation runs on Dataset A independently.
#
# The comparison includes Grad-CAM, Integrated Gradients, occlusion sensitivity,
# SHAP, and LIME. These cover several distinct explanation families, although
# no finite codebase can exhaust every XAI method.
#
# Plain-language map of the script:
#   1. Find image files and give each severity class a number.
#   2. Learn from the source images; use a small source holdout to decide when to stop.
#   3. Test the final models on separate OAI images and save comparison scores.
#   4. Repeat selected checks after mild image changes and create explanation maps.
#   5. Save tables, charts, logs, and settings in OUTPUT_DIR.
#
# Terms used below: an epoch is one pass through training images; a batch is a
# small group processed together; a class is one severity category; a model is
# one CNN architecture. The script supports research analysis, not diagnosis.
#
# For a valid cross-dataset comparison, the source and OAI class definitions
# must match. Folder aliases change folder names only, not label meaning.
# The OAI test set must not be used to tune hyperparameters or select checkpoints.
#
# Expected structure for both data roots:
# dataset_root/
#     class_0/
#         image_001.jpg
#     class_1/
#         image_002.jpg
#     ...

# %%
# ---------------------- CONFIGURATION ----------------------
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
import gc
import json
import time
import warnings

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.linear_model import LogisticRegression
from scipy.stats import norm, t as student_t

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import (
    VGG16,
    ResNet50,
    DenseNet121,
    EfficientNetB0,
)
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg16_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet50_preprocess
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess

warnings.filterwarnings("ignore")

# Set both paths before running. Dataset A teaches the models; OAI is the separate
# test dataset. Both paths should point to folders that contain one folder per class.
TRAIN_DATASET_DIR = Path(
    r"/Users/paramitabose/Documents/Phd Work/OA Dataset/MedicalExpert-I threeClass"
)
# Dataset B is the separate OAI (Osteoarthritis Initiative) test set.
OAI_DATASET_DIR = Path(r"/path/to/OAI/class_folders")
# Map OAI folder names to source class-folder names when they differ.
# Example format: {"OAI_folder": "source_training_folder"}. Confirm label definitions first.
# Aliases only rename folders; they do not combine or reinterpret classes.
OAI_CLASS_ALIASES = {}
# The KL group mapping must match your source class-folder names exactly.
# Example for folders 0Normal / 1Moderate / 2Severe:
# KL12_CLASS_NAMES = ["1Moderate"]
# KL34_CLASS_NAMES = ["2Severe"]
# Fill in these folder names only after confirming the KL grade grouping.
KL12_CLASS_NAMES = []
KL34_CLASS_NAMES = []
OUTPUT_DIR = Path("knee_oa_oai_evaluation_xai_outputs")

# Fixed random seed: helps make shuffling and initialization repeatable.
SEED = 42
# Each image is resized to 224 by 224 pixels before model input.
IMG_SIZE = 224
# Images handled together; reduce this if memory runs short.
BATCH_SIZE = 32
# Maximum passes while only the new prediction head is learning.
HEAD_EPOCHS = 40
# Maximum passes while selected pretrained layers are also adjusted.
FINE_TUNE_EPOCHS = 15      # Early stopping usually ends before this limit.
FINE_TUNE_LAST_N = 60      # Fallback for any additional backbone architecture.
# Fine-tune comparable high-level portions instead of unfreezing the same
# absolute layer count in networks with very different depths.
FINE_TUNE_LAST_N_BY_MODEL = {
    "VGG16": 6,
    "ResNet50": 30,
    "DenseNet121": 40,
    "EfficientNetB0": 40,
}
# Learning rate controls the size of each weight update.
HEAD_LR = 3e-4
FINE_TUNE_LR = 1e-5        # Keep the pretrained weights' updates conservative.
# Stop if validation loss does not improve for this many epochs.
PATIENCE = 8
MIN_DELTA = 5e-5
# Optional: make rare-class mistakes count more during learning. This may improve
# rare-class recall, but can lower overall accuracy. Off by default.
USE_CLASS_WEIGHTS = False
# Optional GPU speed/memory setting; used only if a compatible GPU is available.
USE_MIXED_PRECISION = True
DETERMINISTIC_OPS = False  # Enable for bitwise-repeatable runs; it can reduce throughput.
# One fixed OAI image is used to compare explanations across models.
XAI_SAMPLE_INDEX = 0       # Same OAI test image is explained for every model.
SHAP_MAX_EVALS = 128       # Lower values run faster; increase for finer SHAP estimates.
LIME_NUM_SAMPLES = 400     # Number of perturbed images used by LIME per explanation.

# Models from your original notebook. Add another entry in build_model() to extend.
CNN_MODELS = [
    "CustomCNN",
    "VGG16",
    "ResNet50",
    "DenseNet121",
    "EfficientNetB0",
]

# Cross-validation repeats training on different subsets of Dataset A and can take
# several hours. By default only VGG16 is included because it reached 93% accuracy
# in the earlier run; use CNN_MODELS to cross-validate every architecture.
RUN_K_FOLD = True
# Number of held-out folds in the source-dataset cross-validation.
K_FOLDS = 5
# Default CV is VGG16 to limit runtime; set to CNN_MODELS for all.
CV_MODELS = ["VGG16"]
# Part of Dataset A used only to choose when training stops.
SOURCE_EARLY_STOP_FRACTION = 0.15
# Number of resamples used for the reported confidence intervals.
BOOTSTRAP_REPLICATES = 1000

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
AUTOTUNE = tf.data.AUTOTUNE

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Reproducibility. Deterministic operations can reduce peak performance slightly,
# but make model comparisons more reproducible.
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)
# Let TensorFlow grow GPU allocations as needed instead of reserving all VRAM.
for _gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(_gpu, True)
    except RuntimeError:
        # Device was already initialized; memory growth can no longer be changed.
        pass

if DETERMINISTIC_OPS:
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass

if USE_MIXED_PRECISION and tf.config.list_physical_devices("GPU"):
    keras.mixed_precision.set_global_policy("mixed_float16")

print("TensorFlow:", tf.__version__)
print("Compute policy:", keras.mixed_precision.global_policy())
print("GPU:", tf.config.list_physical_devices("GPU"))

# %%
# ---------------------- DATA INDEXING ----------------------
# In plain language: Find class folders and make a table linking each picture to its class number.
def collect_image_index(data_dir: Path, class_names=None, class_aliases=None):
    """Index images and align labels to the canonical training class order."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")

    class_dirs = sorted(
        [p for p in data_dir.iterdir() if p.is_dir() and not p.name.startswith(".")],
        key=lambda p: p.name.lower(),
    )
    if len(class_dirs) < 2:
        raise ValueError(f"At least two class directories are required under {data_dir}.")

    # OAI may use different folder names; aliases translate names only. The class
    # definitions themselves must already represent the same severity categories.
    class_aliases = class_aliases or {}
    if class_names is None:
        class_names = [p.name for p in class_dirs]
    label_by_name = {name: i for i, name in enumerate(class_names)}

    # Keep labels in the source dataset's order so the same output index means the
    # same class for training and OAI, regardless of folder sorting there.
    rows = []
    seen_labels = set()
    for class_dir in class_dirs:
        canonical_name = class_aliases.get(class_dir.name, class_dir.name)
        if canonical_name not in label_by_name:
            raise ValueError(
                f"Folder '{class_dir.name}' in {data_dir} does not map to a training class. "
                f"Expected one of: {class_names}. Set OAI_CLASS_ALIASES if names differ."
            )
        label = label_by_name[canonical_name]
        if label in seen_labels:
            raise ValueError(f"Multiple folders map to the same class '{canonical_name}'.")
        seen_labels.add(label)
        image_paths = sorted(
            [p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        )
        rows.extend({"path": str(p), "label": label} for p in image_paths)

    if seen_labels != set(range(len(class_names))):
        missing = [class_names[i] for i in set(range(len(class_names))) - seen_labels]
        raise ValueError(f"Missing class folders in {data_dir}: {missing}")

    index_df = pd.DataFrame(rows)
    if index_df.empty:
        raise ValueError(f"No supported images found under {data_dir}.")
    counts = index_df["label"].value_counts().reindex(range(len(class_names)), fill_value=0)
    if (counts == 0).any():
        raise ValueError(f"Every class needs at least one image in {data_dir}.")
    return index_df, class_names



# In plain language: Show how many images each class has in each dataset.
def print_dataset_summary(train_df, oai_df, class_names):
    """Print per-class counts to check train/OAI label coverage and imbalance."""
    rows = []
    for dataset_name, frame in [("source training", train_df), ("OAI external test", oai_df)]:
        counts = frame["label"].value_counts().reindex(range(len(class_names)), fill_value=0)
        rows.append({"dataset": dataset_name, "total": len(frame),
                     **{class_names[i]: int(counts.iloc[i]) for i in range(len(class_names))}})
    print(pd.DataFrame(rows).to_string(index=False))


# %%
# ---------------------- TF.DATA PIPELINE ----------------------
# In plain language: Read one picture, resize it, and return it with the class label.
def decode_and_resize(path, label):
    """Read an image lazily and return float32 pixels in the 0-255 range."""
    image_bytes = tf.io.read_file(path)
    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(
        image,
        [IMG_SIZE, IMG_SIZE],
        method=tf.image.ResizeMethod.BILINEAR,
        antialias=True,
    )
    image = tf.cast(image, tf.float32)
    return image, tf.cast(label, tf.int32)


# In plain language: Prepare shuffled training batches or fixed-order test batches from file paths.
def make_dataset(split_df: pd.DataFrame, training: bool = False):
    """Build an input pipeline that decodes images in parallel and prefetches batches."""
    ds = tf.data.Dataset.from_tensor_slices(
        (
            split_df["path"].astype(str).to_numpy(),
            split_df["label"].astype(np.int32).to_numpy(),
        )
    )

    if training:
        ds = ds.shuffle(
            buffer_size=min(len(split_df), 4096),
            seed=SEED,
            reshuffle_each_iteration=True,
        )

    # Decode/resize in parallel, then batch and overlap input work with model work.
    ds = ds.map(decode_and_resize, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(BATCH_SIZE, drop_remainder=False)
    ds = ds.prefetch(AUTOTUNE)
    return ds

# %%
# ---------------------- MODEL BUILDING ----------------------
# In plain language: Create small random image changes to help training handle variation.
def make_augmentation():
    """Conservative augmentation suitable for radiographic images."""
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=SEED),
            layers.RandomRotation(0.03, fill_mode="reflect", seed=SEED),
            layers.RandomZoom(0.08, 0.08, fill_mode="reflect", seed=SEED),
        ],
        name="augmentation",
    )


# In plain language: Find an internal image-pattern layer needed by Grad-CAM.
def find_last_conv_layer(network):
    """Find the last convolutional feature layer in a CNN backbone."""
    for layer in reversed(network.layers):
        if isinstance(layer, (layers.Conv2D, layers.DepthwiseConv2D, layers.SeparableConv2D)):
            return layer
    raise ValueError(f"No convolutional layer found in {network.name}.")


# In plain language: Build the small CNN that starts with randomly initialized weights.
def build_custom_cnn(num_classes):
    """Build the custom CNN and a connected Grad-CAM model."""
    # Augmentation is inside the model: Keras applies it during fit, but disables
    # random transforms for validation, inference, and explanation calls.
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image")
    x = make_augmentation()(inputs)
    x = layers.Rescaling(1.0 / 255.0, name="rescale")(x)

    x = layers.Conv2D(32, 3, padding="same", activation="relu", name="custom_conv_1")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, 3, padding="same", activation="relu", name="custom_conv_2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    feature_maps = layers.Conv2D(
        128, 3, padding="same", activation="relu", name="custom_last_conv"
    )(x)
    x = layers.BatchNormalization()(feature_maps)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.30)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.20)(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32", name="predictions")(x)

    model = keras.Model(inputs, outputs, name="CustomCNN")
    grad_model = keras.Model(inputs, [feature_maps, outputs], name="CustomCNN_GradCAM")
    return model, grad_model, None, "custom_last_conv"


TRANSFER_SPECS = {
    "VGG16": (VGG16, vgg16_preprocess),
    "ResNet50": (ResNet50, resnet50_preprocess),
    "DenseNet121": (DenseNet121, densenet_preprocess),
    # EfficientNetB0 includes its own input rescaling in current tf.keras versions.
    "EfficientNetB0": (EfficientNetB0, lambda x: x),
}


# In plain language: Build a pretrained CNN with a new head for OA severity classes.
def build_transfer_model(name, num_classes):
    """Build a frozen ImageNet backbone and expose its feature maps for Grad-CAM."""
    constructor, preprocess_fn = TRANSFER_SPECS[name]

    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image")
    augmented = make_augmentation()(inputs)
    preprocessed = layers.Lambda(preprocess_fn, name=f"{name}_preprocess")(augmented)

    # ImageNet weights provide general visual features; freeze the backbone first
    # so the newly initialized classification head can learn without damaging them.
    backbone = constructor(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    backbone.trainable = False

    last_conv = find_last_conv_layer(backbone)
    feature_extractor = keras.Model(
        backbone.input,
        [last_conv.output, backbone.output],
        name=f"{name}_feature_extractor",
    )
    feature_extractor.trainable = False

    # Keep the backbone in inference mode even after unfreezing so BatchNorm
    # statistics learned on ImageNet are not overwritten by the smaller dataset.
    feature_maps, backbone_features = feature_extractor(preprocessed, training=False)
    x = layers.GlobalAveragePooling2D(name="global_average_pooling")(backbone_features)
    x = layers.Dropout(0.30)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.20)(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32", name="predictions")(x)

    model = keras.Model(inputs, outputs, name=name)
    grad_model = keras.Model(inputs, [feature_maps, outputs], name=f"{name}_GradCAM")
    return model, grad_model, (backbone, feature_extractor), last_conv.name


# In plain language: Choose the requested CNN architecture and construct it.
def build_model(name, num_classes):
    if name == "CustomCNN":
        return build_custom_cnn(num_classes)
    if name not in TRANSFER_SPECS:
        raise KeyError(f"Unknown model: {name}")
    return build_transfer_model(name, num_classes)

# %%
# ---------------------- TRAINING UTILITIES ----------------------
# In plain language: Set the rule for learning and the loss used to measure prediction mistakes.
def compile_model(model, learning_rate):
    """Configure the optimizer and multiclass loss before each training phase."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )


# In plain language: Set automatic stopping, learning-rate adjustment, and epoch logging.
def make_callbacks(model_name, phase, run_tag="external"):
    """Stop on the supplied validation split and write a unique CSV log per run."""
    # EarlyStopping restores the best observed validation checkpoint. ReduceLROnPlateau
    # lowers the step size if validation stops improving; CSVLogger records epochs.
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=PATIENCE,
            min_delta=MIN_DELTA,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=max(2, PATIENCE // 2),
            min_lr=1e-7,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(
            str(OUTPUT_DIR / f"{model_name}_{run_tag}_{phase}_history.csv"),
            append=False,
        ),
    ]


# In plain language: Allow selected top pretrained layers to adapt to knee images.
def unfreeze_last_backbone_layers(backbone, feature_extractor, model_name):
    """Unfreeze model-specific high-level layers while keeping BatchNorm frozen."""
    backbone.trainable = True
    feature_extractor.trainable = True

    # Later layers contain more task-specific visual features. Use a smaller
    # VGG16 tail because the model has fewer layers than the other backbones.
    last_n = FINE_TUNE_LAST_N_BY_MODEL.get(model_name, FINE_TUNE_LAST_N)
    cutoff = max(0, len(backbone.layers) - last_n)
    for layer_index, layer in enumerate(backbone.layers):
        layer.trainable = layer_index >= cutoff
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


# In plain language: Join logs from the two training stages for plotting.
def merge_histories(*histories):
    """Join head-training and fine-tuning epoch logs for one continuous plot."""
    merged = {}
    for history in histories:
        for key, values in history.history.items():
            merged.setdefault(key, []).extend(values)
    return merged


# In plain language: Train one architecture and choose stopping time using Dataset A only.
def train_model(name, train_ds, val_ds, num_classes, class_weights=None, run_tag="external"):
    """Train on the supplied training split and early-stop on its validation split."""
    model, grad_model, backbone_parts, last_conv_name = build_model(name, num_classes)
    compile_model(model, HEAD_LR)

    print(f"\n===== {name}: frozen-backbone/head training =====")
    start_time = time.perf_counter()
    head_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=HEAD_EPOCHS,
        callbacks=make_callbacks(name, "head", run_tag),
        class_weight=class_weights,
        verbose=1,
    )

    histories = [head_history]

    # Transfer-learning models get a second, low-learning-rate pass. The custom
    # CNN has no pretrained backbone, so it only uses the head-training phase.
    if FINE_TUNE_EPOCHS > 0 and backbone_parts is not None:
        backbone, feature_extractor = backbone_parts
        unfreeze_last_backbone_layers(backbone, feature_extractor, name)
        compile_model(model, FINE_TUNE_LR)

        print(
            f"===== {name}: fine-tuning last "
            f"{FINE_TUNE_LAST_N_BY_MODEL.get(name, FINE_TUNE_LAST_N)} backbone layers ====="
        )
        fine_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=FINE_TUNE_EPOCHS,
            callbacks=make_callbacks(name, "fine_tune", run_tag),
            class_weight=class_weights,
            verbose=1,
        )
        histories.append(fine_history)

    training_seconds = time.perf_counter() - start_time
    return model, grad_model, merge_histories(*histories), last_conv_name, training_seconds

# %%
# ---------------------- METRICS AND PLOTS ----------------------
# In plain language: Measure how well model confidence ranks one class above the others.
def calculate_auc(y_true, probabilities, num_classes):
    """Return macro one-vs-rest ROC-AUC, or NaN when a class is absent."""
    try:
        if num_classes == 2:
            return float(roc_auc_score(y_true, probabilities[:, 1]))
        return float(
            roc_auc_score(
                y_true,
                probabilities,
                multi_class="ovr",
                average="macro",
            )
        )
    except ValueError:
        return np.nan


# In plain language: Calculate test scores and save per-class reports and confusion matrices.
def evaluate_predictions(name, model, test_ds, y_test, class_names, training_seconds,
                         artifact_tag="evaluation"):
    """Score predictions and save reports/plots under a unique protocol tag."""
    start_time = time.perf_counter()
    probabilities = model.predict(test_ds, verbose=0)
    inference_seconds = time.perf_counter() - start_time
    y_pred = np.argmax(probabilities, axis=1)
    num_classes = len(class_names)
    # For each class, treat it as positive and all other classes as negative.
    # Averaging these one-vs-rest specificities gives multiclass macro specificity.
    cm = confusion_matrix(y_test, y_pred, labels=np.arange(num_classes))
    true_positives = np.diag(cm).astype(np.float64)
    false_positives = cm.sum(axis=0) - true_positives
    false_negatives = cm.sum(axis=1) - true_positives
    true_negatives = cm.sum() - (true_positives + false_positives + false_negatives)
    class_specificity = true_negatives / np.maximum(true_negatives + false_positives, 1)

    # This row is saved to the model comparison table. Higher values are usually
    # better for the score columns; parameter count and time describe model cost.
    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "macro_precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "macro_specificity": float(np.mean(class_specificity)),
        "macro_f1": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "roc_auc_ovr_macro": calculate_auc(y_test, probabilities, num_classes),
        "parameters": model.count_params(),
        "training_seconds": training_seconds,
        "inference_seconds_total": inference_seconds,
        "inference_ms_per_image": 1000.0 * inference_seconds / max(1, len(y_test)),
    }

    report_dict = classification_report(
        y_test,
        y_pred,
        labels=np.arange(num_classes),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report_dict).transpose()
    report_df["model"] = name
    report_df.to_csv(OUTPUT_DIR / f"{name}_{artifact_tag}_classification_report.csv")

    cm_norm = confusion_matrix(
        y_test,
        y_pred,
        labels=np.arange(num_classes),
        normalize="true",
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axes[0],
    )
    axes[0].set_title(f"{name}: confusion matrix")
    axes[0].set_xlabel("Predicted class")
    axes[0].set_ylabel("True class")

    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axes[1],
    )
    axes[1].set_title(f"{name}: row-normalized confusion matrix")
    axes[1].set_xlabel("Predicted class")
    axes[1].set_ylabel("True class")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{name}_{artifact_tag}_confusion_matrices.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    return metrics, probabilities, y_pred, report_df


# In plain language: Calculate the same scores for clean and changed test images.
def metrics_from_predictions(y_true, probabilities):
    """Compute the classification metrics used by robustness and bootstrap reports."""
    y_pred = np.argmax(probabilities, axis=1)
    labels = np.arange(probabilities.shape[1])
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = cm.sum() - tp - fp - fn
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_specificity": float(np.mean(tn / np.maximum(tn + fp, 1))),
        "roc_auc_ovr_macro": calculate_auc(y_true, probabilities, probabilities.shape[1]),
    }


# In plain language: Create a test copy with one mild brightness, contrast, noise, or blur change.
def make_robustness_dataset(data_df, perturbation):
    """Make a deterministic OAI dataset with one controlled image degradation."""
    ds = make_dataset(data_df, training=False)
    if perturbation == "clean":
        return ds

    def perturb_batch(images, labels):
        # TensorFlow image transforms expect [0,1] floats; convert back to the
        # model's expected [0,255] range after applying the perturbation.
        x = images / 255.0
        if perturbation == "brightness_down":
            x = tf.image.adjust_brightness(x, delta=-0.10)
        elif perturbation == "brightness_up":
            x = tf.image.adjust_brightness(x, delta=0.10)
        elif perturbation == "contrast_low":
            x = tf.image.adjust_contrast(x, contrast_factor=0.80)
        elif perturbation == "contrast_high":
            x = tf.image.adjust_contrast(x, contrast_factor=1.20)
        elif perturbation == "gaussian_noise":
            noise = tf.random.stateless_normal(tf.shape(x), seed=[SEED, 17], stddev=0.03)
            x = x + noise
        elif perturbation == "mild_blur":
            reduced = tf.image.resize(x, [IMG_SIZE // 2, IMG_SIZE // 2], method="area")
            x = tf.image.resize(reduced, [IMG_SIZE, IMG_SIZE], method="bilinear")
        else:
            raise ValueError(f"Unknown robustness perturbation: {perturbation}")
        return tf.clip_by_value(x, 0.0, 1.0) * 255.0, labels

    return ds.map(perturb_batch, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)


# In plain language: Check how scores change when image quality is mildly altered.
def evaluate_robustness(model, model_name, oai_df, y_true, clean_metrics):
    """Measure score changes under mild brightness, contrast, noise, and blur."""
    # Mild changes imitate common image-quality differences; they are stress checks,
    # not a substitute for evaluating on new people or a new cohort.
    perturbations = [
        "clean", "brightness_down", "brightness_up", "contrast_low",
        "contrast_high", "gaussian_noise", "mild_blur",
    ]
    rows = []
    for perturbation in perturbations:
        ds = make_robustness_dataset(oai_df, perturbation)
        probabilities = model.predict(ds, verbose=0)
        metrics = metrics_from_predictions(y_true, probabilities)
        rows.append({
            "model": model_name,
            "perturbation": perturbation,
            **metrics,
            "accuracy_change_from_clean": metrics["accuracy"] - clean_metrics["accuracy"],
            "macro_f1_change_from_clean": metrics["macro_f1"] - clean_metrics["macro_f1"],
        })
    return rows


# In plain language: Estimate score uncertainty by repeatedly resampling test images.
def bootstrap_confidence_intervals(y_true, probabilities, model_name, n_bootstrap=BOOTSTRAP_REPLICATES):
    """Estimate stratified percentile 95% CIs while preserving each class count."""
    rng = np.random.default_rng(SEED)
    labels = np.unique(y_true)
    by_class = [np.flatnonzero(y_true == label) for label in labels]
    metric_samples = {key: [] for key in metrics_from_predictions(y_true, probabilities)}
    for _ in range(n_bootstrap):
        sample_indices = np.concatenate([
            rng.choice(indices, size=len(indices), replace=True) for indices in by_class
        ])
        sample_metrics = metrics_from_predictions(y_true[sample_indices], probabilities[sample_indices])
        for metric_name, value in sample_metrics.items():
            if np.isfinite(value):
                metric_samples[metric_name].append(value)
    point_estimates = metrics_from_predictions(y_true, probabilities)
    return [
        {
            "model": model_name,
            "metric": metric_name,
            "estimate": point_estimates[metric_name],
            "ci_95_low": float(np.percentile(values, 2.5)),
            "ci_95_high": float(np.percentile(values, 97.5)),
            "bootstrap_replicates": len(values),
        }
        for metric_name, values in metric_samples.items() if values
    ]


# In plain language: Assign ranks while giving tied confidence scores their average rank.
def _midranks(values):
    """Return one-based average ranks, assigning tied scores their mean rank."""
    order = np.argsort(values)
    sorted_values = values[order]
    ranks_sorted = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks_sorted[start:end] = 0.5 * (start + end - 1) + 1
        start = end
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


# In plain language: Estimate AUCs and their shared statistical uncertainty.
def delong_auc_covariance(y_binary, score_matrix):
    """Return correlated DeLong AUC estimates/covariance for binary labels."""
    positives = int(np.sum(y_binary == 1))
    negatives = int(np.sum(y_binary == 0))
    if positives < 2 or negatives < 2:
        raise ValueError("DeLong requires at least two positive and two negative examples.")
    order = np.argsort(-y_binary)
    sorted_scores = score_matrix[:, order]
    model_count = sorted_scores.shape[0]
    positive_scores = sorted_scores[:, :positives]
    negative_scores = sorted_scores[:, positives:]
    all_ranks = np.vstack([_midranks(row) for row in sorted_scores])
    positive_ranks = np.vstack([_midranks(row) for row in positive_scores])
    negative_ranks = np.vstack([_midranks(row) for row in negative_scores])
    aucs = (all_ranks[:, :positives].sum(axis=1) / positives - (positives + 1) / 2) / negatives
    v_positive = (all_ranks[:, :positives] - positive_ranks) / negatives
    v_negative = 1 - (all_ranks[:, positives:] - negative_ranks) / positives
    cov_positive = np.atleast_2d(np.cov(v_positive, bias=False))
    cov_negative = np.atleast_2d(np.cov(v_negative, bias=False))
    covariance = cov_positive / positives + cov_negative / negatives
    if model_count == 1:
        covariance = covariance.reshape(1, 1)
    return aucs, covariance


# In plain language: Check whether pairs of models have different class-ranking performance.
def pairwise_delong_tests(y_true, all_probabilities, class_names):
    """Compare model ROC-AUCs pairwise with correlated one-vs-rest DeLong tests."""
    from itertools import combinations
    model_names = list(all_probabilities)
    rows = []
    for class_index, class_name in enumerate(class_names):
        y_binary = (y_true == class_index).astype(np.int32)
        scores = np.vstack([all_probabilities[name][:, class_index] for name in model_names])
        try:
            aucs, covariance = delong_auc_covariance(y_binary, scores)
        except ValueError as exc:
            print(f"Skipping DeLong for {class_name}: {exc}")
            continue
        for i, j in combinations(range(len(model_names)), 2):
            variance = covariance[i, i] + covariance[j, j] - 2 * covariance[i, j]
            if variance <= 0:
                z_score, p_value = np.nan, np.nan
            else:
                z_score = (aucs[i] - aucs[j]) / np.sqrt(variance)
                p_value = float(2 * norm.sf(abs(z_score)))
            rows.append({
                "class": class_name,
                "model_a": model_names[i],
                "model_b": model_names[j],
                "auc_a": float(aucs[i]),
                "auc_b": float(aucs[j]),
                "auc_difference": float(aucs[i] - aucs[j]),
                "z_score": float(z_score) if np.isfinite(z_score) else np.nan,
                "p_value": p_value,
            })
    # Plainly: this correction reduces false alarms because many model pairs are tested.
    # Holm correction controls family-wise error across model pairs within each class.
    result = pd.DataFrame(rows)
    if not result.empty:
        result["p_value_holm"] = np.nan
        for _, indices in result.groupby("class").groups.items():
            valid = [(idx, result.at[idx, "p_value"]) for idx in indices if np.isfinite(result.at[idx, "p_value"])]
            valid.sort(key=lambda item: item[1])
            running_max = 0.0
            m = len(valid)
            for rank, (idx, p_value) in enumerate(valid):
                adjusted = min(1.0, (m - rank) * p_value)
                running_max = max(running_max, adjusted)
                result.at[idx, "p_value_holm"] = running_max
    return result


# In plain language: List OAI cases confused between configured KL 1–2 and KL 3–4 groups.
def write_kl12_kl34_error_log(model_name, oai_df, probabilities, class_names):
    """Write only cross-group mistakes between configured KL 1-2 and KL 3-4 labels."""
    if not KL12_CLASS_NAMES or not KL34_CLASS_NAMES:
        return pd.DataFrame()
    name_to_index = {name: i for i, name in enumerate(class_names)}
    unknown = (set(KL12_CLASS_NAMES) | set(KL34_CLASS_NAMES)) - set(name_to_index)
    if unknown:
        raise ValueError(f"KL group names are not source class folders: {sorted(unknown)}")
    group12 = {name_to_index[name] for name in KL12_CLASS_NAMES}
    group34 = {name_to_index[name] for name in KL34_CLASS_NAMES}
    if group12 & group34:
        raise ValueError("KL 1-2 and KL 3-4 class mappings must not overlap.")

    y_true = oai_df["label"].to_numpy(dtype=np.int32)
    y_pred = np.argmax(probabilities, axis=1)
    rows = []
    for i, (true_label, predicted_label) in enumerate(zip(y_true, y_pred)):
        cross_error = (true_label in group12 and predicted_label in group34) or (
            true_label in group34 and predicted_label in group12
        )
        if cross_error:
            row = {
                "model": model_name,
                "image_path": oai_df.iloc[i]["path"],
                "true_class": class_names[true_label],
                "predicted_class": class_names[predicted_label],
                "predicted_confidence": float(probabilities[i, predicted_label]),
                "error_direction": "KL1-2_to_KL3-4" if true_label in group12 else "KL3-4_to_KL1-2",
            }
            row.update({f"prob_{class_names[j]}": float(probabilities[i, j]) for j in range(len(class_names))})
            rows.append(row)
    return pd.DataFrame(rows)


# In plain language: Repeat source-dataset training on several held-out folds.
def run_stratified_kfold(source_df, class_names):
    """Run outer stratified CV, using an inner split only for early stopping."""
    if not RUN_K_FOLD:
        return pd.DataFrame(), pd.DataFrame()
    class_counts = source_df["label"].value_counts()
    if class_counts.min() < K_FOLDS:
        raise ValueError(
            f"K-fold CV needs at least {K_FOLDS} source images per class; "
            f"smallest class has {class_counts.min()}. Reduce K_FOLDS or disable CV."
        )
    splitter = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED)
    fold_rows = []
    for model_name in CV_MODELS:
        if model_name not in CNN_MODELS:
            raise ValueError(f"CV model '{model_name}' is not in CNN_MODELS.")
        labels = source_df["label"].to_numpy(dtype=np.int32)
        for fold_index, (outer_train_idx, outer_test_idx) in enumerate(
            splitter.split(np.zeros(len(source_df)), labels), start=1
        ):
            outer_train = source_df.iloc[outer_train_idx].reset_index(drop=True)
            outer_test = source_df.iloc[outer_test_idx].reset_index(drop=True)
            fit_df, inner_val_df = train_test_split(
                outer_train,
                test_size=SOURCE_EARLY_STOP_FRACTION,
                stratify=outer_train["label"],
                random_state=SEED + fold_index,
            )
            fit_ds = make_dataset(fit_df, training=True)
            inner_val_ds = make_dataset(inner_val_df, training=False)
            outer_test_ds = make_dataset(outer_test, training=False)
            weights = None
            if USE_CLASS_WEIGHTS:
                labels_all = np.arange(len(class_names))
                class_values = compute_class_weight(
                    class_weight="balanced", classes=labels_all,
                    y=fit_df["label"].to_numpy(dtype=np.int32),
                )
                weights = {int(k): float(v) for k, v in zip(labels_all, class_values)}

            tf.keras.backend.clear_session()
            gc.collect()
            tf.keras.utils.set_random_seed(SEED + fold_index)
            model, grad_model, _, _, duration = train_model(
                model_name, fit_ds, inner_val_ds, len(class_names), weights,
                run_tag=f"kfold{fold_index}",
            )
            metrics, _, _, _ = evaluate_predictions(
                model_name, model, outer_test_ds,
                outer_test["label"].to_numpy(dtype=np.int32), class_names, duration,
                artifact_tag=f"kfold{fold_index}",
            )
            fold_rows.append({"model": model_name, "fold": fold_index, **metrics})
            del grad_model, model, fit_ds, inner_val_ds, outer_test_ds
            gc.collect()

    fold_df = pd.DataFrame(fold_rows)
    if fold_df.empty:
        return fold_df, pd.DataFrame()
    fold_df.to_csv(OUTPUT_DIR / "source_kfold_fold_metrics.csv", index=False)
    metric_names = ["accuracy", "balanced_accuracy", "macro_f1", "macro_precision",
                    "macro_recall", "macro_specificity", "roc_auc_ovr_macro"]
    summary_rows = []
    for model_name, model_rows in fold_df.groupby("model"):
        for metric_name in metric_names:
            vals = model_rows[metric_name].dropna().to_numpy()
            if len(vals) == 0:
                continue
            mean = float(np.mean(vals))
            sem = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else np.nan
            margin = float(student_t.ppf(0.975, df=len(vals)-1) * sem) if len(vals) > 1 else np.nan
            summary_rows.append({
                "model": model_name, "metric": metric_name, "mean": mean,
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "ci_95_low": max(0.0, mean - margin) if np.isfinite(margin) else np.nan,
                "ci_95_high": min(1.0, mean + margin) if np.isfinite(margin) else np.nan,
                "folds": len(vals),
            })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUTPUT_DIR / "source_kfold_summary.csv", index=False)
    return fold_df, summary_df


# In plain language: Save charts showing training and internal validation progress.
def plot_training_history(name, history):
    """Save training and validation loss/accuracy curves for a model."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.get("loss", []), label="train")
    axes[0].plot(history.get("val_loss", []), label="validation")
    axes[0].set_title(f"{name}: loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(history.get("accuracy", []), label="train")
    axes[1].plot(history.get("val_accuracy", []), label="validation")
    axes[1].set_title(f"{name}: accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{name}_training_history.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# In plain language: Draw class-by-class confidence-ranking curves for all models.
def plot_roc_comparison(all_probabilities, y_test, class_names):
    """Plot one ROC subplot per class with all CNN models overlaid."""
    n_classes = len(class_names)
    fig, axes = plt.subplots(
        n_classes,
        1,
        figsize=(8, max(5, 4 * n_classes)),
        squeeze=False,
    )

    # ROC curves need binary labels per class; use one-vs-rest labels for multiclass.
    if n_classes == 2:
        y_true_bin = np.column_stack([1 - y_test, y_test])
    else:
        y_true_bin = tf.keras.utils.to_categorical(y_test, num_classes=n_classes)

    for class_index, class_name in enumerate(class_names):
        ax = axes[class_index, 0]
        for model_name, probabilities in all_probabilities.items():
            try:
                fpr, tpr, _ = roc_curve(y_true_bin[:, class_index], probabilities[:, class_index])
                class_auc = roc_auc_score(
                    y_true_bin[:, class_index], probabilities[:, class_index]
                )
                ax.plot(fpr, tpr, linewidth=2, label=f"{model_name} (AUC={class_auc:.3f})")
            except ValueError:
                continue

        ax.plot([0, 1], [0, 1], "k--", linewidth=1)
        ax.set_title(f"One-vs-rest ROC: {class_name}")
        ax.set_xlabel("False-positive rate")
        ax.set_ylabel("True-positive rate")
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "roc_comparison_all_models.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


# In plain language: Save charts comparing accuracy metrics, model size, and prediction speed.
def plot_final_comparison(comparison_df):
    """Save grouped performance, parameter-count, and inference-time comparisons."""
    # These six measures are all on a 0–1 scale, so grouped bars are comparable.
    metric_columns = [
        "accuracy",
        "macro_f1",
        "macro_precision",
        "macro_recall",
        "macro_specificity",
        "roc_auc_ovr_macro",
    ]
    metric_labels = {
        "accuracy": "Accuracy",
        "macro_f1": "Macro F1",
        "macro_precision": "Macro precision",
        "macro_recall": "Macro recall",
        "macro_specificity": "Macro specificity",
        "roc_auc_ovr_macro": "Macro ROC-AUC (OvR)",
    }
    long_df = comparison_df[["model"] + metric_columns].melt(
        id_vars="model",
        var_name="metric",
        value_name="score",
    )
    long_df["metric"] = long_df["metric"].map(metric_labels)

    fig, ax = plt.subplots(figsize=(15, 7))
    sns.barplot(
        data=long_df,
        x="model",
        y="score",
        hue="metric",
        hue_order=list(metric_labels.values()),
        palette="colorblind",
        ax=ax,
    )
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_xlabel("CNN model")
    ax.set_title("CNN model comparison: classification metrics")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(title="Metric", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "model_performance_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(
        data=comparison_df,
        x="model",
        y="parameters",
        color="#4C72B0",
        ax=axes[0],
    )
    axes[0].set_yscale("log")
    axes[0].set_title("Total model parameter count")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].set_ylabel("Parameters (log scale)")

    sns.barplot(
        data=comparison_df,
        x="model",
        y="inference_ms_per_image",
        color="#55A868",
        ax=axes[1],
    )
    axes[1].set_title("Inference time comparison")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].set_ylabel("Milliseconds per image")

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "model_size_and_speed_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

# %%
# ---------------------- XAI COMPARISON ----------------------
# This class builds a heatmap from image regions used by the prediction.
class GradCAM:
    """Grad-CAM for models exposing convolutional maps and class probabilities."""
    def __init__(self, grad_model):
        self.grad_model = grad_model

    def generate(self, image, class_index=None):
        image_tensor = tf.convert_to_tensor(image[None], dtype=tf.float32)
        with tf.GradientTape() as tape:
            feature_maps, predictions = self.grad_model(image_tensor, training=False)
            if class_index is None:
                class_index = int(tf.argmax(predictions[0]).numpy())
            score = predictions[:, class_index]
        gradients = tape.gradient(score, feature_maps)
        if gradients is None:
            raise RuntimeError("Grad-CAM gradients are disconnected from feature maps.")
        weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
        cam = tf.reduce_sum(weights * feature_maps, axis=-1)[0]
        cam = tf.maximum(cam, 0)
        cam /= tf.reduce_max(cam) + keras.backend.epsilon()
        return cam.numpy(), class_index, predictions[0].numpy()


# In plain language: Show pixels that influence a class score while moving from a blank image to the real one.
def integrated_gradients(model, image, class_index, steps=32):
    """Integrated Gradients attribution, aggregated across RGB channels."""
    # Integrated Gradients averages gradients along a path from a black baseline
    # to the input, then weights the input-baseline difference by that average.
    x = tf.convert_to_tensor(image, dtype=tf.float32)
    baseline = tf.zeros_like(x)
    alphas = tf.linspace(0.0, 1.0, steps + 1)
    interpolated = baseline[None, ...] + alphas[:, None, None, None] * (x - baseline)[None, ...]
    with tf.GradientTape() as tape:
        tape.watch(interpolated)
        scores = model(interpolated, training=False)[:, class_index]
    grads = tape.gradient(scores, interpolated)
    avg_grads = tf.reduce_mean((grads[:-1] + grads[1:]) * 0.5, axis=0)
    attributions = (x - baseline) * avg_grads
    heatmap = tf.reduce_mean(tf.maximum(attributions, 0.0), axis=-1).numpy()
    heatmap = np.maximum(heatmap, 0)
    return heatmap / (heatmap.max() + 1e-8)


# In plain language: Hide image squares one at a time and mark where the class score drops.
def occlusion_sensitivity(model, image, class_index, patch_size=32, stride=16, batch_size=16):
    """Map the target-class probability drop when local image patches are hidden."""
    # Occlusion sensitivity hides one patch at a time. A larger target-score drop
    # means the covered region was more important to that class prediction.
    height, width = image.shape[:2]
    ys = list(range(0, max(1, height - patch_size + 1), stride))
    xs = list(range(0, max(1, width - patch_size + 1), stride))
    ys.append(max(0, height - patch_size))
    xs.append(max(0, width - patch_size))
    ys, xs = sorted(set(ys)), sorted(set(xs))
    fill = float(np.mean(image))
    masked_images, locations = [], []
    for y in ys:
        for x in xs:
            masked = image.copy()
            masked[y:min(y + patch_size, height), x:min(x + patch_size, width), :] = fill
            masked_images.append(masked)
            locations.append((y, x))

    # Batch the masked forward passes to avoid invoking the model once per patch.
    original_prob = float(model(image[None, ...], training=False)[0, class_index].numpy())
    masked_probs = []
    for start in range(0, len(masked_images), batch_size):
        batch = np.asarray(masked_images[start:start + batch_size], dtype=np.float32)
        masked_probs.extend(model(batch, training=False)[:, class_index].numpy().tolist())

    heatmap = np.zeros((len(ys), len(xs)), dtype=np.float32)
    y_index, x_index = {v: i for i, v in enumerate(ys)}, {v: i for i, v in enumerate(xs)}
    for (y, x), probability in zip(locations, masked_probs):
        heatmap[y_index[y], x_index[x]] = max(0.0, original_prob - probability)
    heatmap = cv2.resize(heatmap, (width, height), interpolation=cv2.INTER_CUBIC)
    heatmap = np.maximum(heatmap, 0)
    return heatmap / (heatmap.max() + 1e-8), original_prob


# In plain language: Read one OAI image for prediction and explanation.
def load_single_image(path):
    """Read the selected OAI image as RGB float pixels at the model input size."""
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return image.astype(np.float32)


# In plain language: Colorize an explanation map and place it on top of the image.
def overlay_heatmap(image, heatmap, alpha=0.40):
    """Blend a normalized attribution map over the RGB image for visual comparison."""
    heatmap_uint8 = np.uint8(np.clip(heatmap, 0, 1) * 255)
    color_map = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    color_map = cv2.cvtColor(color_map, cv2.COLOR_BGR2RGB).astype(np.float32)
    overlay = (1 - alpha) * np.asarray(image, dtype=np.float32) + alpha * color_map
    return np.uint8(np.clip(overlay, 0, 255))


# In plain language: Put explanation maps from the different methods side by side.
def create_xai_grid(xai_outputs, original_image, true_class_name):
    """Show original and three attribution techniques for every CNN."""
    techniques = [
        ("Grad-CAM", "gradcam"),
        ("Integrated Gradients", "integrated_gradients"),
        ("Occlusion sensitivity", "occlusion"),
        ("SHAP", "shap"),
        ("LIME", "lime"),
    ]
    fig, axes = plt.subplots(
        len(xai_outputs), len(techniques) + 1,
        figsize=(22, max(4, 3.6 * len(xai_outputs))), squeeze=False
    )
    for row, item in enumerate(xai_outputs):
        axes[row, 0].imshow(np.uint8(original_image))
        axes[row, 0].set_title(f"{item['model']}\nOriginal")
        for col, (title, key) in enumerate(techniques, start=1):
            if item.get(key) is None:
                axes[row, col].text(0.5, 0.5, f"{title}\nunavailable", ha="center", va="center")
            else:
                axes[row, col].imshow(overlay_heatmap(original_image, item[key]))
            axes[row, col].set_title(title)
        for ax in axes[row]:
            ax.axis("off")
    fig.suptitle(f"XAI method comparison | OAI true class: {true_class_name}", y=1.01)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "xai_comparison_all_models.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


# In plain language: Estimate pixel contributions by comparing predictions on blurred image versions.
def shap_image_attribution(model, image, class_index, class_names):
    """Create an image-level SHAP attribution map using a blur image masker."""
    try:
        import shap
    except ImportError as exc:
        raise ImportError("Install SHAP with `pip install shap` to enable this method.") from exc

    def predict_fn(batch):
        # SHAP sends masked batches through this adapter; model inputs are RGB 0-255.
        batch = np.asarray(batch, dtype=np.float32)
        return model(batch, training=False).numpy()

    masker = shap.maskers.Image("blur(32,32)", image.shape)
    explainer = shap.Explainer(
        predict_fn, masker, output_names=class_names, algorithm="partition", seed=SEED
    )
    explanation = explainer(
        image[None, ...], max_evals=SHAP_MAX_EVALS, batch_size=BATCH_SIZE
    )
    values = explanation.values

    # SHAP versions may return a class list or a final class axis; normalize both
    # cases to a [height, width, channels] attribution array for the target class.
    if isinstance(values, list):
        class_values = np.asarray(values[class_index])[0]
    else:
        values = np.asarray(values)
        sample_values = values[0]
        if sample_values.ndim == 4:
            class_values = sample_values[..., class_index]
        else:
            class_values = sample_values
    heatmap = np.mean(np.abs(class_values), axis=-1)
    return heatmap / (heatmap.max() + 1e-8)


# In plain language: Change image regions and estimate which ones affect the chosen class score.
def lime_image_attribution(model, image, class_index):
    """Create a LIME superpixel map for the selected class probability."""
    try:
        from lime.lime_image import LimeImageExplainer
    except ImportError as exc:
        raise ImportError("Install LIME with `pip install lime scikit-image` to enable this method.") from exc

    def predict_fn(batch):
        batch = np.asarray(batch, dtype=np.float32)
        return model(batch, training=False).numpy()

    explainer = LimeImageExplainer(random_state=SEED)
    explanation = explainer.explain_instance(
        np.uint8(np.clip(image, 0, 255)),
        classifier_fn=predict_fn,
        labels=(class_index,),
        hide_color=float(np.mean(image)),
        num_samples=LIME_NUM_SAMPLES,
        batch_size=BATCH_SIZE,
    )
    segment_weights = dict(explanation.local_exp[class_index])
    heatmap = np.zeros(explanation.segments.shape, dtype=np.float32)
    for segment_id, weight in segment_weights.items():
        # Absolute weights show strength; sign is not represented by this overlay.
        heatmap[explanation.segments == segment_id] = abs(weight)
    return heatmap / (heatmap.max() + 1e-8)


# %%
# ---------------------- COMPLETE EXPERIMENT ----------------------
# In plain language: Run training, external testing, statistical checks, robustness checks, and explanations.
def run_experiment():
    """Run source CV, source-to-OAI evaluation, robustness, uncertainty, and XAI."""
    # A is the source dataset. B (OAI) is kept outside all fitting and early-stop
    # decisions so the train-on-A/test-on-B result remains an external evaluation.
    source_df, class_names = collect_image_index(TRAIN_DATASET_DIR)
    oai_df, _ = collect_image_index(
        OAI_DATASET_DIR, class_names=class_names, class_aliases=OAI_CLASS_ALIASES
    )
    print("Source A classes:", class_names)
    print("Source A images:", len(source_df))
    print("OAI B external test images:", len(oai_df))
    print_dataset_summary(source_df, oai_df, class_names)

    # K-fold validation gives an estimate of source-domain variability. Each outer
    # fold is held out for scoring; an inner split of the remaining folds controls
    # early stopping so the outer fold is never used to choose an epoch.
    kfold_folds_df, kfold_summary_df = run_stratified_kfold(source_df, class_names)

    # Reserve part of A only for early stopping in the final A-to-B experiment.
    source_fit_df, source_val_df = train_test_split(
        source_df,
        test_size=SOURCE_EARLY_STOP_FRACTION,
        stratify=source_df["label"],
        random_state=SEED,
    )
    train_ds = make_dataset(source_fit_df, training=True)
    source_val_ds = make_dataset(source_val_df, training=False)
    oai_test_ds = make_dataset(oai_df, training=False)
    y_oai = oai_df["label"].to_numpy(dtype=np.int32)

    if USE_CLASS_WEIGHTS:
        labels = np.arange(len(class_names))
        weights = compute_class_weight(
            class_weight="balanced", classes=labels,
            y=source_fit_df["label"].to_numpy(dtype=np.int32),
        )
        class_weights = {int(label): float(weight) for label, weight in zip(labels, weights)}
        print("A training class weights:", class_weights)
    else:
        class_weights = None

    all_metrics, all_reports, all_probabilities, xai_outputs = [], [], {}, []
    robustness_rows, confidence_rows, kl_error_frames = [], [], []
    xai_sample_index = min(XAI_SAMPLE_INDEX, len(oai_df) - 1)
    xai_path = oai_df.iloc[xai_sample_index]["path"]
    xai_image = load_single_image(xai_path)
    xai_true_index = int(oai_df.iloc[xai_sample_index]["label"])

    # Each architecture receives the same A train/early-stop partition and the
    # same untouched B test set. Re-seeding and clearing sessions reduces carryover.
    for model_name in CNN_MODELS:
        tf.keras.backend.clear_session()
        gc.collect()
        tf.keras.utils.set_random_seed(SEED)

        model, grad_model, history, last_conv_name, training_seconds = train_model(
            model_name, train_ds, source_val_ds, num_classes=len(class_names),
            class_weights=class_weights, run_tag="trainA_testB",
        )
        metrics, probabilities, y_pred, report_df = evaluate_predictions(
            model_name, model, oai_test_ds, y_oai, class_names, training_seconds,
            artifact_tag="trainA_testB",
        )
        metrics["gradcam_last_conv_layer"] = last_conv_name
        metrics["evaluation_protocol"] = "train_on_A_test_on_B_OAI"
        all_metrics.append(metrics)
        all_reports.append(report_df.rename_axis("class_or_average").reset_index())
        all_probabilities[model_name] = probabilities
        plot_training_history(model_name, history)

        # Confidence intervals use stratified bootstrap resampling of B so each
        # class remains represented in every replicate.
        confidence_rows.extend(
            bootstrap_confidence_intervals(y_oai, probabilities, model_name)
        )
        robustness_rows.extend(
            evaluate_robustness(model, model_name, oai_df, y_oai, metrics)
        )
        try:
            kl_errors = write_kl12_kl34_error_log(
                model_name, oai_df, probabilities, class_names
            )
            if not kl_errors.empty:
                kl_error_frames.append(kl_errors)
        except ValueError as exc:
            print(f"KL1-2/KL3-4 log skipped for {model_name}: {exc}")

        # Explain the same B image and its ground-truth class for every model.
        prediction_vector = model(xai_image[None, ...], training=False)[0].numpy()
        predicted_index = int(np.argmax(prediction_vector))
        xai_target_index = xai_true_index
        gradcam_map, _, _ = GradCAM(grad_model).generate(xai_image, xai_target_index)
        gradcam_map = cv2.resize(gradcam_map, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)
        ig_map = integrated_gradients(model, xai_image, xai_target_index)
        occ_map, _ = occlusion_sensitivity(model, xai_image, xai_target_index)
        try:
            shap_map = shap_image_attribution(model, xai_image, xai_target_index, class_names)
        except Exception as exc:
            print(f"SHAP unavailable for {model_name}: {exc}")
            shap_map = None
        try:
            lime_map = lime_image_attribution(model, xai_image, xai_target_index)
        except Exception as exc:
            print(f"LIME unavailable for {model_name}: {exc}")
            lime_map = None
        xai_outputs.append({
            "model": model_name,
            "predicted_index": predicted_index,
            "confidence": float(prediction_vector[predicted_index]),
            "gradcam": gradcam_map,
            "integrated_gradients": ig_map,
            "occlusion": occ_map,
            "shap": shap_map,
            "lime": lime_map,
        })
        print(
            f"{model_name} on OAI B: accuracy={metrics['accuracy']:.4f}, "
            f"macro-F1={metrics['macro_f1']:.4f}, "
            f"ROC-AUC={metrics['roc_auc_ovr_macro']:.4f}"
        )
        del grad_model, model
        gc.collect()

    comparison_df = pd.DataFrame(all_metrics).sort_values(
        by=["macro_f1", "accuracy"], ascending=False
    )
    # These files are the main results: model scores, class-by-class reports,
    # statistical comparisons, robustness scores, confidence ranges, error cases,
    # and explanation images. CSV files open in spreadsheet software.
    comparison_df.to_csv(OUTPUT_DIR / "train_on_A_test_on_B_OAI_metrics.csv", index=False)
    reports_df = pd.concat(all_reports, ignore_index=True)
    reports_df.to_csv(OUTPUT_DIR / "train_on_A_test_on_B_classification_reports.csv", index=False)

    # These tests compare models on the exact same OAI cases.
    # Pairwise DeLong tests compare correlated ROC-AUCs because all models predict
    # the same OAI B cases. Tests are one-vs-rest per class with Holm correction.
    delong_df = pairwise_delong_tests(y_oai, all_probabilities, class_names)
    delong_df.to_csv(OUTPUT_DIR / "oai_pairwise_delong_tests.csv", index=False)
    robustness_df = pd.DataFrame(robustness_rows)
    robustness_df.to_csv(OUTPUT_DIR / "oai_robustness_results.csv", index=False)
    confidence_df = pd.DataFrame(confidence_rows)
    confidence_df.to_csv(OUTPUT_DIR / "oai_bootstrap_confidence_intervals.csv", index=False)

    if kl_error_frames:
        kl_errors_df = pd.concat(kl_error_frames, ignore_index=True)
    else:
        kl_errors_df = pd.DataFrame(columns=[
            "model", "image_path", "true_class", "predicted_class",
            "predicted_confidence", "error_direction",
        ])
    kl_errors_df.to_csv(OUTPUT_DIR / "kl12_vs_kl34_error_log.csv", index=False)
    if not KL12_CLASS_NAMES or not KL34_CLASS_NAMES:
        print("KL error log is empty: configure KL12_CLASS_NAMES and KL34_CLASS_NAMES.")

    plot_roc_comparison(all_probabilities, y_oai, class_names)
    plot_final_comparison(comparison_df)
    create_xai_grid(xai_outputs, xai_image, class_names[xai_true_index])
    # Save protocol and configuration details alongside tables so results remain
    # interpretable when the notebook is rerun with different class mappings.
    manifest = {
        "training_dataset_A_dir": str(TRAIN_DATASET_DIR),
        "external_test_dataset_B_dir": str(OAI_DATASET_DIR),
        "oai_class_aliases": OAI_CLASS_ALIASES,
        "output_dir": str(OUTPUT_DIR),
        "class_names": class_names,
        "source_images": int(len(source_df)),
        "source_early_stop_images": int(len(source_val_df)),
        "oai_test_images": int(len(oai_df)),
        "models": CNN_MODELS,
        "kfold_enabled": RUN_K_FOLD,
        "kfold_count": K_FOLDS if RUN_K_FOLD else None,
        "kfold_models": CV_MODELS if RUN_K_FOLD else [],
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "kl12_class_names": KL12_CLASS_NAMES,
        "kl34_class_names": KL34_CLASS_NAMES,
        "seed": SEED,
        "image_size": IMG_SIZE,
        "batch_size": BATCH_SIZE,
        "head_epochs": HEAD_EPOCHS,
        "fine_tune_epochs": FINE_TUNE_EPOCHS,
        "fine_tune_last_n_fallback": FINE_TUNE_LAST_N,
        "fine_tune_last_n_by_model": FINE_TUNE_LAST_N_BY_MODEL,
        "head_learning_rate": HEAD_LR,
        "fine_tune_learning_rate": FINE_TUNE_LR,
        "xai_methods": [
            "Grad-CAM", "Integrated Gradients", "Occlusion sensitivity", "SHAP", "LIME"
        ],
        "xai_sample_path": str(xai_path),
        "xai_true_class": class_names[xai_true_index],
    }
    with open(OUTPUT_DIR / "experiment_manifest.json", "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    print("\nTRAIN-ON-A / TEST-ON-B (OAI) RESULTS")
    print(comparison_df.to_string(index=False))
    if not kfold_summary_df.empty:
        print("\nSOURCE A STRATIFIED K-FOLD SUMMARY")
        print(kfold_summary_df.to_string(index=False))
    print(f"\nSaved validation, robustness, CI, DeLong, and error-log outputs to: {OUTPUT_DIR.resolve()}")
    return comparison_df, reports_df, xai_outputs


# Run the experiment in a notebook cell or as a Python script.
comparison_df, reports_df, xai_outputs = run_experiment()
