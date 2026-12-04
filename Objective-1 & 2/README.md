# Knee OA CNN Classification: OAI Evaluation and XAI

This project trains convolutional neural networks (CNNs) to classify knee osteoarthritis (OA) severity from radiograph images. It trains on a source dataset (Dataset A), uses the Osteoarthritis Initiative (OAI) dataset as a separate external test set (Dataset B), and compares five image explanation methods.

This is a research evaluation script. It is not a clinical diagnostic tool.

## What the script does

1. Reads class-labeled image folders from Dataset A and OAI and verifies that class names align.
2. Builds an efficient TensorFlow input pipeline that reads images in batches.
3. Optionally runs stratified five-fold cross-validation on Dataset A.
4. Trains five CNN architectures on Dataset A.
5. Evaluates the trained models on OAI and reports classification, uncertainty, robustness, and AUC comparison results.
6. Produces Grad-CAM, Integrated Gradients, occlusion sensitivity, SHAP, and LIME explanations for a fixed OAI image.
7. Saves CSV tables, plots, and a JSON run manifest.

## Models

The main train-on-A/test-on-OAI experiment evaluates all models listed in `CNN_MODELS`:

- `CustomCNN`
- `VGG16`
- `ResNet50`
- `DenseNet121`
- `EfficientNetB0`

The transfer-learning networks start with ImageNet-pretrained weights. Their new classification heads are trained first, followed by fine-tuning selected final backbone layers at a lower learning rate. `CustomCNN` is trained from scratch.

## Evaluation procedures

The script runs two separate evaluations:

### Train on Dataset A, test on OAI Dataset B

- Dataset A is split into 85% for fitting and 15% for internal validation (`SOURCE_EARLY_STOP_FRACTION = 0.15`).
- The internal validation subset is used by early stopping and learning-rate callbacks to select the training checkpoint.
- All OAI images are held for external test-on-B scoring. They are not used to fit model weights or choose the stopping point.

### Five-fold cross-validation on Dataset A

- Dataset A is divided into five class-balanced outer folds.
- Each run trains on about 80% of the source images and scores on the remaining 20% outer fold.
- Within each run's 80% training portion, another 15% is held out for early stopping. This leaves about 68% of all Dataset A images for fitting, 12% for inner validation, and 20% for outer-fold scoring.
- The process repeats five times so every source image is included in an outer scoring fold once.
- Cross-validation is enabled by default (`RUN_K_FOLD = True`) and runs on `VGG16` only (`CV_MODELS = ["VGG16"]`) to limit runtime. Change `CV_MODELS` to `CNN_MODELS` to cross-validate all architectures, or to `["ResNet50"]` to run it only on ResNet50.

The OAI results are a separate cross-dataset test; they are not the internal validation split and are not one of the Dataset A cross-validation folds.

## Requirements

Use a Python environment with compatible versions of:

**Core packages**

- TensorFlow (includes Keras)
- OpenCV (`opencv-python`)
- NumPy
- pandas
- matplotlib
- seaborn
- scikit-learn
- SciPy

**Optional packages for XAI**

- SHAP (`shap`)
- LIME (`lime`)
- scikit-image (`scikit-image`), used by LIME

Install the core packages into the Python environment you plan to use. For example:

```bash
python -m pip install tensorflow opencv-python numpy pandas matplotlib seaborn scikit-learn scipy
```

To enable SHAP and LIME explanations, install their packages too:

```bash
python -m pip install shap lime scikit-image
```

TensorFlow GPU support depends on the operating system, hardware, drivers, and TensorFlow build. The script detects available GPUs and uses mixed precision only when a GPU is detected; CPU execution is supported but can take much longer. SHAP or LIME errors are caught so the rest of the experiment can continue, but the corresponding explanation may be missing.

## Dataset folder structure

Both data roots should contain one subfolder per class. The subfolder name is used as the class name, and supported image files are searched recursively.

```text
source_dataset/
├── 0Normal/
│   ├── image_001.jpg
│   └── ...
├── 1Moderate/
│   └── ...
└── 2Severe/
    └── ...

oai_dataset/
├── 0Normal/
│   └── ...
├── 1Moderate/
│   └── ...
└── 2Severe/
    └── ...
```

Supported extensions are PNG, JPG/JPEG, BMP, TIF, and TIFF. The OAI classes must represent the same severity definitions as the source classes. Folder aliases can rename equivalent folders; they cannot combine grades or make different label definitions equivalent.

## Configure before running

Open `knee_oa_cnn_oai_optimized.py` and check the configuration near the top of the file.

1. Set `TRAIN_DATASET_DIR` to the Dataset A root directory.
2. Replace the `/path/to/OAI/class_folders` placeholder in `OAI_DATASET_DIR` with the OAI root directory.
3. If equivalent class folders have different names, set `OAI_CLASS_ALIASES`. For example:

   ```python
   OAI_CLASS_ALIASES = {
       "OAI normal folder": "0Normal",
       "OAI moderate folder": "1Moderate",
       "OAI severe folder": "2Severe",
   }
   ```

   Replace the example names with the actual folder names. Confirm that each mapping preserves the same clinical label meaning.
4. If you want the KL1–2 versus KL3–4 error log, fill `KL12_CLASS_NAMES` and `KL34_CLASS_NAMES` with the exact source class-folder names appropriate to your study definitions. These are empty by default, so the log will otherwise contain no grouped errors.
5. Review `OUTPUT_DIR`. The script creates it if it does not exist. A relative path is created under the current working directory.
6. Review `CNN_MODELS`, `RUN_K_FOLD`, and `CV_MODELS` to choose the desired model runs. Cross-validating more models increases runtime substantially.

The script currently uses a hard-coded source path that is specific to its author's computer. Change that path before running it on another machine.

## Run the experiment

From a terminal, change to the directory containing the code, activate the environment with the dependencies, and run:

```bash
python knee_oa_cnn_oai_optimized.py
```

The script also has `# %%` cell markers and can be run block by block in a compatible notebook editor. The final cell starts the full experiment:

```python
comparison_df, reports_df, xai_outputs = run_experiment()
```

A complete run may take hours, especially because five-fold VGG16 cross-validation runs before the main model comparison. Set `RUN_K_FOLD = False` to skip cross-validation when you only want the main A-to-OAI experiment.

## Main configuration settings

| Setting | Current value | Purpose |
| --- | --- | --- |
| `IMG_SIZE` | `224` | Resize each image to 224 × 224 pixels. |
| `BATCH_SIZE` | `32` | Number of images processed per batch. Reduce this if memory is limited. |
| `HEAD_EPOCHS` | `40` | Maximum epochs for training the new model head. |
| `FINE_TUNE_EPOCHS` | `15` | Maximum epochs for transfer-learning fine-tuning. |
| `HEAD_LR` | `3e-4` | Learning rate for the new classification head. |
| `FINE_TUNE_LR` | `1e-5` | Lower learning rate for fine-tuning pretrained layers. |
| `PATIENCE` | `8` | Early-stopping wait after validation loss stops improving. |
| `USE_CLASS_WEIGHTS` | `False` | Optionally up-weight underrepresented training classes. |
| `USE_MIXED_PRECISION` | `True` | Enables mixed precision only when a GPU is available. |
| `XAI_SAMPLE_INDEX` | `0` | OAI row used for explanation comparison across models. |

## Metrics and additional analyses

The external OAI evaluation reports:

- Accuracy and balanced accuracy
- Macro precision, recall, F1, and specificity
- Macro one-vs-rest ROC-AUC
- Confusion matrices and per-class classification reports
- Parameter count, training time, total inference time, and inference milliseconds per image

Additional analyses include:

- Stratified bootstrap confidence intervals on OAI predictions
- Pairwise one-vs-rest DeLong AUC tests with Holm adjustment
- Robustness checks under brightness and contrast changes, Gaussian noise, and mild blur
- A KL1–2 versus KL3–4 error log when the KL groups are configured

These analyses describe performance on the chosen data and perturbations. They do not establish clinical readiness or guarantee performance on other hospitals, scanners, or patient populations.

## XAI methods

The script compares five methods using the same fixed OAI image and its true class:

- **Grad-CAM:** coarse image-region heatmap based on gradients at a convolutional layer.
- **Integrated Gradients:** pixel attributions accumulated along a path from a black baseline image.
- **Occlusion sensitivity:** measures how the class probability changes when image patches are hidden.
- **SHAP:** estimates feature contributions using a blurred-image masker.
- **LIME:** creates a local explanation from perturbed superpixel versions of the image.

By default, the same OAI example and true class are used across models. If that image is misclassified, its explanation still targets the true class. Explanations show model response patterns; they do not prove clinical causation. TCAV is not included in the current script.

## Output files

The script writes results under `OUTPUT_DIR`:

| File | Contents |
| --- | --- |
| `train_on_A_test_on_B_OAI_metrics.csv` | Main external OAI metric comparison across models. |
| `train_on_A_test_on_B_classification_reports.csv` | Combined class-by-class reports. |
| `oai_pairwise_delong_tests.csv` | Pairwise AUC tests and adjusted p-values. |
| `oai_bootstrap_confidence_intervals.csv` | Bootstrap metric estimates and confidence bounds. |
| `oai_robustness_results.csv` | Results for clean and perturbed OAI images. |
| `kl12_vs_kl34_error_log.csv` | Misclassified cases between configured KL groups. |
| `source_kfold_fold_metrics.csv` | Per-fold Dataset A cross-validation metrics. |
| `source_kfold_summary.csv` | Cross-validation averages and fold-based intervals. |
| `roc_comparison_all_models.png` | ROC curves compared by class and model. |
| `model_performance_comparison.png` | Model metric comparison chart. |
| `model_size_and_speed_comparison.png` | Parameter-count and inference-speed comparison. |
| `xai_comparison_all_models.png` | Explanation maps compared across models. |
| `experiment_manifest.json` | Run paths, class names, counts, and key configuration values. |

Additional per-model files include training-history plots, confusion-matrix plots, and individual classification-report CSVs. `source_kfold_fold_metrics.csv` and `source_kfold_summary.csv` are only created when cross-validation is enabled.

## Important interpretation notes

- **Check class mapping before interpreting any metric.** A folder-name mismatch can assign the wrong numeric label.
- **The outer cross-validation fold is not used for early stopping.** Each outer training portion has an inner validation split for this purpose.
- **The script splits image rows, not patient identifiers.** If multiple radiographs from the same patient exist, verify that patient-level separation is preserved by the source data or modify the split strategy to prevent patient overlap.
- **The OAI set is reserved for the main external test.** Do not use its results to tune hyperparameters or select the best checkpoint if reporting it as an external test result.
- **The five-fold CV and OAI test results answer different questions.** CV estimates source-dataset performance; OAI evaluates cross-dataset transfer.
- **A high score is not a clinical validation.** Independent cohorts and appropriate clinical review are required before making clinical claims.

