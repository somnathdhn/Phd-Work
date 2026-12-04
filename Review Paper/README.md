# Review Paper: AI and Explainable Models in Knee Osteoarthritis Diagnosis

This folder holds the systematic review manuscript, the supporting experiment script, and the originality reports for the review.

> **Note:** The code in this folder is for research evaluation only. It is not a clinical diagnostic tool.

## Folder contents

| File | Description |
| --- | --- |
| `A_Systematic_Review_of_Artificial_Intelligence_and_Explainable_Models_in_Knee_Osteoarthritis_Diagnosis.pdf` | The review manuscript (33 pages). |
| `knee_oa_cnn_most_xai.py.txt` | Python script that trains five CNNs, validates them on the external MOST dataset, and compares three XAI methods. Saved with a `.txt` extension. |
| `Ai_Detection_Report_13-Jul-2026_....pdf` | AI-writing detection report for the manuscript (35 pages). |
| `Palagarism Report Review Paper.pdf` | Plagiarism (text-similarity) report for the manuscript (38 pages). |

---

## 1. The review paper

**A Systematic Review of Artificial Intelligence and Explainable Models in Knee Osteoarthritis Diagnosis**

Authors: Somnath Niyogi, Divya Rao, Shilpa Ankalaki, Sonali Dattatray Prabhu
Affiliations: Manipal Institute of Technology (Manipal and Bengaluru) and Kasturba Medical College, Mangalore, Manipal Academy of Higher Education, Karnataka, India.

### Aim

Knee osteoarthritis (KOA) affects over 250 million people worldwide. Deep learning can grade it from radiographs, but poor interpretability slows clinical adoption. The review synthesises evidence on AI and explainable AI (XAI) for KOA diagnosis from radiographs and MRI.

### Method

- Follows **PRISMA 2020**. The protocol was written in advance and is available on request; it was not registered with PROSPERO.
- Searches run on 23 December 2025 across seven sources: Scopus, PubMed, Google Scholar, ArXiv, IEEE RBME, Frontiers in Radiology, and MDPI Diagnostics.
- Covers studies published between January 2018 and December 2025.
- Selection: 590 records found, 461 duplicates removed, 129 screened by two independent reviewers (a third resolved disagreements), and **95 studies included**.
- Narrative synthesis. No meta-analysis was done because study designs, datasets, and evaluation protocols differ too much.

### Key findings

- **Architectures:** ResNet/ResNeXt (44.2% of studies), EfficientNet (29.5%), DenseNet (25.3%), and ConvNeXt (8.4%) dominate. Ensembles perform best (accuracy 76–96%, AUC 0.88–0.93, Cohen's κ 0.83–0.88).
- **Tasks:** diagnostic classification, Kellgren–Lawrence (KL) severity grading, progression prediction, and anatomical segmentation.
- **Modality:** plain radiographs in 92.6% of studies; MRI in only 7.4%.
- **Datasets:** the Osteoarthritis Initiative (OAI) is used in 65.3% of studies, MOST in 18.9%, and private datasets in 29.5%.
- **XAI methods:** gradient-based methods (Grad-CAM, Grad-CAM++, LRP) predominate (61% of studies). Perturbation-based (LIME, 5%) and reconstruction-based methods (GAN anomaly maps, 5%) are under-used. **SHAP appears in none of the 95 studies.**
- **Clinical validation:** only 3 of 58 Grad-CAM studies had radiologists evaluate the saliency maps. Only 15.8% of studies performed external validation.

### Research gaps identified

1. Limited external generalisation across demographic cohorts.
2. Shallow post-hoc interpretability without clinical validation.
3. Over-reliance on a single benchmark dataset (OAI).
4. Inadequate reporting of acquisition metadata.
5. No causal explanations linking model decisions to established radiological biomarkers.

### Future directions proposed

Causal and counterfactual XAI frameworks, prospective multi-site validation, integration of clinical data with imaging biomarkers, standardised explainability benchmarks, and ethical and regulatory frameworks.

**Keywords:** knee osteoarthritis, deep learning, explainable AI, CNN, Grad-CAM, medical imaging, X-ray, MRI, interpretability, PRISMA.

---

## 2. Experiment script: `knee_oa_cnn_most_xai.py.txt`

This script is a hands-on companion to the review's findings. It trains CNNs on a source dataset, validates them on an external cohort (MOST), and compares XAI methods, including perturbation-based ones that the review found under-used.

To run it, rename the file to `knee_oa_cnn_most_xai.py`.

### What it does

1. Indexes class-labelled image folders for the training set and the MOST set, and checks that class names align.
2. Streams images with `tf.data` instead of loading everything into memory.
3. Trains five models using the correct ImageNet preprocessing for each, with augmentation applied only during training.
4. Validates on MOST and writes metrics, plots, and a run manifest.
5. Generates XAI maps for one fixed MOST image, explaining the true class for every model.

### Models

`CustomCNN` (trained from scratch), `VGG16`, `ResNet50`, `DenseNet121`, and `EfficientNetB0`.

Transfer-learning models train a new classification head first (up to 40 epochs, learning rate 3e-4). They then fine-tune the last 60 backbone layers at a lower rate (up to 15 epochs, learning rate 1e-5). Early stopping uses a patience of 8 epochs.

### XAI methods compared

- **Grad-CAM:** gradient-based heatmap from the last convolutional layer.
- **Integrated Gradients:** pixel attributions accumulated along a path from a baseline image.
- **Occlusion sensitivity:** change in class probability when image patches are hidden.

### Metrics reported

Accuracy, balanced accuracy, macro precision, recall, F1, and specificity, macro one-vs-rest ROC-AUC, confusion matrices, per-class reports, parameter count, training time, and inference time.

### Requirements

```bash
python -m pip install tensorflow opencv-python numpy pandas matplotlib seaborn scikit-learn
```

A GPU is detected automatically and used with mixed precision when available. CPU runs work but are much slower.

### Dataset layout

Both dataset roots need one subfolder per severity class. Supported formats are PNG, JPG/JPEG, BMP, and TIF/TIFF.

```text
dataset_root/
├── class_0/
│   ├── image_001.jpg
│   └── ...
├── class_1/
└── class_2/
```

### Configure and run

Edit the settings near the top of the script:

| Setting | Purpose |
| --- | --- |
| `TRAIN_DATASET_DIR` | Source (training) dataset root. The default is a path on the author's machine and must be changed. |
| `MOST_DATASET_DIR` | MOST dataset root. Currently a `/path/to/MOST/class_folders` placeholder. |
| `MOST_CLASS_ALIASES` | Maps MOST folder names to training class names if they differ. Renames folders only; it cannot merge or redefine grades. |
| `OUTPUT_DIR` | Where results are saved (default `knee_oa_most_validation_xai_outputs`). |
| `CNN_MODELS` | Which of the five architectures to run. |
| `SEED`, `IMG_SIZE`, `BATCH_SIZE` | Reproducibility seed (42), image size (224), batch size (32). |
| `XAI_SAMPLE_INDEX` | Which MOST image is explained for every model. |

Then run:

```bash
python knee_oa_cnn_most_xai.py
```

The script also has `# %%` cell markers for running block by block in a notebook editor.

### Output files

| File | Contents |
| --- | --- |
| `most_validation_model_metrics.csv` | Metric comparison across models. |
| `most_validation_classification_reports.csv` | Combined per-class reports. |
| `<model>_classification_report.csv` | Per-model class report. |
| `<model>_confusion_matrices.png` | Per-model confusion matrices. |
| `<model>_training_history.png` / `<model>_<phase>_history.csv` | Training curves and logs. |
| `roc_comparison_all_models.png` | ROC curves by class and model. |
| `model_performance_comparison.png` | Metric comparison chart. |
| `model_size_and_speed_comparison.png` | Parameter count and inference speed. |
| `xai_comparison_all_models.png` | Grad-CAM, Integrated Gradients, and occlusion maps for all models. |
| `experiment_manifest.json` | Paths, class names, image counts, and settings for the run. |

### Interpretation notes

- **MOST is used for early stopping and model comparison.** Reported scores are therefore not a fully unbiased final estimate; a separate independent test cohort is still needed.
- **Check the class mapping** between the training set and MOST before trusting any metric. A folder-name mismatch silently assigns the wrong label.
- **The script splits images, not patients.** If one patient contributes several radiographs, verify patient-level separation in the data.
- **Explanations show model response patterns.** They do not prove clinical causation.

---

## 3. Originality reports

Both reports are for the same manuscript submission (11,751 words, submitted 13 July 2026).

| File | Description |
| --- | --- |
| `Ai_Detection_Report_13-Jul-2026_....pdf` | Turnitin AI-writing report. The overview shows an asterisk in place of a percentage, which Turnitin uses when the score falls below its 20% display threshold. The report notes that AI detection can give false positives. |
| `Palagarism Report Review Paper.pdf` | Text-similarity report. It shows the manuscript with matched passages highlighted (on the first page these are mainly the author-affiliation lines) and lists the matched internet and publication sources. |

---

## How the files relate

The review paper identifies gaps in the literature: heavy reliance on one dataset, little external validation, and under-use of perturbation-based XAI. The script puts those points into practice by testing across datasets (source to MOST) and by comparing several XAI methods on the same image. The later cross-dataset and five-method work is in the `Objective-1 & 2` folder.

## Citation

If you use this work, please cite the review paper listed above.
