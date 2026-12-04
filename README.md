# PhD Work: Explainable AI for Knee Osteoarthritis Diagnosis

This repository stores the artifacts of PhD research on **automated knee osteoarthritis (KOA) severity grading from X-ray images using deep learning and explainable AI (XAI)**. It contains the code, papers, presentation, and supporting reports produced so far.

> **Note:** All code here is for research evaluation. It is not a clinical diagnostic tool.

## Repository structure

```text
Phd-Work/
├── Review Paper/
│   ├── A_Systematic_Review_of_Artificial_Intelligence_and_Explainable_Models_in_Knee_Osteoarthritis_Diagnosis.pdf
│   ├── knee_oa_cnn_most_xai.py.txt
│   ├── Ai_Detection_Report_13-Jul-2026_....pdf
│   ├── Palagarism Report Review Paper.pdf
│   └── README.md
├── Conference Paper 2/
│   ├── Paper ID_93.pdf / Paper ID_93.docx
│   ├── ICCIDC2026_Paper93_Presentation.pptx
│   ├── Copyright_93.docx
│   ├── Plagiarism Report_93.pdf
│   ├── AI-Detetection-12-Oct-2026_....pdf
│   └── README.md
├── Objective-1 & 2/
│   ├── knee_oa_cnn_oai_optimized.py
│   ├── Code_Walkthrough_Knee_OA_Training_OAI_Validation_XAI.docx
│   └── README.md
└── README.md
```

## Contents

### 1. `Review Paper/`: Systematic review

**A Systematic Review of Artificial Intelligence and Explainable Models in Knee Osteoarthritis Diagnosis**
Authors: Somnath Niyogi, Divya Rao, Shilpa Ankalaki, Sonali Dattatray Prabhu (Manipal Academy of Higher Education).

A PRISMA 2020 systematic review of AI and XAI methods for KOA diagnosis from radiographs and MRI.

- Seven databases searched for studies from 2018 to 2025; 590 records identified and 95 included.
- Covers diagnostic classification, Kellgren–Lawrence (KL) severity grading, progression prediction, and segmentation.
- Dominant architectures: ResNet/ResNeXt, EfficientNet, DenseNet, and ConvNeXt, with ensembles performing best.
- Gradient-based XAI (Grad-CAM, Grad-CAM++, LRP) appeared in 61% of studies; SHAP appeared in none of the 95.
- Five research gaps identified, including limited external generalisation, little clinical validation of explanations, and heavy reliance on a single benchmark dataset (OAI).

Other files in this folder:

| File | Description |
| --- | --- |
| `knee_oa_cnn_most_xai.py.txt` | Earlier version of the training and XAI script. Trains on a source dataset, validates on **MOST**, and compares Grad-CAM, Integrated Gradients, and occlusion sensitivity. Saved as `.txt`. |
| `Ai_Detection_Report_...pdf` | AI-writing detection report for the review paper. |
| `Palagarism Report Review Paper.pdf` | Plagiarism check report for the review paper. |

### 2. `Conference Paper 2/`: ICCIDC 2026 conference paper

**Explainable Deep CNN-Based Multi-Class Classification for Knee Osteoarthritis Severity Prediction** (Paper ID 93)
Authors: Somnath Niyogi, Divya Rao, Sonali Dattatray Prabhu, Shilpa Ankalaki.
Presented at the *Second International Conference on Computational Intelligence and Data Communication (ICCIDC 2026)*, Bali, Indonesia, 26–28 November.

- Compares five CNNs (CustomCNN, VGG16, ResNet50, DenseNet121, EfficientNetB0) on the Mendeley Digital Knee X-ray dataset (952 images: 514 normal, 232 mild, 206 severe).
- 70/15/15 train/validation/test split (seed 42). No patient identifiers were available, so strict patient-level separation could not be guaranteed.
- **VGG16 performed best**: 93.0% test accuracy, 90.9% macro F1, 98.8% AUC-ROC. ResNet50 followed at 91.6% accuracy.
- All pretrained models beat the earlier SVM baseline (81.15%).
- Grad-CAM is used for qualitative interpretation of model decisions.

| File | Description |
| --- | --- |
| `Paper ID_93.pdf` / `.docx` | The paper (PDF and editable Word versions). |
| `ICCIDC2026_Paper93_Presentation.pptx` | Conference slides (abstract, methodology, results, ROC analysis, Grad-CAM, ablation, conclusion). |
| `Copyright_93.docx` | Copyright/licence form for the contribution. |
| `Plagiarism Report_93.pdf` | Plagiarism check report. |
| `AI-Detetection-12-Oct-2026_...pdf` | AI-writing detection report. |

### 3. `Objective-1 & 2/`: Cross-dataset evaluation and XAI code

The main experiment script for the thesis objectives on external validation and explainability.

| File | Description |
| --- | --- |
| `knee_oa_cnn_oai_optimized.py` | Trains five CNNs on a source dataset (Dataset A), tests them on the external **OAI** dataset (Dataset B), and compares five XAI methods. |
| `Code_Walkthrough_Knee_OA_Training_OAI_Validation_XAI.docx` | Plain-language, section-by-section explanation of the script. |
| `README.md` | Full setup, configuration, and usage instructions for the script. |

**What the script does:**

- Trains `CustomCNN`, `VGG16`, `ResNet50`, `DenseNet121`, and `EfficientNetB0`.
- Evaluates on OAI: accuracy, balanced accuracy, macro precision/recall/F1/specificity, ROC-AUC, and model size and speed.
- Adds bootstrap confidence intervals, pairwise DeLong AUC tests with Holm correction, and robustness checks (brightness, contrast, noise, blur).
- Optionally runs stratified five-fold cross-validation on Dataset A (VGG16 by default).
- Generates Grad-CAM, Integrated Gradients, occlusion sensitivity, SHAP, and LIME explanations.
- Saves CSV tables, plots, and a JSON run manifest.

See [`Objective-1 & 2/README.md`](Objective-1%20%26%202/README.md) for details.

## Quick start

```bash
git clone https://github.com/somnathdhn/Phd-Work.git
cd "Phd-Work/Objective-1 & 2"

python -m pip install tensorflow opencv-python numpy pandas matplotlib seaborn scikit-learn scipy
python -m pip install shap lime scikit-image   # optional, for SHAP and LIME

# Edit TRAIN_DATASET_DIR and OAI_DATASET_DIR in the script, then:
python knee_oa_cnn_oai_optimized.py
```

The datasets are **not** included in this repository. Each dataset root should contain one subfolder per severity class (for example `0Normal/`, `1Moderate/`, `2Severe/`). The paths in the scripts are set for the author's machine and must be changed before running elsewhere.

## Datasets referenced

| Dataset | Used for |
| --- | --- |
| Mendeley Digital Knee X-ray | Conference paper experiments (952 images, 3 classes). |
| Osteoarthritis Initiative (OAI) | External test set in the cross-dataset evaluation. |
| Multicenter Osteoarthritis Study (MOST) | External validation set in the earlier script in `Review Paper/`. |

OAI and MOST have their own access terms. Obtain them from the original providers.

## Important notes

- **Not for clinical use.** Results describe performance on specific datasets and do not establish clinical readiness.
- **Check class mapping** between datasets before interpreting any metric. Folder aliases only rename folders; they do not make different label definitions equivalent.
- **Patient-level splits** are not enforced by the scripts. Verify there is no patient overlap between train and test images.
- Do not use the external test set to tune hyperparameters or select checkpoints if reporting it as an unbiased external result.

## Authors

Somnath Niyogi, Manipal Institute of Technology, Manipal Academy of Higher Education, in collaboration with Divya Rao, Shilpa Ankalaki, and Sonali Dattatray Prabhu.

## Citation

If you use this work, please cite the corresponding papers listed above.
