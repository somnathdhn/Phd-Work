# Conference Paper 2: Explainable Deep CNN-Based Knee Osteoarthritis Severity Prediction

This folder holds the second conference paper of the PhD work, the slides used to present it, the publisher's licence form, and the originality reports.

> **Note:** The work described here is a research study on one public dataset. It is not a clinical diagnostic tool.

## Folder contents

| File | Description |
| --- | --- |
| `Paper ID_93.pdf` | The paper (9 pages). |
| `Paper ID_93.docx` | Editable Word version of the paper, in Springer format. |
| `ICCIDC2026_Paper93_Presentation.pptx` | Conference presentation (15 slides). |
| `Copyright_93.docx` | Springer Nature "Licence to Publish" form for proceedings papers. |
| `Plagiarism Report_93.pdf` | Text-similarity report for the paper (12 pages). |
| `AI-Detetection-12-Oct-2026_....pdf` | AI-writing detection report for the paper (11 pages). |

---

## 1. The paper

**Explainable Deep CNN-Based Multi-Class Classification for Knee Osteoarthritis Severity Prediction** (Paper ID 93)

Authors: Somnath Niyogi, Divya Rao, Sonali Dattatray Prabhu, Shilpa Ankalaki
Affiliations: Manipal Institute of Technology (Manipal and Bengaluru) and the Department of Radiodiagnosis and Imaging, Kasturba Medical College Mangalore, Manipal Academy of Higher Education, India.

**Venue:** Second International Conference on Computational Intelligence and Data Communication (ICCIDC 2026), Bali, Indonesia, 26–28 November 2026.

### Aim

An earlier machine-learning study on the same dataset reached at best 81.15% accuracy (SVM) using hand-made HOG and PCA features. This paper asks whether deep CNNs can do better, and uses Grad-CAM so that the predictions can be inspected visually. The objectives are to:

1. Compare five CNNs on knee OA classification.
2. Compare the CNNs against the earlier ML baselines.
3. Identify the best architecture for Normal, Mild OA, and Severe OA.
4. Add explainable AI (Grad-CAM) heatmaps for clinical interpretability.
5. Compare computational feasibility across architectures.

### Data

- **Dataset:** Digital Knee X-ray Image Dataset (Mendeley Data), 952 images: 514 Normal (54%), 232 Mild OA (24.4%), 206 Severe OA (21.6%).
- **Split:** stratified 70/15/15 with seed 42: 666 training, 143 validation, 143 test images. The test set has 77 Normal, 35 Mild, and 31 Severe images.
- **Preprocessing:** resized to 224 × 224 pixels with ImageNet normalisation.
- **Augmentation (training only):** horizontal flip, rotation (±15°), zoom, brightness, and Gaussian noise.
- **Patient-level separation is not guaranteed.** The dataset has no patient identifiers, so images were treated as independent samples and both knees of one patient may appear across splits.

### Models and training

`CustomCNN` (three convolutional blocks, trained from scratch), `VGG16`, `ResNet50`, `DenseNet121`, and `EfficientNetB0` (all ImageNet-pretrained).

| Setting | Value |
| --- | --- |
| Optimizer / loss | Adam / categorical cross-entropy |
| Phase 1 (head only, backbone frozen) | up to 40 epochs, learning rate 3×10⁻⁴ |
| Phase 2 (fine-tuning) | last 60 backbone layers, 15 epochs, learning rate 1×10⁻⁵ |
| Batch size / seed | 32 / 42 |
| Early stopping | patience 10 epochs |
| Class weighting | not applied in final training |

### Results (held-out test set, n = 143)

| Model | Accuracy | Macro F1 | AUC-ROC |
| --- | --- | --- | --- |
| **VGG16** | **93.0%** | **90.9%** | **98.8%** |
| ResNet50 | 91.6% | 89.6% | 97.7% |
| EfficientNetB0 | 85.3% | 80.8% | 95.9% |
| DenseNet121 | 82.5% | 75.5% | 96.0% |
| CustomCNN | 65.0% | 60.1% | 83.8% |

Precision, recall, F1, specificity, and AUC are macro-averaged. They are point estimates; **no confidence intervals are reported.**

Per-class highlights:

- **VGG16:** Normal recall 1.000; Mild F1 0.848; Severe F1 0.903.
- **DenseNet121:** misses many Mild cases (Mild recall 0.400, precision 0.875).
- **EfficientNetB0:** Mild recall 0.629; inference about 38.6 ms per image.
- **CustomCNN:** weakest on Mild (F1 0.375).

### Comparison with the earlier ML baselines

| Model | Accuracy |
| --- | --- |
| VGG16 (this study) | 93.0% |
| ResNet50 (this study) | 91.6% |
| EfficientNetB0 (this study) | 85.3% |
| DenseNet121 (this study) | 82.5% |
| SVM (best ML) | 81.15% |
| Logistic Regression | 80.10% |
| LightGBM | 79.58% |
| CustomCNN (this study) | 65.0% |
| Decision Tree | 56.02% |

VGG16 improves on the best ML model by 11.85 percentage points (about 14.6% relative). Deep models cost more to train: DenseNet121 took hours on a GPU, while the SVM trained in minutes on a CPU.

The paper also cites related work. It notes that KneeNeXt (ConvNeXt + Vision Transformer) reports 97.42% precision on the same dataset, but that this is a class-level precision and cannot be compared directly with the overall accuracy reported here.

### Ablation study

- **Data augmentation:** about 6% better generalisation; without it DenseNet121 overfitted the majority class.
- **Transfer learning:** pretrained models beat from-scratch models by 18–25%.
- **Fine-tuning depth:** the last 60 layers worked best; full fine-tuning slightly overfitted.
- **Optimizer:** Adam converged faster and more smoothly than SGD.
- **Grad-CAM:** helped spot misclassifications, especially between Mild and Severe cases.

### Explainability

Grad-CAM heatmaps from the final convolutional layer are overlaid on the X-rays for all five models. For borderline Mild cases that were misclassified, the maps highlight the narrow joint-space region.

### Limitations and future work

- **Limitations:** small dataset (952 images), single source, no patient-level split, no confidence intervals, remaining class imbalance, high compute cost for the best model, and some errors that Grad-CAM cannot explain.
- **Future work:** hybrid CNN + interpretable ML (for example XGBoost), multi-institution and cross-dataset validation (OAI, MOST), more XAI methods (attention, LIME, SHAP), model compression and federated learning, multimodal and longitudinal analysis, and prospective clinical trials.

**Keywords:** deep learning, knee osteoarthritis, X-ray classification, transfer learning, explainable AI, Grad-CAM.

---

## 2. Presentation: `ICCIDC2026_Paper93_Presentation.pptx`

Fifteen slides for the ICCIDC 2026 talk:

1. Title
2. Index
3. Abstract
4. Introduction and objectives
5. Literature review
6. Research gaps
7. Proposed methodology
8. Results table
9. Model comparison chart
10. ROC analysis
11. Grad-CAM and error analysis
12. Ablation study
13. Comparative analysis against ML baselines
14. Conclusion and future work
15. References

---

## 3. Licence form: `Copyright_93.docx`

Springer Nature Switzerland AG "Licence to Publish – Proceedings Papers". It grants the publisher rights to publish the contribution, keeps copyright ownership with the author, and sets out the rights the author keeps (for example, reuse in a thesis and posting the accepted manuscript). The form has been completed and signed on behalf of the authors (dated 22 November 2026).

---

## 4. Originality reports

Both reports are for the same manuscript submission (4,853 words, submitted 10 October 2026).

| File | Description |
| --- | --- |
| `Plagiarism Report_93.pdf` | Similarity index **8%** (internet sources 6%, publications 4%, student papers 2%), followed by the list of matched sources. |
| `AI-Detetection-12-Oct-2026_....pdf` | Turnitin AI-writing report. The overview shows an asterisk in place of a percentage, which Turnitin uses when the score is below its 20% display threshold. It notes that AI detection can give false positives. |

---

## How this fits with the rest of the repository

This paper benchmarks five CNNs on a single dataset with Grad-CAM. Its future-work list (cross-dataset validation on OAI and MOST, and more XAI methods such as SHAP and LIME) is taken forward in the `Objective-1 & 2` folder.

## Citation

If you use this work, please cite the paper listed above.
