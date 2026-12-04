# Review Paper: AI and Explainable Models in Knee Osteoarthritis Diagnosis

This folder holds the systematic review manuscript and the originality reports (AI-writing detection and plagiarism) for it.

## Folder contents

| File | Description |
| --- | --- |
| `A_Systematic_Review_of_Artificial_Intelligence_and_Explainable_Models_in_Knee_Osteoarthritis_Diagnosis.pdf` | The review manuscript (33 pages). |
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

## 2. Originality reports

Both reports are for the same manuscript submission (11,751 words, submitted 13 July 2026).

| File | Description |
| --- | --- |
| `Ai_Detection_Report_13-Jul-2026_....pdf` | Turnitin AI-writing report. The overview shows an asterisk in place of a percentage, which Turnitin uses when the score falls below its 20% display threshold. The report notes that AI detection can give false positives. |
| `Palagarism Report Review Paper.pdf` | Text-similarity report. It shows the manuscript with matched passages highlighted (on the first page these are mainly the author-affiliation lines) and lists the matched internet and publication sources. |

---

## Related work

The gaps identified in this review (heavy reliance on one dataset, little external validation, under-use of perturbation-based XAI) motivate the experiments in the `Objective-1 & 2` folder of this repository.

## Citation

If you use this work, please cite the review paper listed above.
