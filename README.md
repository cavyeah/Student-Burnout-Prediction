<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:03045E,50:0077B6,100:00B4D8&height=180&section=header&text=Student%20Burnout%20Prediction&fontSize=44&fontColor=ffffff&fontAlignY=36&desc=Explainable%20machine%20learning%20for%20early%20burnout%20risk%20detection&descSize=17&descAlignY=58" alt="banner" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python%203.10-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/XGBoost-189FDD?style=for-the-badge" alt="XGBoost" />
  <img src="https://img.shields.io/badge/LightGBM-2E8B57?style=for-the-badge" alt="LightGBM" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Status-In%20Progress-FFB703?style=flat-square" alt="In progress" />
  <img src="https://img.shields.io/badge/Burnout%20scale-EE%20%7C%20DP%20%7C%20PA-0077B6?style=flat-square" alt="MBI dimensions" />
  <img src="https://img.shields.io/badge/Synthetic%20data-CTGAN-7209B7?style=flat-square" alt="CTGAN" />
  <img src="https://img.shields.io/badge/Explainability-SHAP%20%7C%20LIME%20%7C%20DiCE-E63946?style=flat-square" alt="XAI" />
</p>

---

## Overview

Student burnout often goes unnoticed until it affects health and academic performance. This project predicts a student's **burnout level (low, moderate, high)** from survey and behavioural data such as sleep, screen time, study hours and procrastination, and explains *why* each prediction was made.

Burnout is measured on three dimensions from the Maslach Burnout Inventory:

| Dimension | Meaning |
| :---: | :--- |
| **EE** | Emotional Exhaustion |
| **DP** | Depersonalisation |
| **PA** | Personal Accomplishment |

## Pipeline

```mermaid
flowchart LR
    A[Survey + public<br/>datasets] --> B[Cleaning and<br/>merging]
    B --> C[Distribution-based<br/>augmentation]
    C --> D[CTGAN<br/>synthesis]
    D --> E[Model training<br/>XGBoost, LightGBM]
    E --> F[Explainability<br/>SHAP, LIME, DiCE]

    classDef done fill:#0077B6,stroke:#03045E,color:#ffffff
    classDef todo fill:#ADB5BD,stroke:#6C757D,color:#1a1a1a
    class A,C done
    class B,D,E,F todo
```

<p align="center">
  <img src="https://img.shields.io/badge/-Completed-0077B6?style=flat-square" alt="Completed" />
  <img src="https://img.shields.io/badge/-Planned-ADB5BD?style=flat-square" alt="Planned" />
</p>

---

## Data

| File | Rows | Content |
| :--- | :---: | :--- |
| `survey.csv` | 86 | Primary survey: sleep, study hours, screen time, procrastination, EE/DP/PA scores, self-reported burnout |
| `datasetA.csv` | 1,100 | Student stress factors (anxiety, sleep quality, study load, social support and more) |
| `datasetB.csv` | 1,000 | Screen time, sleep duration, physical activity and stress level |

## Distribution-Based Augmentation

The survey sample is small and imbalanced, so `src/02_distribution_augmentation.py` generates realistic synthetic rows until every burnout class has **40 samples**.

| Technique | Purpose |
| :--- | :--- |
| Class-wise mean / std profiles | Synthetic rows match the statistics of their own burnout class |
| Anchoring to Dataset B (70 / 30 blend) | Sleep and screen time follow real population distributions |
| Shared latent "burnout pressure" factor | Keeps realistic correlations (less sleep goes with more exhaustion) |
| Range clamping | Values stay physically valid (for example sleep between 1 and 10 hours) |

**Quality checks:** class-wise mean comparison, correlation gap between real and synthetic data, and Jensen-Shannon divergence for key features.

---

## Repository Structure

```
Student-Burnout-Prediction/
├── data/
│   ├── raw/          # survey.csv, datasetA.csv, datasetB.csv
│   └── processed/    # generated, not tracked
├── src/
│   └── 02_distribution_augmentation.py
├── REQUIREMENT.txt
└── README.md
```

## Getting Started

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r REQUIREMENT.txt
python src/02_distribution_augmentation.py
```

> [!NOTE]
> The augmentation step expects cleaned files in `data/processed/` (`burnout_cleaned.csv`, `dataset_A_cleaned.csv`, `dataset_B_cleaned.csv`), produced by the cleaning step.

---

## Roadmap

- [x] Survey design and data collection
- [x] Distribution-based augmentation with validation
- [ ] Data cleaning and merging script
- [ ] CTGAN synthetic data generation
- [ ] Baseline and boosted models with Optuna tuning
- [ ] SHAP / LIME explanations and DiCE counterfactuals ("what changes would lower this student's risk?")
- [ ] Simple web interface for self-assessment

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:00B4D8,50:0077B6,100:03045E&height=100&section=footer" alt="footer" />
</p>
