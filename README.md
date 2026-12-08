# Student Placement Prediction with K-Nearest Neighbors (KNN)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/Library-scikit--learn-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A supervised machine learning classification pipeline that predicts university student placement outcomes using **K-Nearest Neighbors (KNN)** with categorical encoding, `StandardScaler` feature standardization, and systematic hyperparameter tuning over $k \in [1, 20]$.

---

## Problem Statement

Distance-based classifiers like KNN are sensitive to mixed feature scales (e.g., CGPA vs. coding skill scores) and unencoded categorical attributes. Predicting campus placement outcomes requires a clean preprocessing pipeline and careful neighbor-count selection to balance bias and variance across 10,000 student profiles.

---

## Key Features

- **Structured Preprocessing**: Drops non-predictive identifiers (`student_id`), applies one-hot encoding (`pd.get_dummies`) to categorical features (`branch`, `gender`, `hackathon_participation`), and label-encodes the binary target (`placement_status`).
- **Leakage-Free Standardization**: Fits `StandardScaler` strictly on the 80% training partition before transforming the 20% test partition.
- **Automated Hyperparameter Search**: Evaluates `KNeighborsClassifier` across $k = 1 \dots 20$ and selects the optimal $k$ automatically.
- **Comprehensive Evaluation**: Outputs accuracy, confusion matrix, full per-class precision/recall/F1 report, and sample actual-vs-predicted comparisons.

---

## Dataset Schema (`student_placement_dataset.csv`)

10,000 student records split 80/20 (8,000 train / 2,000 test):

| Feature | Type | Description |
| :--- | :--- | :--- |
| `student_id` | Identifier | Dropped prior to modeling |
| `age`, `cgpa` | Numerical | Student age and cumulative GPA |
| `gender`, `branch`, `hackathon_participation` | Categorical | One-hot encoded attributes |
| `internship_count`, `project_count`, `certifications_count` | Numerical | Practical experience indicators |
| `coding_skills_score`, `communication_skills_score`, `soft_skills_score` | Numerical | Assessment scores |
| **`placement_status`** | **Target** | Binary outcome (`Placed` / `Not Placed`) |

---

## Pipeline Workflow

```mermaid
flowchart LR
    A["student_placement_dataset.csv<br/>(10,000 rows)"] --> B["Clean & Encode<br/>One-Hot + LabelEncoder"]
    B --> C["80/20 Train-Test Split"]
    C --> D["StandardScaler<br/>(Fit on Train Only)"]
    D --> E["Grid Search<br/>k = 1..20"]
    E --> F["Best Model (k = 20)<br/>91.75% Test Accuracy"]
```

---

## Technology Stack

- **Language:** Python 3.10+
- **Libraries:** `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`

---

## Installation & Execution

```bash
git clone https://github.com/usha1101/Student_placement_KNN.git
cd Student_placement_KNN

python -m venv venv
# Windows: .\venv\Scripts\Activate.ps1
# Linux/macOS: source venv/bin/activate

pip install -r requirements.txt
python Student_Placement_KNN.py
```

> **Configuration Note:** No environment variables or API keys are required. To run headless without opening interactive plot windows, set `MPLBACKEND=Agg`.

---

## Project Structure

```text
Student_placement_KNN/
├── .gitignore
├── LICENSE
├── README.md
├── Student_Placement_KNN.py        # End-to-end preprocessing, K-tuning & evaluation script
├── requirements.txt                # Python dependencies
└── student_placement_dataset.csv   # 10,000-row student placement dataset
```

---

## Verified Execution & Model Results

Executed via `MPLBACKEND=Agg python Student_Placement_KNN.py` (2,000 test samples):

- **Optimal Neighbor Count:** `K = 20`
- **Test Accuracy:** **91.75%** (`0.9175`)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Not Placed** | 0.90 | 0.93 | 0.92 | 951 |
| **Placed** | 0.94 | 0.90 | 0.92 | 1,049 |
| **Weighted / Macro Avg** | **0.92** | **0.92** | **0.92** | **2,000** |

**Confusion Matrix:**
```text
[[889  62]
 [103 946]]
```

---

## Author

**Ushashree M** — Computer Science & Engineering, REVA University  
GitHub: [@usha1101](https://github.com/usha1101)

---

## License

This project is licensed under the [MIT License](LICENSE).
