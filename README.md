# Heart Disease Classification

A Machine Learning classification project built with Python and Scikit-learn. The project follows a structured workflow covering data inspection, cleaning, preprocessing, feature analysis, model training, evaluation, and visualization.

## Project Overview

The goal of this project is to build and evaluate machine learning models that classify whether a patient has heart disease based on available clinical features.

This project focuses on understanding the complete machine learning workflow, comparing different classification algorithms, and applying proper preprocessing techniques to ensure reliable evaluation.

## Dataset

- **Dataset:** Heart Disease (`heart.csv`)
- **Task:** Binary Classification
- **Features:** 13 input features
- **Target:** Binary classification label
- **Cleaned dataset:** 302 samples after removing duplicate records.

**Important:** The dataset is not included in this repository. Before running the notebook, place the `heart.csv` file inside the `data/raw/` directory.

### Class Distribution

After cleaning, the target distribution is:

| Class | Samples |
|---|---:|
| Class 0 | 164 |
| Class 1 | 138 |
| **Total** | **302** |

## Project Workflow

The project is developed incrementally through the following stages:

### 1. Data Loading and Initial Inspection

- Load the dataset using Pandas.
- Inspect dataset dimensions and structure.
- Review column names and data types.
- Perform initial data quality checks.

### 2. Data Cleaning

- Identify and remove duplicate records.
- Inspect the cleaned dataset.
- Examine target class distribution.

### 3. Feature Preparation and Data Splitting

- Separate input features (`X`) from the target (`y`).
- Split the dataset into training and testing sets.
- Apply stratified splitting to preserve class distribution.
- Use `random_state=42` for reproducibility.

**Split details:**

| Set | Samples |
|---|---:|
| Training | 241 |
| Testing | 61 |
| Total | 302 |

### 4. Feature Scale Inspection

- Inspect the scale and distribution of numerical features.
- Compare feature ranges.
- Identify models that may benefit from feature standardization.

### 5. Baseline and Naive Bayes Evaluation

- Establish a baseline using `DummyClassifier`.
- Train and evaluate a `GaussianNB` classifier.
- Implement a shared `evaluate_classifier()` function.
- Store evaluation results in a shared results dictionary.

### 6. Scaled Classification Models

Build Scikit-learn pipelines that apply `StandardScaler` before model training.

The following models are included:

| Model | Configuration |
|---|---|
| Logistic Regression | `max_iter=1000` |
| K-Nearest Neighbors | `k=5` |
| K-Nearest Neighbors | `k=11` |
| Support Vector Classifier | RBF kernel |

Scaling is performed inside each Pipeline to ensure that the scaler is fitted on the training data and avoid data leakage.

### 7. Tree-Based Models, Boosting & Comparison

- Implement a Decision Tree classifier.
- Implement a Random Forest classifier.
- Implement Gradient Boosting and AdaBoost classifiers.
- Evaluate all tree-based models using the shared `evaluate_classifier()` function.
- Update the overall model comparison table to include all evaluated models.
- Identify the best-performing model for each evaluation metric.
- Generate a TN, FP, FN, and TP error breakdown table.

### 8. Visualization, ROC Curves & Final Model Recommendation

- Generate an Accuracy comparison chart with a baseline reference line.
- Compare Precision, Recall, and F1-score across all evaluated models.
- Visualize confusion matrices for all models side by side.
- Plot combined ROC curves and compare ROC-AUC scores.
- Analyze False Positives (FP) and False Negatives (FN) across models.
- Identify a candidate model based on medical error costs, prioritizing lower False Negatives and using False Positives as a tie-breaker.
- Provide a final model recommendation based on the evaluation results.

## Model Evaluation

Models are evaluated using a shared evaluation workflow.

The evaluation includes:

- Accuracy
- Precision
- Recall
- F1-score
- Specificity
- Confusion Matrix
- ROC-AUC

A shared results dictionary collects model evaluation outputs and supports comparisons between classifiers.

The project also includes:

- Overall model comparison ranked by F1-score.
- Best model identification for each evaluation metric.
- Confusion matrix error breakdown (TN, FP, FN, TP).
- Accuracy and classification metrics comparison charts.
- Side-by-side confusion matrix visualizations.
- Combined ROC curves for model performance comparison.
- Medical error analysis comparing False Positives and False Negatives.
- Final candidate recommendation based on classification error costs.

**Note:** The final recommendation is based on the current test set and is intended for educational analysis only. It is not a clinical diagnosis or a validated medical deployment decision.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Git & GitHub

## Repository Structure

ML_Project/
├── data/
│   ├── raw/
│   │   └── heart.csv
│   └── processed/
├── notebooks/
│   └── 01_data_loading_checks.ipynb
├── results/
│   ├── all_models_comparison.csv
│   ├── best_models_per_metric.csv
│   ├── error_breakdown.csv
│   ├── final_model_comparison.csv
│   └── medical_error_analysis.csv
├── reports/
│   └── figures/
├── src/
└── README.md

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/oamr10790-lang/ML_Project.git
cd ML_Project
```

### 2. Prepare the Dataset

The dataset is not included in this repository.

Create the required directory:

```bash
mkdir -p data/raw
```

Place your `heart.csv` file inside the `data/raw/` directory.

### 3. Install the Required Libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `notebooks/01_data_loading_checks.ipynb` and execute the notebook cells in order.

## Development Workflow

This project is developed collaboratively using Git and GitHub.

Each project stage is implemented in a separate branch and integrated through Pull Requests after review.

The README is updated incrementally as new stages are completed.

## Project Status

**Completed stages:** Tasks 1–8

**Current focus:** Final project review, result interpretation, and documentation improvements.

## Visualizations

### Accuracy Comparison
![Accuracy Comparison](reports/figures/accuracy_comparison.png)

### Classification Metrics Comparison
![Classification Metrics](reports/figures/classification_metrics_comparison.png)

### Confusion Matrices
![Confusion Matrices](reports/figures/confusion_matrices.png)

### ROC Curves Comparison
![ROC Curves](reports/figures/roc_curves_comparison.png)
