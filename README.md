# Bias Audit of a Hiring Algorithm

### Evaluating Fairness and Reducing Demographic Bias in Machine Learning

## Overview

Machine learning models are increasingly used to support hiring decisions. However, these models may produce biased predictions across demographic groups, potentially leading to unfair outcomes for candidates.

This project examines a hiring classification model to identify demographic disparities, evaluate fairness, apply bias mitigation techniques, and explain individual predictions using Explainable AI.

The objective is to understand how fairness metrics can be used to audit a hiring algorithm and how bias mitigation techniques can influence model predictions.

## Objectives

- Build a machine learning classifier for hiring prediction.
- Evaluate demographic disparities in model predictions.
- Measure Demographic Parity and Equalized Odds.
- Apply bias mitigation using IBM AI Fairness 360.
- Compare model performance before and after bias mitigation.
- Explain individual hiring predictions using SHAP.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- IBM AI Fairness 360 (AIF360)
- SHAP
- Google Colab

## Dataset

The project uses a recruitment dataset containing candidate-related features and hiring outcomes.

The dataset includes demographic and assessment-related attributes such as:

- Age
- Gender
- Test Result
- Living Area
- Hiring Decision

The target variable is:

`Should-hire(target)`

The sensitive attribute considered for fairness evaluation is:

`Gender(feature,sensitive)`

The dataset contains 225 records and 21 columns.

## Project Workflow

### 1. Data Loading and Preprocessing

- Load the recruitment dataset.
- Encode gender as a numerical sensitive attribute.
- Select relevant features for classification.
- Handle missing values.
- Prepare the target variable.

### 2. Train-Test Split

The dataset is divided into:

- Training Set: 60%
- Validation Set: 20%
- Testing Set: 20%

The split uses stratification and a fixed random state for reproducibility.

### 3. Hiring Classification Model

A Random Forest Classifier is trained to predict whether a candidate should be hired.

The baseline model is evaluated using:

- Accuracy
- Classification Report

### 4. Fairness Evaluation

IBM AI Fairness 360 is used to evaluate demographic disparities.

The following fairness metrics are calculated:

**Demographic Parity**

Measures the difference in positive prediction rates between unprivileged and privileged groups.

**Equalized Odds**

Measures the difference in error-related rates across demographic groups, considering both true positive and false positive rates.

Average Odds Difference is also calculated as an additional fairness metric.

### 5. Bias Mitigation

Two bias mitigation approaches are applied.

**Reweighing**

A preprocessing technique that assigns different weights to training instances to reduce bias associated with protected attributes.

**Equalized Odds Post-processing**

A post-processing technique that adjusts predictions to reduce disparities in equalized odds.

### 6. Model Comparison

The performance and fairness metrics of the following models are compared:

- Original Random Forest Classifier
- Reweighed Random Forest Classifier
- Post-processed Classifier

The comparison helps analyze the relationship between predictive performance and fairness.

### 7. Explainable AI using SHAP

SHAP is used to explain an individual candidate's prediction.

A SHAP waterfall plot illustrates how different input features contribute to the model's prediction.

This helps make model decisions more interpretable to stakeholders.

## Results

The notebook calculates accuracy and fairness metrics before and after bias mitigation.

The results can be used to analyze:

- Changes in demographic parity
- Changes in equalized odds
- Changes in classification accuracy
- Feature contributions to individual predictions

Fairness mitigation does not necessarily eliminate all bias. Its effectiveness should be evaluated using the calculated metrics.

## Repository Structure

```text
hiring-algorithm-bias-audit/
│
├── bias_detect.ipynb
├── 2025-fairness-recruitment-dataset.csv
├── README.md
└── requirements.txt
```

## Installation

Install the required libraries:

```bash
pip install pandas numpy matplotlib scikit-learn shap aif360
```

For the AIF360 algorithms used in this notebook, additional dependencies may be required depending on the environment.

## How to Run

1. Clone or download this repository.
2. Open `bias_detect.ipynb` in Google Colab or Jupyter Notebook.
3. Upload the recruitment dataset if using Google Colab.
4. Install the required dependencies.
5. Run the notebook cells sequentially.
6. Review the fairness metrics, model comparison, and SHAP visualization.

## Key Learning Outcomes

- Understanding fairness in machine learning.
- Evaluating demographic disparities in classification models.
- Using IBM AI Fairness 360 for bias auditing.
- Applying preprocessing and post-processing bias mitigation.
- Understanding the fairness-accuracy trade-off.
- Explaining machine learning predictions using SHAP.

## Disclaimer

This project is an educational fairness audit of a hiring classification model.

The model is not intended for real-world recruitment or employment decisions. Fairness metrics provide useful indicators but do not guarantee that a model is free from bias or suitable for deployment.

## Author

Developed as part of a Machine Learning case study on AI fairness and responsible machine learning.
