# Project Methodology

## 1. Overview

The Steel Plate Fault Classifier & Root-Cause Advisor project follows a structured Machine Learning workflow to classify steel plate faults using numerical measurements.

The methodology consists of dataset understanding, exploratory data analysis, preprocessing, model development, evaluation, explainability, metallurgy-informed advisory generation, and application development.

The objective is to develop a reliable classification pipeline while maintaining a clear distinction between model predictions and physically verified defect causes.

## 2. Dataset Collection and Understanding

The project uses the Steel Plates Faults dataset from the **UCI** Machine Learning Repository.

The dataset consists of:

- 1,**941** observations.
- 27 numerical input features.
- 7 binary target columns representing fault categories.

The seven target categories are:

## Pastry

## Z_Scratch
## K_Scatch
## Stains
## Dirtiness
## Bumps
## Other_Faults

The dataset will first be examined to understand its structure, feature distributions, target variables, and overall data quality.

## 3. Data Validation and Preprocessing

Before model development, the dataset will undergo validation and preprocessing.

The following activities will be performed:

### 3.1 Data Validation

- Verify the number of rows and columns.
- Check for missing values.
- Identify duplicate observations.
- Validate numerical feature types.
- Verify the target-label structure.
- Check whether each observation has exactly one active fault label.

### 3.2 Target Variable Preparation

The original dataset contains seven binary target columns.

These columns will be transformed into a single categorical target variable by identifying the active fault category for each observation.

This will allow the classification algorithms to perform multiclass prediction.

### 3.3 Feature Preparation

The 27 numerical input features will be separated from the target variable.

Feature distributions, unusual values, and potential outliers will be investigated.

Any scaling or transformation requirements will be determined based on the selected algorithms and the observed feature distributions.

Preprocessing operations will be fitted only on training data to prevent information leakage.

## 4. Exploratory Data Analysis

Exploratory Data Analysis (**EDA**) will be performed to understand the characteristics of the dataset before model training.

The analysis will include:

- Distribution of the seven fault categories.
- Class imbalance analysis.
- Descriptive statistics of numerical features.
- Feature distribution plots.
- Correlation analysis.
- Identification of unusual feature values.
- Comparison of feature distributions across fault categories.

Visualizations such as bar charts, histograms, box plots, and correlation heatmaps will be used to communicate the findings.

Special attention will be given to class imbalance because the number of observations differs significantly between fault categories.

## 5. Model Development

Multiple classification algorithms will be developed and compared to identify a suitable model for steel plate fault classification.

The planned models include:

### 5.1 Dummy Classifier

A baseline model will be developed to establish a reference performance level.

It will help determine whether the trained Machine Learning models provide meaningful improvement over a simple prediction strategy.

### 5.2 Logistic Regression

Logistic Regression will be used as a linear classification baseline.

It will help evaluate whether the numerical features provide sufficient linear separation between different fault categories.

### 5.3 Random Forest Classifier

Random Forest is an ensemble learning algorithm based on multiple decision trees.

It will be investigated for its ability to capture nonlinear relationships and interactions between numerical features.

### 5.4 XGBoost Classifier

XGBoost is a gradient boosting algorithm that builds decision trees sequentially to improve predictive performance.

It will be evaluated as another candidate for multiclass steel plate fault classification.

## 6. Model Training and Validation

The dataset will be divided into training and testing subsets using a stratified splitting strategy.

Stratification will help preserve the relative distribution of fault categories across the subsets.

The following approach will be considered:

- Training data: 80%
- Testing data: 20%
- Cross-validation: Stratified K-Fold cross-validation on the training data.

Cross-validation will be used to assess model stability and compare candidate algorithms.

Hyperparameter tuning will be performed where appropriate.

The test dataset will be kept separate from model selection and used for final performance evaluation.

## 7. Model Evaluation

Since the dataset contains multiple fault categories and exhibits class imbalance, model evaluation will not rely solely on accuracy.

The following evaluation metrics will be considered:

### 7.1 Accuracy

Measures the proportion of correctly classified observations.

### 7.2 Precision

Measures how many observations predicted as a particular fault category actually belong to that category.

### 7.3 Recall

Measures how many actual observations of a fault category are correctly identified.

### 7.4 F1-Score

Combines precision and recall into a single metric.

### 7.5 Macro F1-Score

Calculates the F1-score independently for each fault category and gives equal importance to every category.

Macro F1-score will be treated as an important model comparison metric because the dataset contains imbalanced fault classes.

### 7.6 Confusion Matrix

A confusion matrix will be used to investigate which fault categories are correctly identified and which categories are frequently confused with one another.

## 8. Class Imbalance Investigation

The dataset contains unequal numbers of observations across the seven fault categories.

This may cause a model to perform well on frequently occurring categories while performing poorly on less represented categories.

The project will investigate:

- Original class distribution.
- Per-class precision, recall, and F1-score.
- The effect of class weighting.
- The possible use of resampling techniques where appropriate.

Any resampling operation will be restricted to training data to avoid data leakage.

The final approach will be selected based on validation performance rather than assumptions.

## 9. Model Explainability

Model explainability techniques will be explored to understand how input features influence classification predictions.

Feature importance analysis will be used to identify numerical measurements that contribute significantly to the model's predictions.

**SHAP** (SHapley Additive exPlanations) may also be used to investigate:

- Overall feature importance.
- Direction and magnitude of feature contributions.
- Individual prediction explanations.

These explanations will help connect model behaviour with potential metallurgical interpretations.

However, feature importance alone will not establish the physical cause of a steel plate defect.

## 10. Metallurgy-Informed Advisory Layer

A separate advisory component will be developed to complement the Machine Learning classifier.

Based on the predicted fault category, the advisory layer will provide:

- A description of the predicted fault category.
- Possible metallurgical or manufacturing-related explanations.
- Suggested inspection areas.
- Potential corrective actions for further investigation.

The advisory system will be based on documented metallurgical knowledge and relevant technical references.

The suggested causes will be presented as possible explanations rather than confirmed root causes because the **UCI** dataset does not contain verified root-cause labels.

## 11. Interactive Application Development

An interactive application will be developed using Streamlit.

The application is intended to provide an accessible interface for demonstrating the classification workflow.

The planned features include:

- Numerical feature input.
- Fault category prediction.
- Prediction confidence or probability display.
- Model explanation where supported.
- Metallurgy-informed advisory information.
- Clear presentation of the classification results.

## 12. Final Project Workflow

The complete project workflow can be represented as:

## Dataset Collection

## Data Validation ## Exploratory Data Analysis ## Data Preprocessing ## Target Variable Preparation ## Model Development ## Model Training and Cross-Validation ## Hyperparameter Tuning ## Model Evaluation and Comparison ## Model Explainability ## Metallurgy-Informed Advisory Development ## Streamlit Application Development ## Documentation and Deployment

## 13. Tools and Technologies

The project is expected to use the following tools and technologies:

| Category | Tools |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Model Explainability | SHAP |
| Application Development | Streamlit |
| Development Environment | Jupyter Notebook |
| Version Control | Git and GitHub |

## 14. Expected Deliverables

The project aims to produce:

- A validated and documented dataset.
- Exploratory Data Analysis notebooks.
- Multiple trained classification models.
- A comparative model evaluation report.
- Model explainability analysis.
- A metallurgy-informed advisory component.
- An interactive Streamlit application.
- Complete technical documentation and a reproducible GitHub repository.
