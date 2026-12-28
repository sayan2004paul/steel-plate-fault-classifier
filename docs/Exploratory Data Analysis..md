# Exploratory Data Analysis (EDA)

## 1. Introduction

Exploratory Data Analysis (**EDA**) is an important stage of the Steel Plate Fault Classifier & Root-Cause Advisor project.

The purpose of this analysis is to understand the structure, quality, distribution, and characteristics of the **UCI** Steel Plates Faults dataset before developing Machine Learning models.

The analysis focuses on dataset validation, fault category distribution, numerical feature characteristics, class imbalance, and relationships between input variables.

## 2. Dataset Overview

The dataset used in this project is the Steel Plates Faults dataset obtained from the **UCI** Machine Learning Repository.

The dataset contains numerical measurements associated with steel plate samples and binary target variables representing different fault categories.

### Dataset Summary

| Parameter | Value |
|---|---:|
| Total observations | 1,941 |
| Total columns | 34 |
| Numerical input features | 27 |
| Target variables | 7 |
| Missing values | 0 |
| Exact duplicate rows | 0 |
| Observations with exactly one active fault label | 1,941 |

The dataset contains 27 input features and seven binary target columns.

## 3. Data Quality Assessment

An initial dataset audit was conducted to assess the reliability and consistency of the available data.

The following checks were performed:

### 3.1 Missing Values

The dataset was examined for missing or null values.

**Finding:** No missing values were identified across the dataset.

This indicates that missing-value imputation is not required for the initial dataset.

### 3.2 Duplicate Records

The dataset was checked for exact duplicate rows.

**Finding:** No exact duplicate records were identified.

### 3.3 Target Label Validation

The seven binary target columns were examined to verify the classification structure.

**Finding:** All 1,**941** observations contain exactly one active fault label.

This confirms that the dataset can be converted into a single-label multiclass classification problem.

### 3.4 Data Structure

The dataset consists of 27 numerical input features and seven binary target variables.

The input features will be analysed independently from the target variables during subsequent preprocessing and model development.

## 4. Fault Category Distribution

One of the most important observations from the initial dataset analysis is the unequal distribution of observations across the seven fault categories.

The class distribution is presented below.

| Fault Category | Observations | Percentage |
|---|---:|---:|
| Other_Faults | 673 | 34.67% |
| Bumps | 402 | 20.71% |
| K_Scatch | 391 | 20.14% |
| Z_Scratch | 190 | 9.79% |
| Pastry | 158 | 8.14% |
| Stains | 72 | 3.71% |
| Dirtiness | 55 | 2.83% |
| **Total** | **1,941** | **100%** |

### Key Observations

## Other_Faults is the most frequently represented category, accounting for approximately 34.67% of observations.

## Bumps and K_Scatch are the second and third most represented categories. ## Dirtiness is the least represented category, with only 55 observations. ## Stains also has relatively few observations compared with the majority classes. ## The distribution indicates a noticeable class imbalance.

<text weight=*medium* color=*secondary* size=*sm*>**EDA** interpretation</text>

The unequal class distribution may influence model training and evaluation. A classifier could perform well on the more frequently represented categories while failing to identify minority fault categories effectively.

Therefore, accuracy alone will not be sufficient to evaluate model performance.

## 5. Class Imbalance Analysis

Class imbalance is an important consideration for this classification problem.

The majority category, Other_Faults, contains substantially more observations than Dirtiness and Stains.

This difference may create a bias towards frequently occurring categories during model training.

To investigate this issue, the project will consider:

- Comparing precision, recall, and F1-score across all seven categories.
- Using macro-averaged evaluation metrics.
- Investigating class-weighted learning.
- Exploring resampling techniques if required.
- Comparing model performance before and after imbalance-handling strategies.

Any resampling technique will be applied only to training data to avoid information leakage.

## 6. Numerical Feature Analysis

The dataset contains 27 numerical input features.

These features will be investigated to understand their statistical properties and potential relationships with the target fault categories.

The planned analysis includes:

### 6.1 Descriptive Statistics

The following statistical measures will be examined:

- Mean
- Median
- Standard deviation
- Minimum
- Maximum
- Quartiles

These measures will help identify differences in feature scales, distributions, and variability.

### 6.2 Feature Distribution

Histograms and density plots will be used to investigate the distribution of individual numerical features.

This analysis will help identify:

- Skewed distributions.
- Unusual value concentrations.
- Potential outliers.
- Features with very limited variation.

### 6.3 Outlier Investigation

Box plots and statistical summaries will be used to investigate potential outliers.

Outliers will not automatically be removed because extreme measurements may contain useful information related to steel plate defects.

Any decision regarding outlier treatment will be based on further investigation.

### 6.4 Feature Correlation

A correlation matrix and heatmap will be used to examine relationships between numerical input features.

This analysis may help identify:

- Strongly correlated features.
- Potential redundancy.
- Groups of related measurements.
- Relationships that may influence model interpretation.

Correlation will be treated as a statistical relationship rather than evidence of causation.

## 7. Important Findings and Their Implications

The initial dataset audit provides several important observations.

| Finding | Implication for the Project |
|---|---|
| 1,941 observations | Relatively small dataset; validation strategy must be considered carefully. |
| 27 numerical features | Supports numerical feature-based classification. |
| No missing values | Missing-value imputation is not required initially. |
| No exact duplicate rows | No exact duplicate records were detected. |
| Seven fault categories | Multiclass classification is appropriate. |
| Unequal class distribution | Macro F1-score and per-class evaluation are important. |
| One active label per observation | Target conversion to a single categorical variable is possible. |

## 8. EDA Conclusion

The initial exploratory analysis confirms that the **UCI** Steel Plates Faults dataset is structurally suitable for a seven-class classification task.

The dataset contains 1,**941** observations, 27 numerical input features, and seven fault categories.

No missing values or exact duplicate rows were identified during the initial audit.

However, the unequal distribution of fault categories represents an important modelling challenge.

The next stages of the project will focus on deeper numerical feature analysis, preprocessing, feature investigation, and the development of multiple classification algorithms.

The findings from this analysis will guide the model development and evaluation strategy.

## 9. Dataset Source

****UCI** Machine Learning Repository – Steel Plates Faults**

[https://archive.ics.uci.edu/dataset/**198**/steel+plates+faults](https://archive.ics.uci.edu/dataset/**198**/steel+plates+faults)

The dataset is used for educational and research-oriented Machine Learning development.
