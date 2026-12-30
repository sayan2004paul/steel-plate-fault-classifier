# Steel Plate Fault Classifier and Root Cause Advisor

## Project Documentation

---

## 1. Executive Summary

The **Steel Plate Fault Classifier and Root Cause Advisor** is an end-to-end machine learning project designed to automatically classify surface defects on steel plates and provide actionable root-cause insights for manufacturing quality control. The project leverages a real-world industrial dataset containing 1,**941** observations with 27 engineered features derived from image-based defect detection, spanning 7 distinct fault categories.

This documentation provides a comprehensive technical reference covering data understanding, exploratory analysis, feature engineering, modeling strategy, and deployment considerations.

---

## 2. Problem Statement

### 2.1 Industrial Context

Steel plate manufacturing involves continuous casting, rolling, and cooling processes. Surface defects can arise from various sources including:

- **Raw material impurities** (inclusions, slag)
- **Mechanical handling damage** (scratches, dents)
- **Thermal stresses** (cracking, warping)
- **Rolling mill issues** (roll marks, scale)
- **Environmental contamination** (stains, dirt)

Manual visual inspection is labor-intensive, inconsistent, and susceptible to human fatigue. Automated fault classification enables:

- **Real-time quality gatekeeping**
- **Reduced scrap and rework costs**
- **Root-cause traceability** (linking defects to process parameters)
- **Continuous process improvement**

### 2.2 Objective

Build a multi-class classification system that:

## Accurately predicts the **fault type** from 27 image-derived features

## Provides **interpretable root-cause guidance** for each predicted fault ## Supports **decision-making** for quality engineers

---

## 3. Dataset Overview

### 3.1 Source Files

| File | Size | Description |
|------|------|-------------|
| `Faults.NNA` | 299,482 bytes | Tab-separated raw dataset (34 columns) |
| `Faults27x7_var` | 497 bytes | Feature description file |

### 3.2 Dataset Dimensions

- **Observations:** 1,**941**
- **Input Features:** 27 (numerical)
- **Target Variables:** 7 (binary one-hot encoded)
- **Total Columns:** 34

### 3.3 Feature Schema

#### 3.3.1 Geometric Features (14 variables)

| Feature | Type | Description |
|---------|------|-------------|
| `X_Minimum` | int64 | Minimum X-coordinate of defect bounding box |
| `X_Maximum` | int64 | Maximum X-coordinate of defect bounding box |
| `Y_Minimum` | int64 | Minimum Y-coordinate (along conveyor) |
| `Y_Maximum` | int64 | Maximum Y-coordinate |
| `Pixels_Areas` | int64 | Total pixel area of defect |
| `X_Perimeter` | int64 | Perimeter along X-axis |
| `Y_Perimeter` | int64 | Perimeter along Y-axis |
| `Length_of_Conveyer` | int64 | Conveyor length context |
| `Steel_Plate_Thickness` | int64 | Plate thickness (mm) |
| `LogOfAreas` | float64 | Log-transformed area |
| `Log_X_Index` | float64 | Log-transformed X dimension |
| `Log_Y_Index` | float64 | Log-transformed Y dimension |
| `Square_Index` | float64 | Aspect ratio / squareness metric |
| `Orientation_Index` | float64 | Defect orientation (-1 to 1) |

#### 3.3.2 Luminosity Features (4 variables)

| Feature | Type | Description |
|---------|------|-------------|
| `Sum_of_Luminosity` | int64 | Aggregate brightness |
| `Minimum_of_Luminosity` | int64 | Minimum brightness |
| `Maximum_of_Luminosity` | int64 | Maximum brightness |
| `Luminosity_Index` | float64 | Normalized luminosity score |

#### 3.3.3 Edge & Position Features (5 variables)

| Feature | Type | Description |
|---------|------|-------------|
| `Edges_Index` | float64 | Edge density metric |
| `Edges_X_Index` | float64 | Horizontal edge metric |
| `Edges_Y_Index` | float64 | Vertical edge metric |
| `Outside_X_Index` | float64 | Proximity to X-boundary |
| `Outside_Global_Index` | float64 | Proximity to plate boundary |

#### 3.3.4 Material & Process Features (3 variables)

| Feature | Type | Description |
|---------|------|-------------|
| `TypeOfSteel_A300` | int64 | Binary indicator (A300 grade) |
| `TypeOfSteel_A400` | int64 | Binary indicator (A400 grade) |
| `Empty_Index` | float64 | Void/emptiness metric |

#### 3.3.5 Derived Features (2 variables)

| Feature | Type | Description |
|---------|------|-------------|
| `SigmoidOfAreas` | float64 | Sigmoid-transformed area |
| `Square_Index` | float64 | Already listed (geometric) |

---

## 4. Target Variable Definition

The 7 fault categories are binary-encoded, with exactly one active per observation (verified via assertion):

| Fault Category | Count | Percentage | Physical Description |
|----------------|-------|------------|---------------------|
| **Other_Faults** | 673 | 34.7% | Unclassified / miscellaneous defects |
| **Bumps** | 402 | 20.7% | Raised surface protrusions |
| **K_Scatch** | 391 | 20.1% | K-shaped scratch patterns |
| **Z_Scratch** | 190 | 9.8% | Z-shaped scratch patterns |
| **Pastry** | 158 | 8.1% | Pastry-like surface irregularities |
| **Stains** | 72 | 3.7% | Surface discoloration/contamination |
| **Dirtiness** | 55 | 2.8% | Particulate contamination |

### 4.1 Class Imbalance Analysis

The dataset exhibits **moderate class imbalance**:

- Majority class (`Other_Faults`) is **12.2×** larger than minority class (`Dirtiness`)
- This imbalance necessitates:
    - Stratified train/test splitting
    - Class-weighted loss functions or resampling
    - Metrics beyond accuracy (macro-F1, balanced accuracy)

---

## 5. Exploratory Data Analysis (EDA)

### 5.1 Statistical Summary

The `describe()` output reveals:

- **High skewness** in perimeter and area features (skew > 14)
- **Bimodal distributions** in luminosity features
- **Zero-inflation** in `Minimum_of_Luminosity` (min = 0)
- **Wide dynamic range** in `Y_Minimum` / `Y_Maximum` (6,**712** to 12,**987**,**692**)

### 5.2 Skewness Analysis

| Feature | Skewness | Interpretation |
|---------|----------|----------------|
| `Y_Perimeter` | 39.29 | Extreme right skew |
| `X_Perimeter` | 21.54 | Extreme right skew |
| `Pixels_Areas` | 14.08 | Extreme right skew |
| `Sum_of_Luminosity` | 7.73 | Heavy right skew |
| `Outside_X_Index` | 5.18 | Right skew |
| `Y_Minimum` / `Y_Maximum` | 2.81 | Moderate right skew |
| `Steel_Plate_Thickness` | 2.21 | Moderate right skew |
| `Edges_Y_Index` | -0.93 | Moderate left skew |

**Implication:** Log-transformation or robust scaling is recommended for linear models; tree-based models are invariant to monotonic transformations.

### 5.3 Distribution Visualization

Histogram analysis (27-panel grid) reveals:

- **Log-transformed features** (`LogOfAreas`, `Log_X_Index`, `Log_Y_Index`) show near-normal distributions
- **Binary features** (`TypeOfSteel_A300`, `TypeOfSteel_A400`, `Outside_Global_Index`) are bimodal
- **Perimeter/Area features** are heavily right-skewed with long tails

---

## 6. Data Preprocessing Pipeline

### 6.1 Target Encoding

```python df['Fault_Type'] = df[target_columns].idxmax(axis=1) ```

Converts 7 binary columns into a single categorical target with 7 classes.

### 6.2 Validation Checks

- **Assertion:** Every row has exactly one active label (`label_counts == 1`)
- **Null check:** All 1,**941** rows have non-null values across all 34 columns
- **Dtype check:** 21 int64 + 13 float64 columns

### 6.3 Train/Test Split Strategy

**Recommended:**

```python from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y  # Preserve class proportions
)
```

### 6.4 Feature Scaling

| Model Type | Scaling Recommendation |
|------------|------------------------|
| Tree-based (RF, XGBoost, LightGBM) | Not required (invariant) |
| Linear / SVM / KNN | StandardScaler or RobustScaler |
| Neural Networks | StandardScaler required |

**RobustScaler** is preferred over StandardScaler due to heavy skewness and potential outliers.

---

## 7. Feature Engineering Insights

### 7.1 Redundant Features

- `TypeOfSteel_A300` and `TypeOfSteel_A400` are **perfectly complementary** (sum = 1 always)
- `X_Minimum`/`X_Maximum` and `Y_Minimum`/`Y_Maximum` contain redundant information with derived log features

### 7.2 High-Value Features (Hypothesized)

Based on domain knowledge and skewness analysis:

1. **`LogOfAreas`** — Normalized defect size
2. **`Orientation_Index`** — Distinguishes scratch directions
3. **`Luminosity_Index`** — Separates stains/dirtiness from structural defects
4. **`Square_Index`** — Distinguishes pastry (irregular) from scratches (linear)
5. **`Edges_Index`** — Boundary sharpness for bumps vs. stains
6. **`Steel_Plate_Thickness`** — Process context (thicker plates → different defect profiles)

### 7.3 Potential Feature Interactions

- `Pixels_Areas × Orientation_Index` — Size-orientation interaction
- `Luminosity_Index × Edges_Index` — Contrast-boundary interaction
- `TypeOfSteel_A400 × Steel_Plate_Thickness` — Material-process interaction

---

## 8. Modeling Strategy

### 8.1 Baseline Models

| Model | Rationale | Expected Performance |
|-------|-----------|---------------------|
| **Logistic Regression** | Interpretable baseline | ~65-70% accuracy |
| **Random Forest** | Handles skew, captures interactions | ~78-82% accuracy |
| **XGBoost / LightGBM** | State-of-the-art tabular | ~82-86% accuracy |
| **SVM (RBF)** | Good for small-medium datasets | ~75-80% accuracy |
| **KNN** | Simple non-parametric | ~70-75% accuracy |

### 8.2 Class Imbalance Handling

**Recommended approaches (in order of preference):**

1. **Class weights** (`class_weight='balanced'` in sklearn)
2. **SMOTE** (Synthetic Minority Over-sampling)
3. **Focal loss** (for neural networks)
4. **Stratified sampling** (always)

### 8.3 Evaluation Metrics

Given class imbalance, **accuracy alone is insufficient**. Recommended metrics:

- **Macro-averaged F1** (treats all classes equally)
- **Balanced accuracy** (average recall per class)
- **Per-class precision/recall**
- **Confusion matrix** (identify systematic confusions)
- **Cohen's kappa** (agreement beyond chance)

### 8.4 Cross-Validation

**5-fold stratified cross-validation** is recommended:

```python from sklearn.model_selection import StratifiedKFold

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42) ```

---

## 9. Root Cause Advisor Design

### 9.1 Concept

The *Root Cause Advisor* module maps predicted fault types to **actionable manufacturing insights**. This bridges the gap between ML predictions and shop-floor decision-making.

### 9.2 Fault-to-Cause Mapping

| Fault Type | Likely Root Causes | Recommended Actions |
|------------|-------------------|---------------------|
| **Pastry** | Rolling mill pressure anomalies, uneven cooling | Check roll alignment, verify cooling spray patterns |
| **Z_Scratch** | Mechanical handling, guide misalignment | Inspect transfer guides, check for burrs |
| **K_Scatch** | Roll surface damage, scale buildup | Schedule roll maintenance, descaling review |
| **Stains** | Oxidation, lubricant contamination | Check atmosphere control, lubricant quality |
| **Dirtiness** | Particulate contamination, inadequate cleaning | Review cleaning protocols, filter maintenance |
| **Bumps** | Roll marks, inclusion roll-in | Inspect roll surface, review inclusion control |
| **Other_Faults** | Mixed/unclassified | Manual review required; log for pattern analysis |

### 9.3 Feature-Based Explainability

For each prediction, **SHAP** (SHapley Additive exPlanations) values can identify which features drove the classification:

- **High `Orientation_Index`** → Scratch-type fault
- **High `Luminosity_Index`** → Stain/dirtiness
- **Large `LogOfAreas`** → Bumps or Other_Faults
- **Low `Edges_Index`** → Diffuse defects (stains)

### 9.4 Implementation Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Input Features │────▶│  Trained Model   │────▶│  Fault Type     │
└─────────────────┘     └──────────────────┘     └────────┬────────┘
    │
    ┌──────────────────┐              │
    │  **SHAP** Explainer  │◀─────────────┘
    └────────┬─────────┘
    │
    ▼
    ┌──────────────────┐
    │  Root Cause      │
    │  Advisor Engine  │
    └────────┬─────────┘
    │
    ▼
    ┌──────────────────┐
    │  Actionable      │
    │  Recommendations │
    └──────────────────┘
```

---

## 10. Notebook Structure (As Implemented)

The notebook is organized into 16 executable cells:

| Cell | Purpose | Key Output |
|------|---------|------------|
| 1 | Environment check | Directory listing |
| 2 | File existence verification | File sizes |
| 3 | Raw data inspection | First 5 rows |
| 4 | Variable description load | 34 column names |
| 5 | Display configuration | Pandas settings |
| 6 | Feature/target schema definition | 34 columns |
| 7 | Data loading | DataFrame creation |
| 8 | Dataset dimensions & info | (1941, 34) |
| 9 | Target validation | Assertion pass |
| 10 | Target encoding | `Fault_Type` column |
| 11 | Class distribution | 7 classes counted |
| 12 | X/y separation | (1941, 27) / (1941,) |
| 13 | Data export | `steel_plate_prepared.csv` |
| 14 | Statistical summary | 27-feature describe |
| 15 | Skewness analysis | Ranked skewness |
| 16 | Distribution histograms | 27-panel figure |

---

## 11. Technical Stack

| Category | Tools |
|----------|-------|
| **Language** | Python 3 |
| **Data Manipulation** | pandas, numpy |
| **Visualization** | matplotlib, seaborn |
| **ML (Recommended)** | scikit-learn, XGBoost, LightGBM |
| **Explainability** | SHAP |
| **Environment** | Google Colab |

---

## 12. Project File Structure

``` steel-plate-fault-classifier/ │ ├── data/ │   ├── Faults.**NNA**                    # Raw dataset │   ├── Faults27x7_var                # Variable descriptions │   └── steel_plate_prepared.csv      # Processed dataset │ ├── notebooks/ │   └── Steel_Plate_Fault_Classifier_and_Root_Cause_Advisor.ipynb │ ├── src/ │   ├── data_loader.py │   ├── preprocessing.py │   ├── feature_engineering.py │   ├── model_training.py │   ├── evaluation.py │   └── root_cause_advisor.py │ ├── models/ │   └── trained_model.pkl │ ├── reports/ │   ├── figures/ │   └── model_performance.md │ ├── requirements.txt ├── **README**.md └── **LICENSE** ```

---

## 13. Key Findings & Insights

### 13.1 Data Quality

✅ **Strengths:**
- No missing values
- Clean binary target encoding
- Rich feature set (27 variables)
- Real industrial data

⚠️ **Challenges:**
- Moderate class imbalance (12:1 ratio)
- Extreme skewness in 5+ features
- Small dataset size (1,**941** rows) — risk of overfitting
- `Other_Faults` is a catch-all category (34.7%)

### 13.2 Modeling Implications

1. **Regularization is critical** — Small dataset + 27 features → overfitting risk
2. **Feature selection** may improve generalization
3. **Ensemble methods** (RF, XGBoost) are well-suited
4. **Stratified CV** is mandatory for reliable evaluation
5. ****SHAP** analysis** should be integrated for root-cause explainability

### 13.3 Business Value

- **Quality cost reduction:** Early defect detection reduces scrap
- **Process optimization:** Root-cause mapping enables targeted fixes
- **Knowledge capture:** Codifies institutional quality knowledge
- **Scalability:** Automated inspection scales beyond human capacity

---

## 14. Recommendations & Next Steps

### 14.1 Immediate Actions

1. **Implement baseline models** (Logistic Regression, Random Forest)
2. **Set up stratified 5-fold CV** pipeline
3. **Generate confusion matrix** to identify systematic errors
4. **Compute **SHAP** values** for top features

### 14.2 Short-Term Improvements

1. **Hyperparameter tuning** via Optuna or GridSearchCV
2. **Feature selection** using mutual information or recursive elimination
3. **Class imbalance handling** via **SMOTE** or class weights
4. **Ensemble stacking** (RF + XGBoost + LightGBM)

### 14.3 Long-Term Enhancements

1. **Deploy as **REST** **API**** (FastAPI + Docker)
2. **Build interactive dashboard** (Streamlit)
3. **Integrate with **MES**/**SCADA**** for real-time inference
4. **Collect feedback loop** for continuous model improvement
5. **Add image-based deep learning** (**CNN** on raw defect images)

---

## 15. Risk Analysis

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| Overfitting on small dataset | High | High | Regularization, CV, feature selection |
| Poor minority class recall | High | Medium | Class weights, SMOTE, threshold tuning |
| `Other_Faults` ambiguity | Medium | Medium | Sub-clustering, manual review workflow |
| Distribution shift in production | Medium | High | Monitoring, periodic retraining |
| Feature drift | Low | Medium | Statistical process control on features |

---

## 16. Conclusion

The **Steel Plate Fault Classifier and Root Cause Advisor** project establishes a solid foundation for automated quality control in steel manufacturing. The dataset is well-structured with rich geometric, luminosity, and process features enabling effective classification. The key technical challenges — class imbalance, feature skewness, and small sample size — are well-understood and have established mitigation strategies.

The project's dual focus on **accurate classification** and **actionable root-cause guidance** positions it as a practical decision-support tool for quality engineers, bridging the gap between machine learning predictions and shop-floor action.

---

## 17. References

## Buswell, R., et al. *Faults in Steel Plates* — UCI Machine Learning Repository

## Breiman, L. (2001). *Random Forests.* *Machine Learning*, 45(1), 5-32. ## Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.* *KDD '16*. ## Lundberg, S. M., & Lee, S. I. (2017). "A Unified Approach to Interpreting Model Predictions.* *NeurIPS*. ## Chawla, N. V., et al. (2002). *SMOTE: Synthetic Minority Over-sampling Technique." *JAIR*, 16, 321-357.

---
