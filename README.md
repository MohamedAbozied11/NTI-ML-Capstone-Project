# Predictive Maintenance Machine Learning Classification

![NTI Machine Learning Capstone Project](https://img.shields.io/badge/NTI-Machine%20Learning%20Capstone-blue)
![Python](https://img.shields.io/badge/Python-3.10%2B-green)
![Scikit-Learn](https://img.shields.io/badge/Library-Scikit--Learn-orange)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

## 📌 Project Overview
This repository contains the Machine Learning Classification Capstone Project developed under the **National Telecommunication Institute (NTI)** and the **Ministry of Communications and Information Technology (MCIT)** guidelines.

The goal of this project is to build an end-to-end Machine Learning pipeline to predict **Machine Failure** in industrial manufacturing tools using the **AI4I 2020 Predictive Maintenance Dataset**.

---

## 👥 Team Members
- **Mohamed Abozied** ([@MohamedAbozied11](https://github.com/MohamedAbozied11))
- **Osama Mohamed** ([@EngOsamaMohamed](https://github.com/EngOsamaMohamed))
- **Ahmed Tarek** ([@engatemam](https://github.com/engatemam))
- **Ibraam Wael** ([@ibraamwael-arch](https://github.com/ibraamwael-arch))

---

## 🏗️ End-to-End Machine Learning Pipeline

### **Phase 1: Problem Definition**
- **Business Objective:** Predict equipment failure before it occurs to reduce maintenance downtime and operational costs.
- **Problem Type:** Imbalanced Binary Classification.
- **Target Variable:** `Machine failure` (0 = No Failure, 1 = Machine Failure).
- **Success Metrics:** Accuracy, Precision, Recall, F1-Score, and ROC-AUC Curve.

---

### **Phase 2: Data Collection & Inspection**
- **Dataset:** `ai4i2020.csv` (10,000 synthetic machine observations with 14 features).
- **Data Inspection:** Verified dataset dimensions (10,000 rows × 14 columns), column data types, duplicate check, and descriptive statistics.
- **Missing Values:** Checked for missing values (`df.isnull().sum()`) and confirmed 0 missing cells.

---

### **Phase 3: Exploratory Data Analysis (EDA)**
- **Univariate Analysis:**
  - Distribution histograms & KDE plots for numerical operational parameters (`Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`).
  - Count plots for categorical feature `Type` and target variable `Machine failure`.
- **Bivariate Analysis:**
  - Categorical vs Target analysis (`Type` vs `Machine failure`).
  - Numerical features vs Target via box plots and scatter plots (`Air Temp` vs `Process Temp`, `Rotational Speed` vs `Torque`).
- **Multivariate Analysis:**
  - Comprehensive Seaborn `pairplot` and Correlation Heatmap across all numerical features and the target.

---

### **Phase 4: Data Preprocessing**
1. **Feature Drop:** Dropped non-predictive identifier columns (`UDI`, `Product ID`) and failure cause flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) to eliminate target leakage.
2. **Outlier Treatment:** Applied Interquartile Range (IQR) capping on numerical features to bound extreme sensor readings.
3. **Categorical Encoding:** Converted categorical feature `Type` (L, M, H) into numeric format using `LabelEncoder`.
4. **Feature Scaling:** Scaled all continuous operational features using `StandardScaler` to ensure mean=0 and variance=1.
5. **Handling Class Imbalance:** Applied **SMOTE (Synthetic Minority Over-sampling Technique)** on the training set to address severe target class imbalance (~3.39% failures).

---

### **Phase 5: Modeling & Data Splitting**
- **Data Split:** 80/20 Stratified Train-Test split (`train_test_split(..., test_size=0.2, random_state=42, stratify=y)`).
- **Algorithms Evaluated:**
  1. **Random Forest Classifier** (`n_estimators=100`, `random_state=42`)
  2. **Logistic Regression** (`max_iter=1000`, `random_state=42`)

---

### **Phase 6: Model Evaluation & Results**

| Metric | Random Forest (SMOTE) | Logistic Regression (SMOTE) |
| :--- | :---: | :---: |
| **Accuracy** | **96.55%** | **75.80%** |
| **Precision** | **48.60%** | **11.45%** |
| **Recall** | **76.47%** | **89.71%** |
| **F1-Score** | **59.43%** | **20.33%** |
| **ROC-AUC** | **0.957** | **0.903** |

#### Key Insights:
- **Random Forest Classifier** achieved superior overall performance with an accuracy of **96.55%** and an ROC-AUC score of **0.957**.
- Operational features `Torque [Nm]`, `Tool wear [min]`, and `Rotational speed [rpm]` were identified as the top predictive drivers of machine failures.

---

## 📂 Repository Structure

```
├── NTI_ML_Capstone_Project_Classification.ipynb  # Primary complete end-to-end notebook
├── ai4i2020.csv                                   # Dataset file
├── requirements.txt                              # Required Python dependencies
├── .gitignore                                    # Git ignore rules
└── README.md                                     # Project documentation
```

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/MohamedAbozied11/Predictive-Maintenance-Machine-Learning-Classification.git
   cd Predictive-Maintenance-Machine-Learning-Classification
   ```

2. **Install required packages:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch Jupyter Notebook:**
   ```bash
   jupyter notebook NTI_ML_Capstone_Project_Classification.ipynb
   ```

---

## 🎓 Acknowledgments & Mentions
Special thanks to the **National Telecommunication Institute (NTI)** and the **Ministry of Communications and Information Technology (MCIT)** for providing the training guidance and capstone framework.

- **Institution:** National Telecommunication Institute (NTI)
- **Ministry:** Ministry of Communications and Information Technology (MCIT)
