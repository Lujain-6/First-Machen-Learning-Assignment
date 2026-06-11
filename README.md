# Machine Learning Classification & Comparative Analysis 📊🤖
### Predictive Modeling with Naive Bayes Frameworks

This repository contains a comprehensive machine learning project focused on data preprocessing, feature engineering, and predictive classification. The core objective is to evaluate and compare the efficacy of different **Naive Bayes** variants across two distinct dataset architectures: a complex, imbalanced multi-feature census dataset and a high-dimensional medical diagnostic dataset.

---

## 👥 Project Context & Overview
* **Project:** Machine Learning Assignment
* **Author:** Lujain Omar Bakkar
* **Group:** 1
* **Academic Institution:** Umm Al-Qura University
* **Supervised by:** Dr. Afaf Almehmadi

---

## 📌 Target Datasets & Problem Definition

The pipeline tackles two fundamental predictive problems:

### 1. Adult Census Income Dataset (UCI Repository)
* **Objective:** Classify whether an individual's annual income exceeds \$50,000 based on census demographics.
* **Dimensions:** 14 features + 1 target variable | 48,842 instances.
* **Challenges Managed:** Handling missing values (`?` characters found in `workclass`, `occupation`, and `native-country`), converting categorical text features into numerical formats, and handling highly skewed column names.

### 2. Breast Cancer Wisconsin Diagnostic Dataset
* **Objective:** Predict whether a tissue mass tumor is Malignant or Benign.
* **Dimensions:** 30 continuous mathematical features + 1 target variable | 569 instances.
* **Characteristics:** Clean dataset with no missing values, requiring uniform feature scaling to stabilize model parameters.

---

## 🔄 End-to-End Machine Learning Pipeline

The project implements a strict, modular data science lifecycle across both assignments:

```text
[Data Ingestion (ucimirepo)] ➡️ [Exploratory Data Analysis (EDA)] ➡️ [Data Cleaning & Imputation]
     ➡️ [Categorical Encoding / Feature Scaling] ➡️ [Naive Bayes Modeling] ➡️ [Comparative Evaluation]

* **Data Acquisition:** Programmatic loading using the `ucimirepo` package for smooth repository synchronization.
* **Data Cleaning & Engineering:** Imputing structural missing rows and applying encoding vectors to convert text categorical layouts into statistical arrays.
* **Model Selection & Optimization:** Implementing and fine-tuning **five** distinct variations of the Naive Bayes framework to match specific feature behaviors:
  * **GaussianNB:** For continuous, normally distributed variables.
  * **MultinomialNB:** Ideal for text classification or discrete frequency counts.
  * **BernoulliNB:** Engineered for binary or boolean feature spaces.
  * **ComplementNB:** Adapted specifically to counteract heavy class imbalances.
  * **CategoricalNB:** Optimized for discrete categorical distributions.
* **Performance Evaluation:** Tracking accuracy limits and F1-Scores across multiple experimental runs to locate the global optimal classifier.

---

## 🛠️ Tech Stack & Core Libraries
* **Language:** Python 3.x (Executed in Google Colab / Jupyter Environment)
* **Data Manipulation:** `pandas`, `numpy`
* **Machine Learning Framework:** `scikit-learn` (`sklearn.naive_bayes`, `sklearn.preprocessing`, `sklearn.metrics`)
* **Repository Client:** `ucimirepo`
