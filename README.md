# Credit Card Default Risk Prediction & Multi-Model Benchmarking Pipeline

An end-to-end Machine Learning and Deep Learning pipeline for predicting credit card default risk using customer demographics, repayment history, and financial behavior.

## 👤 Author

**Karan Chaudhary**

## 📌 Project Overview

This repository contains an end-to-end Machine Learning and Deep Learning pipeline designed to predict the probability of credit card defaults using consumer demographic information and monthly transaction history.

Credit default prediction is a classic **imbalanced classification problem**. This project demonstrates why relying solely on traditional metrics such as overall accuracy can be misleading and evaluates models using risk-focused metrics, including **ROC-AUC, PR-AUC (Average Precision), and Default Recall**.

The project benchmarks six machine learning and deep learning models to identify effective approaches for detecting customers who are likely to default on their credit card payments.

## 📊 The Imbalance Dilemma & Metric Justification

- **Dataset:** UCI Default of Credit Card Clients dataset, containing 30,000 client records.
- **Challenge:** The dataset contains approximately 22.12% default cases, creating an imbalanced classification problem.
- **The Accuracy Trap:** A baseline model that predicts "No Default" for every customer can achieve high accuracy while failing to identify any actual defaults.
- **Our Strategy:** We evaluate models using PR-AUC, ROC-AUC, Recall, Precision, and F1-score to understand their ability to identify high-risk customers.

**Why does this matter?**

In credit risk assessment, failing to identify a customer who will default can have significant financial consequences. Therefore, evaluating a model requires more than just measuring its overall accuracy.

## 🧹 Data Preprocessing

- **Feature merging:** `EDUCATION` has undocumented codes (0, 5, 6) and `MARRIAGE` has an undocumented code (0). They are merged into the documented "others" category (`EDUCATION` = 4, `MARRIAGE` = 3), so no rows are dropped.
- **One-hot encoding:** `SEX`, `EDUCATION` and `MARRIAGE` are categories, so they are one-hot encoded (`drop_first=True`) instead of being used as integer codes that imply a false order.
- **Feature reduction:** features with an absolute correlation above 0.9 with another feature are dropped, using the training set only. This removes `BILL_AMT2` to `BILL_AMT6`, which are near-copies of neighbouring months, leaving 21 features.
- **Scaling and split:** stratified 80/20 train/test split and standard scaling, as before.

## 🛠️ Feature Engineering

For the MLP, three financial behavior features are added to the preprocessed features.

| Feature | Description | Purpose |
|---|---|---|
| `UTIL_RATIO_1` | Credit utilization ratio for the first billing period | Measures credit utilization relative to the available credit limit. |
| `UTIL_RATIO_2` | Credit utilization ratio for the second billing period | Captures credit utilization patterns across billing periods. |
| `PAY_TO_BILL_1` | Payment-to-bill ratio | Measures payments relative to the outstanding bill amount. When there is no bill (zero or negative), the ratio is set to 1; it is capped at 2. |

`AMT_OWED_1` (bill minus payment) was removed because it is 0.98 correlated with `BILL_AMT1` and adds no new information.

## 🏆 Model Benchmarking Summary

Six different model architectures were trained and evaluated. The following table summarizes their performance.

| Model | ROC-AUC | PR-AUC | Default Recall | Default Precision | Default F1-Score | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| **Random Forest** | **0.7760** | **0.5543** | 0.5901 | **0.5010** | **0.5419** | **77.93%** |
| **XGBoost Classifier** | 0.7739 | 0.5537 | 0.6209 | 0.4766 | 0.5393 | 76.53% |
| **LightGBM Classifier** | 0.7742 | 0.5485 | 0.6051 | 0.4718 | 0.5302 | 76.28% |
| **Multi-Layer Perceptron (MLP)** | 0.7718 | 0.5426 | 0.6142 | 0.4602 | 0.5261 | 75.53% |
| **Decision Tree** | 0.7564 | 0.5113 | 0.5516 | 0.4841 | 0.5157 | 77.08% |
| **Logistic Regression** | 0.7093 | 0.4902 | **0.6300** | 0.3706 | 0.4666 | 68.15% |

All models are evaluated on the same 6,000-client test set with a 0.5 classification threshold.

### 🔑 Key Takeaways

1. **Random Forest achieved the highest PR-AUC and ROC-AUC:** PR-AUC 0.5543 and ROC-AUC 0.7760, with the best precision, F1-score and accuracy as well.
2. **XGBoost is effectively tied:** PR-AUC 0.5537 (0.0006 lower) with higher default recall (0.6209), making it an equally strong choice when catching more defaulters matters more.
3. **The tree ensembles and the MLP are close:** LightGBM, XGBoost, Random Forest and the MLP all fall within about 0.012 PR-AUC of each other.
4. **Logistic Regression achieved the highest default recall:** With a recall of 0.6300 it catches the largest share of defaulters, but its precision (0.3706) is the lowest, so it raises many false alarms.
5. **The preprocessing changes keep performance at the same level with fewer features:** merging, one-hot encoding and removing five correlated bill columns changed every model's ROC-AUC and PR-AUC by less than 0.007, while making the inputs cleaner and smaller.
6. **Metric selection depends on business objectives:** A model with higher accuracy does not necessarily identify more defaulting customers. PR-AUC, recall, and precision provide additional insight into the trade-offs involved in credit risk prediction.

## ⚙️ Technologies Used

- **Programming Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Gradient Boosting:** XGBoost, LightGBM
- **Deep Learning:** Multi-Layer Perceptron (MLP)
- **Experiment Tracking:** MLflow
- **Data Visualization:** Matplotlib
- **Development Environment:** Jupyter Notebook / Google Colab

## 🔬 Project Workflow

1. **Data Loading:** Load the UCI credit card default dataset.
2. **Exploratory Data Analysis:** Analyze customer demographics, repayment history, financial attributes, and target distribution.
3. **Data Preprocessing:** Merge undocumented category codes, one-hot encode categorical features, remove highly correlated features, and create training and testing datasets.
4. **Feature Engineering:** Derive additional financial behavior metrics from billing and payment information.
5. **Model Training:** Train six machine learning and deep learning models.
6. **Model Evaluation:** Compare models using ROC-AUC, PR-AUC, recall, precision, F1-score, and accuracy.
7. **Experiment Tracking:** Use MLflow to track experiments and model evaluation results.
8. **Performance Comparison:** Analyze the strengths and weaknesses of different classification approaches.

## 📁 Repository Structure

```text
Credit-Card-Default-Risk-Prediction/
├── default of credit card clients.xls
├── Credit_Card_Default_Pipeline.ipynb
└── README.md
```

- `default of credit card clients.xls` — Dataset used for training and evaluation.
- `Credit_Card_Default_Pipeline.ipynb` — Notebook containing data preprocessing, feature engineering, model training, evaluation, and experiment tracking.
- `README.md` — Project documentation.

## 🚀 How to Run the Project

### 1. Clone the Repository

Replace `YOUR_USERNAME` and `YOUR_REPO_NAME` with your actual GitHub username and repository name.

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
```

### 2. Install Dependencies

```bash
pip install pandas numpy scikit-learn xgboost lightgbm mlflow matplotlib jupyter xlrd
```

### 3. Launch Jupyter Notebook

```bash
jupyter notebook
```

### 4. Run the Pipeline

Open `Credit_Card_Default_Pipeline.ipynb` and execute the cells sequentially to reproduce the data preprocessing, feature engineering, model training, and evaluation workflow.

Alternatively, upload the notebook and dataset to Google Colab.

## 📚 Dataset

**Dataset:** Default of Credit Card Clients  
**Source:** UCI Machine Learning Repository

[Access the UCI Credit Card Default Dataset](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

The dataset contains customer demographic information, credit limits, repayment status, bill statements, payment amounts, and the target variable indicating default payment in the following month.

## 🎯 Future Improvements

- Hyperparameter optimization using Optuna or similar tools.
- Probability calibration for more reliable default risk estimates.
- Decision-threshold optimization based on business costs.
- Explainability using SHAP feature importance.
- Cross-validation and statistical comparison of model performance.
- Model deployment through a FastAPI inference service.
- Production monitoring for model drift and changing default rates.
- A reproducible MLflow pipeline for tracking experiments and model versions.
```
