# Credit Card Fraud Detection (ML Project, Fraudulent Transaction Prediction)

![EDA](https://img.shields.io/badge/EDA-Exploratory%20Data%20Analysis-purple)
![Class Imbalance](https://img.shields.io/badge/Class%20Imbalance-SMOTE-orange)
![Pandas](https://img.shields.io/badge/Library-Pandas-150458)
![Scikit-Learn](https://img.shields.io/badge/Library-ScikitLearn-F7931E)
![Seaborn](https://img.shields.io/badge/Library-Seaborn-9cf)

## Project Overview

This project focuses on detecting credit card fraudulent transactions using machine learning techniques.  
The problem is formulated as a **binary classification task**: predicting whether a transaction is fraudulent or legitimate.

The analysis is based on the publicly available credit card transaction dataset from Kaggle (https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), containing anonymized PCA features (`V1–V28`), as well as `Time` and `Amount`.

## Project Structure

model_eval -> saved model scores and evaluation results  

credit_fraud.ipynb -> Jupyter notebook covering preprocessing, EDA, modeling, experiments, and evaluation  

models/ -> trained models saved for inference  

img/ -> visualizations and plots 

> [!WARNING]  
> Some code cells, especially those related to model training, may take significant time to run due to class imbalance handling and hyperparameter tuning.

---

## Dataset Description

- The dataset contains transactions made by credit cards in September 2013 by European cardholders.
- `Time` contains the seconds elapsed between each transaction and the first transaction in the dataset.
- `Amount` is the transaction Amount, this feature can be used for example-dependant cost-sensitive learning. 
- Target variable: `Class` (0 → Non-Fraud, 1 → Fraud)  
- Dataset is highly imbalanced (≈99.8% non-fraud / 0.17% fraud)

---

## Models Used

- KNN
- Logistic Regression
- CatBoost
- Random Forest
- XGBoost library
- LightGBM library

---

## Evaluation metrics used

- Accuracy
- Precision
- Recall
- F1
- Average Precision (AP, PR AUC)
- ROC AUC
- Kappa

---

## How to Get Started

Follow these steps to make predictions using the pre-trained XGBoost model:

1. **Import libraries**
```python
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, average_precision_score, roc_auc_score, f1_score, cohen_kappa_score
from sklearn.model_selection import train_test_split
```

2. **Prepare your input data**  
Download dataframe from the kaggle (https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
> [!NOTE]
> All preprocessing is already included in the model pipeline:
> - Amount and Time are scaled using RobustScaler()
> - V1–V28 remain unchanged  

Load the data:
```python
df = pd.read_csv('creditcard.csv')
```

3. **Create X, y**
```python
X = df.drop(columns=['Class'], axis=1)
y = df['Class']
```

4. **Split data on Train/Test folds**
```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=30, stratify=y)
```

5. **Load the pre-trained model**  
```python
model = joblib.load("models/XGBoost_model.pkl")
```

6. **Make predictions**
```python
y_pred_proba = model.predict_proba(X_test)
y_pred = np.where(y_pred_proba[:, 1] > 0.5, 1, 0)
```

7. **Get the metrics**
```python
acc = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
pr_auc = average_precision_score(y_test, y_pred_proba[:, 1])
roc_auc = roc_auc_score(y_test, y_pred_proba[:, 1])
f1 = f1_score(y_test, y_pred, average='binary')
kappa = cohen_kappa_score(y_test, y_pred)
```

---
