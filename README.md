# 🤖 Multi ML Model Hub

Interactive Streamlit application for training and evaluating multiple machine-learning models using public datasets or uploaded CSV files.

## Features

- Public dataset dropdown
- CSV upload
- Dataset preview
- Target-column selection
- Multiple feature selection
- Automatic problem-type suggestion
- Classification models
- Regression models
- K-Means and PCA can be added as a separate unsupervised module
- Missing-value handling
- Numerical/categorical preprocessing
- Feature scaling
- Train/test split
- Evaluation metrics
- Confusion matrix
- Actual vs predicted plot
- Single-record prediction
- Prediction probabilities
- Download trained `.joblib` model

## Included supervised models

### Classification
- Logistic Regression
- KNN
- Decision Tree
- Random Forest
- SVM
- Naive Bayes
- Gradient Boosting

### Regression
- Linear Regression
- Ridge
- Lasso
- Decision Tree
- Random Forest
- SVR
- Gradient Boosting

## Public datasets

- Iris
- Breast Cancer
- Wine
- Diabetes
- California Housing
- Digits

## Run locally

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Linux/macOS:

```bash
source venv/bin/activate
```

Install:

```bash
pip install -r requirements.txt
```

Run:

```bash
streamlit run app.py
```

## Project flow

Dataset → Target → Features → Preprocessing → Model → Training → Evaluation → Prediction → Model Download
