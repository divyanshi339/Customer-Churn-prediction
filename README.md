# Customer Churn Prediction

A Machine Learning project that predicts whether a customer is likely to leave a service or continue using it. The project uses Logistic Regression to identify potential customer churn and helps businesses understand customer behavior.

## 🚀 Live Demo

**[Click here to try Customer Churn Prediction](https://customer-churn-prediction-kjnvtmspka9atct5daxzjq.streamlit.app/)**

## Overview

Customer churn is a major challenge for businesses because losing existing customers can impact revenue and growth.

This project analyzes customer data and builds a classification model to predict customer churn using Machine Learning. It also provides an interactive web interface using Streamlit.

## Features

- Customer churn prediction using Machine Learning.
- Exploratory Data Analysis (EDA).
- Data preprocessing and feature scaling.
- Logistic Regression classification model.
- Hyperparameter tuning using GridSearchCV.
- Model evaluation using classification metrics.
- Interactive Streamlit web application.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Plotly
- Joblib

## Machine Learning Workflow

1. Data Collection
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis
4. Feature Selection
5. Feature Scaling using StandardScaler
6. Model Training using Logistic Regression
7. Hyperparameter Tuning using GridSearchCV
8. Model Evaluation
9. Deployment using Streamlit

## Model Performance

| Metric | Result |
|---|---:|
| Algorithm | Logistic Regression |
| Test Accuracy | 88.5% |
| Hyperparameter Tuning | GridSearchCV |
| Best C | 0.01 |
| Best Solver | lbfgs |

*Note: Accuracy is based on the current test evaluation.*

## Project Structure

```text
Customer-Churn-Prediction/
│
├── app.py
├── requirements.txt
├── logistic_model.pkl
├── scaler.pkl
├── notebooks/
│   └── Customer_Churn_Analysis.ipynb
├── dataset/
│   └── customer_churn.csv
└── README.md
```

*Update filenames and folders according to your actual project structure.*

## Installation and Setup

**1. Clone the repository**

```bash
git clone YOUR_REPOSITORY_URL
```

**2. Navigate to the project folder**

```bash
cd Customer-Churn-Prediction
```

**3. Install dependencies**

```bash
python -m pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
python -m streamlit run app.py
```

## Future Improvements

- Experiment with Random Forest and other classification algorithms.
- Improve churn detection using class balancing and threshold tuning.
- Add more interactive visualizations.
- Deploy the application online.

## Learning Outcomes

- Understanding classification problems.
- Practical implementation of Logistic Regression.
- Experience with EDA and feature engineering.
- Hyperparameter optimization using GridSearchCV.
- Building interactive ML applications using Streamlit.

---

**Author:** Divyanshi Patkar

**Domain:** Artificial Intelligence & Machine Learning

**Project:** Customer Churn Prediction
