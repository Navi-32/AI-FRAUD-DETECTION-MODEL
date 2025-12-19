🛡️ Fraud Detection in Financial Transactions
Machine Learning–Based Fraud Classification System

This project implements an end-to-end fraud detection system for financial transactions using machine learning and ensemble modeling techniques.
The system classifies transactions as Fraudulent or Legitimate, handles severe class imbalance, and provides a fully interactive Streamlit dashboard for real-world simulation and deployment.

🔍 Project Overview

With the rapid growth of digital payments, financial fraud has become a critical threat. Fraudulent transactions are rare but highly damaging, making accurate detection a challenging imbalanced-classification problem.

This project focuses on:

Detecting fraud with high recall

Minimizing false positives

Mimicking real-world fraud behavior

Providing a deployable ML application

The complete ML lifecycle is covered:

Data preprocessing → Feature engineering → Model training → Evaluation → Deployment (Streamlit)

📊 Dataset Description
📁 Primary Dataset

File: Lovish_clean_fraud_data.csv

Records: 50,000+

Type: Simulated dataset inspired by real-world financial transactions

🎯 Target Variable

is_fraud

1 → Fraud

0 → Not Fraud

📌 Features Used

transaction_time (0–23)

transaction_amount (INR)

device_type (encoded)

channel (Online / POS)

card_present (Yes / No)

customer_age

merchant_category (encoded)

location was removed during preprocessing.

🧠 Feature Engineering

The following behavioral risk features were engineered:

is_night
Flags transactions between 10 PM – 6 AM

amount_per_age
Normalizes transaction amount by customer age

is_high_risk_merchant
Flags high-risk merchant categories (electronics, travel, etc.)

These features significantly improved fraud recall and model stability.

🧼 Data Preprocessing

Performed in:
Lovish_data_preprocessing.ipynb

Steps:

Removed irrelevant columns (transaction_id, location)

Encoded categorical features using dictionary mapping

Handled missing values

Created engineered features

Saved final dataset as:

📁 Output: Lovish_processed_data.csv

📈 Data Visualization (EDA)

Performed in:
Lovish_data_visulisation.ipynb

Key Visualizations

Channel vs Fraud

Device Type vs Fraud

Merchant Category vs Fraud

Transaction Time vs Fraud

Transaction Amount Distribution

Fraud vs Non-Fraud Count

Key Insights

Online transactions show higher fraud rates

Night-time and high-value transactions are riskier

Certain merchant categories are highly fraud-prone

🧠 Model Building
Individual Models Trained
Model	Saved File
Logistic Regression	LogisticRegression_model.pkl
Random Forest	RandomForest_model.pkl
Gradient Boosting	GradientBoosting_model.pkl
AdaBoost	AdaBoost_model.pkl
XGBoost	XGBoost_model.pkl

All models were saved using joblib for reuse.

🤖 Ensemble Learning

A soft-voting ensemble classifier was created using all individual models:

Final Model: ensemble_model.pkl

Why ensemble?

Improves stability

Reduces variance

Performs better on imbalanced datasets

⚖️ Class Imbalance Handling

Fraud class ≈ 3%

SMOTE applied only on training data

Prevented data leakage

Impact

Fraud recall improved from ~35% → ~46%

🧪 Model Evaluation
Evaluation Metrics
Metric	Value
Accuracy	~93%
Precision	~20%
Recall	~46%
F1-Score	~27%
ROC-AUC	~0.71

Additional analysis:

ROC curve visualization

Threshold tuning

Pie charts for prediction distribution

💻 Streamlit Application

Implemented in:
Lovish_main.py

Features

Upload CSV file

Automatic feature engineering

Fraud probability prediction

Download predictions as CSV

ROC curve visualization

Fraud vs Non-Fraud pie chart

📄 CSV Upload Requirements (Important)

To avoid errors, uploaded CSV must contain exactly these columns:

transaction_time
transaction_amount
device_type
channel
card_present
customer_age
merchant_category


❌ Do NOT include engineered features — they are generated automatically.

✅ Use provided test files as reference:

test_fraud_sample.csv

all_fraud_sample.csv

🧪 Test Results Summary
Test File	Frauds Present	Detected
test_fraud_sample.csv	5	2
all_fraud_sample.csv	10	8

Fraud probabilities ranged from 0.24 – 0.85, showing strong detection for clear fraud patterns.

⚙️ Installation & Execution
1️⃣ Install dependencies
pip install -r requirements_versioned.txt

2️⃣ Run Streamlit App
streamlit run Lovish_main.py

📂 Project Files

Includes:

Clean & processed datasets

Jupyter notebooks

All trained ML models

Streamlit dashboard

Visualization images

Ensemble model

Large model files (.pkl) are managed using Git LFS.

🚀 Future Enhancements

Time-series features (transaction frequency, gaps)

Deep learning models (LSTM / GRU)

AutoML with threshold optimization

Live fraud alerts (SMS / Email)

Production deployment (Flask + Streamlit API)

⭐ Acknowledgement

This project was developed as part of an academic ML submission and simulates real-world financial fraud detection systems.
