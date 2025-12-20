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
`notebooks/preprocessing/data_cleaning.ipynb`

Steps:

- Removed irrelevant columns (transaction_id, location)
- Encoded categorical features using dictionary mapping
- Handled missing values
- Created engineered features

Saved final dataset as:
`data/processed/cleaned_data.csv`

📈 Data Visualization (EDA)

Performed in:
`notebooks/exploration/data_visulisation.ipynb`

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

Individual Models Trained:
- **Logistic Regression**: `models/saved/LogisticRegression_model.pkl`
- **Random Forest**: `models/saved/RandomForest_model.pkl`
- **Gradient Boosting**: `models/saved/GradientBoosting_model.pkl`
- **AdaBoost**: `models/saved/AdaBoost_model.pkl`
- **XGBoost**: `models/saved/XGBoost_model.pkl`

All models were saved using joblib for reuse.

Training performed in: `notebooks/training/model_training.ipynb`

🤖 Ensemble Learning

A soft-voting ensemble classifier was created using all individual models:

**Final Model**: `models/saved/ensemble_model.pkl`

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
`src/app/app.py`

Features

- Upload CSV file for batch analysis
- Single transaction manual check
- Automatic feature engineering
- Real-time fraud probability prediction
- Interactive dashboard with KPIs
- Download predictions as CSV
- ROC curve visualization
- Fraud vs Non-Fraud pie chart
- Recent transaction summary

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

- `data/external/test_fraud_sample.csv`
- `data/external/all_fraud_sample.csv`

🧪 Test Results Summary
Test File	Frauds Present	Detected
test_fraud_sample.csv	5	2
all_fraud_sample.csv	10	8

Fraud probabilities ranged from 0.24 – 0.85, showing strong detection for clear fraud patterns.

⚙️ Installation & Execution

1️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

2️⃣ Create Ensemble Model (Required for first-time setup)
```bash
# The ensemble model is not included in git (large file)
# Create it using the provided script:
python scripts/create_ensemble_model.py
```

3️⃣ Run Streamlit App
```bash
# Option 1: Using the run script
python run_app.py

# Option 2: Direct streamlit command
streamlit run src/app/app.py
```

**Note:** If the ensemble model is missing, the app will automatically use XGBoost as a fallback, but for best results, create the ensemble model first.

📂 Project Structure

```
AI-Fraud-Detection-Model/
├── src/                          # Source code
│   ├── app/                     # Streamlit application
│   │   └── app.py              # Main Streamlit dashboard
│   ├── models/                  # Model training modules
│   ├── preprocessing/           # Data preprocessing utilities
│   ├── utils/                   # Helper functions
│   └── config/                  # Configuration files
│       └── config.py           # Path configurations
├── notebooks/                   # Jupyter notebooks
│   ├── exploration/             # Exploratory Data Analysis
│   │   └── data_visulisation.ipynb
│   ├── preprocessing/          # Data cleaning notebooks
│   │   └── data_cleaning.ipynb
│   └── training/               # Model training notebooks
│       └── model_training.ipynb
├── data/                        # Data files
│   ├── raw/                    # Raw, unprocessed data
│   │   └── data.csv
│   ├── processed/              # Cleaned and processed data
│   │   └── cleaned_data.csv
│   └── external/               # Test/sample data
│       ├── test_fraud_sample.csv
│       └── all_fraud_sample.csv
├── models/                      # Trained models
│   ├── saved/                  # Saved model files (.pkl)
│   │   ├── LogisticRegression_model.pkl
│   │   ├── GradientBoosting_model.pkl
│   │   ├── AdaBoost_model.pkl
│   │   ├── XGBoost_model.pkl
│   │   └── ensemble_model.pkl  # Final ensemble model
│   └── artifacts/              # Model artifacts and metadata
├── reports/                     # Reports and visualizations
│   ├── figures/                # Generated plots and images
│   │   ├── Channel_vs_Fraud.jpg
│   │   ├── Device_Type_vs_Fraud.jpg
│   │   └── ...
│   └── presentations/          # Presentation files
│       └── Fraud-Detection-in-Financial-Transactions-using-Ensemble-Machine-Learning.pptx
├── tests/                       # Unit and integration tests
├── docs/                        # Documentation
├── scripts/                     # Utility scripts
├── requirements.txt            # Python dependencies
├── run_app.py                  # Application entry point
├── README.md                   # Project documentation
└── .gitignore                  # Git ignore rules
```

📁 Key Directories

- **src/**: All source code organized by functionality
- **notebooks/**: Jupyter notebooks for EDA, preprocessing, and training
- **data/**: Organized by data processing stage (raw → processed → external)
- **models/**: Trained model files and artifacts
- **reports/**: Visualizations and presentation materials

🚀 Future Enhancements

Time-series features (transaction frequency, gaps)

Deep learning models (LSTM / GRU)

AutoML with threshold optimization

Live fraud alerts (SMS / Email)

Production deployment (Flask + Streamlit API)

⭐ Acknowledgement

This project was developed as part of an academic ML submission and simulates real-world financial fraud detection systems.
