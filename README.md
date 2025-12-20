
Financial Fraud Detection System
Machine Learning–Based Classification and Interactive Monitoring
This project implements an end-to-end fraud detection system for financial transactions using machine learning and ensemble modeling techniques. The system classifies transactions as Fraudulent or Legitimate, handles severe class imbalance, and provides a fully interactive Streamlit dashboard for real-world simulation and deployment.

Project Overview
With the rapid growth of digital payments, financial fraud has become a critical threat. Fraudulent transactions are rare but highly damaging, making accurate detection a challenging imbalanced-classification problem.

This project focuses on:

Detecting fraud with high recall

Minimizing false positives

Mimicking real-world fraud behavior

Providing a deployable ML application

The complete ML lifecycle is covered: Data preprocessing, Feature engineering, Model training, Evaluation, and Deployment via Streamlit.

Dataset and Features
The system utilizes a simulated dataset of over 50,000 records. Irrelevant columns like transaction IDs and location data were removed during preprocessing to focus on behavioral patterns.

Target Variable
is_fraud: 1 (Fraud) or 0 (Legitimate)

Engineered Features
To improve model stability and recall, the following behavioral risk features were created:

is_night: Flags transactions occurring between 10 PM and 6 AM.

amount_per_age: Normalizes transaction amounts by customer age.

is_high_risk_merchant: Flags categories such as electronics and travel that show higher fraud propensity.

Model Architecture
We trained several individual models to capture different data distributions, ultimately combining them into a soft-voting ensemble classifier.

Individual Models
Logistic Regression

Random Forest

Gradient Boosting

AdaBoost

XGBoost

Why Ensemble?
The ensemble approach improves stability and reduces variance, which is critical when dealing with imbalanced datasets. To handle the fact that fraud accounts for only about 3% of the data, SMOTE was applied strictly to the training data to prevent leakage while improving the model's ability to recognize fraud patterns.

Performance Metrics
The model shows strong performance in detecting high-risk signatures:

Accuracy: ~93%

Recall: ~46% (Improved from ~35% using ensemble methods)

ROC-AUC: ~0.71

In practical testing, the model successfully identified 8 out of 10 fraud cases in specialized test samples, with fraud probabilities ranging from 0.24 to 0.85.

Streamlit Application
The application, located in src/app/app.py, provides a user-friendly interface for the model.

Key Features
Batch Analysis: Upload CSV files for large-scale transaction screening.

Manual Entry: Test single transactions for immediate fraud probability.

KPI Dashboard: Real-time visualization of fraud vs. non-fraud distributions and ROC curves.

Data Export: Download flagged transactions directly as a CSV.

Installation and Execution
Install dependencies: pip install -r requirements.txt

Create the Ensemble Model: python scripts/create_ensemble_model.py

Run the Dashboard: streamlit run src/app/app.py

Project Structure
src/: Source code for the application and preprocessing utilities.

notebooks/: Detailed records of EDA, cleaning, and model training.

data/: Organized folders for raw, processed, and external test data.

models/: Saved .pkl files for all individual and ensemble models.

reports/: Generated visualizations and presentation materials.

scripts/: Setup scripts and utility functions.

Future Enhancements
Future iterations will focus on time-series features to track transaction frequency, deep learning architectures like LSTM for sequential patterns, and live API integration for automated fraud alerts.
