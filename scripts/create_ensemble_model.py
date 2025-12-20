"""
Script to create the ensemble model from individual trained models.
Run this script to generate ensemble_model.pkl in models/saved/
"""
import sys
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Define paths
MODELS_DIR = PROJECT_ROOT / "models" / "saved"
DATA_DIR = PROJECT_ROOT / "data" / "processed"

def create_ensemble_model():
    """Create and train ensemble model from individual models."""
    print("=" * 60)
    print("Creating Ensemble Model")
    print("=" * 60)
    
    # Check if data file exists
    data_file = DATA_DIR / "cleaned_data.csv"
    if not data_file.exists():
        print(f"[ERROR] Data file not found: {data_file}")
        print("Please ensure cleaned_data.csv exists in data/processed/")
        return False
    
    # Check if individual models exist (use available models)
    all_model_files = {
        'rf': MODELS_DIR / "RandomForest_model.pkl",
        'lr': MODELS_DIR / "LogisticRegression_model.pkl",
        'gb': MODELS_DIR / "GradientBoosting_model.pkl",
        'ada': MODELS_DIR / "AdaBoost_model.pkl",
        'xgb': MODELS_DIR / "XGBoost_model.pkl"
    }
    
    # Only use models that exist
    model_files = {name: path for name, path in all_model_files.items() if path.exists()}
    missing_models = [name for name, path in all_model_files.items() if not path.exists()]
    
    if len(model_files) == 0:
        print("[ERROR] No model files found!")
        print("Please ensure at least one model is trained first.")
        return False
    
    if missing_models:
        print(f"[WARNING] Some models are missing: {', '.join(missing_models)}")
        print(f"[INFO] Using available models: {', '.join(model_files.keys())}")
    
    if len(model_files) < 2:
        print("[ERROR] Need at least 2 models to create an ensemble.")
        return False
    
    print("\n1. Loading data...")
    try:
        df = pd.read_csv(data_file)
        print(f"   [OK] Loaded {len(df)} records")
    except Exception as e:
        print(f"   [ERROR] Error loading data: {e}")
        return False
    
    print("\n2. Feature engineering...")
    df['is_night'] = df['transaction_time'].apply(lambda x: 1 if x <= 6 or x >= 22 else 0)
    df['amount_per_age'] = df['transaction_amount'] / (df['customer_age'] + 1)
    df['is_high_risk_merchant'] = df['merchant_category'].apply(lambda x: 1 if x in [1, 3] else 0)
    print("   [OK] Features engineered")
    
    print("\n3. Preparing data...")
    X = df.drop(['is_fraud', 'transaction_id'], axis=1, errors='ignore')
    y = df['is_fraud']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.3, random_state=42)
    print(f"   [OK] Train set: {len(X_train)}, Test set: {len(X_test)}")
    
    print("\n4. Applying SMOTE...")
    sm = SMOTE(random_state=42)
    X_train_smote, y_train_smote = sm.fit_resample(X_train, y_train)
    print(f"   [OK] Resampled train set: {len(X_train_smote)}")
    
    print("\n5. Loading individual models...")
    models = {}
    for name, path in model_files.items():
        try:
            models[name] = joblib.load(path)
            print(f"   [OK] {name} loaded")
        except Exception as e:
            print(f"   [ERROR] Error loading {name}: {e}")
            return False
    
    print("\n6. Creating ensemble model...")
    # Create estimators list from available models
    estimators = [(name, models[name]) for name in model_files.keys()]
    ensemble_model = VotingClassifier(
        estimators=estimators,
        voting='soft',
        n_jobs=-1
    )
    print(f"   [OK] Ensemble model created with {len(estimators)} models: {', '.join(model_files.keys())}")
    
    print("\n7. Training ensemble model...")
    ensemble_model.fit(X_train_smote, y_train_smote)
    print("   [OK] Ensemble model trained")
    
    print("\n8. Evaluating model...")
    from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
    y_pred = ensemble_model.predict(X_test)
    y_proba = ensemble_model.predict_proba(X_test)[:, 1]
    
    print("\n   Confusion Matrix:")
    print(f"   {confusion_matrix(y_test, y_pred)}")
    print("\n   Classification Report:")
    print(classification_report(y_test, y_pred))
    print(f"\n   ROC AUC Score: {roc_auc_score(y_test, y_proba):.4f}")
    
    print("\n9. Saving ensemble model...")
    ensemble_path = MODELS_DIR / "ensemble_model.pkl"
    try:
        joblib.dump(ensemble_model, ensemble_path)
        if ensemble_path.exists():
            file_size = ensemble_path.stat().st_size / (1024 * 1024)  # MB
            print(f"   [OK] Ensemble model saved to: {ensemble_path}")
            print(f"   [OK] File size: {file_size:.2f} MB")
            return True
        else:
            print("   [ERROR] Failed to save ensemble model")
            return False
    except Exception as e:
        print(f"   [ERROR] Error saving model: {e}")
        return False

if __name__ == "__main__":
    print("\n")
    success = create_ensemble_model()
    print("\n" + "=" * 60)
    if success:
        print("[SUCCESS] Ensemble model created successfully!")
        print("You can now run the Streamlit app.")
    else:
        print("[FAILED] Failed to create ensemble model")
        print("Please check the errors above.")
    print("=" * 60 + "\n")
    sys.exit(0 if success else 1)
