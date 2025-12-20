"""
Configuration file for the Fraud Detection Model
"""
import os
from pathlib import Path

# Get the project root directory (3 levels up from this file: src/config/ -> project root)
PROJECT_ROOT = Path(__file__).parent.parent.parent

# Model paths
MODELS_DIR = PROJECT_ROOT / "models" / "saved"
ENSEMBLE_MODEL_PATH = MODELS_DIR / "ensemble_model.pkl"

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

# Reports paths
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Ensure directories exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
EXTERNAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

