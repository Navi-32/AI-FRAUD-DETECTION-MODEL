# Project Structure Documentation

This document provides a detailed overview of the project's directory structure and the purpose of each component.

## Directory Overview

```
AI-Fraud-Detection-Model/
│
├── src/                          # Source code directory
│   ├── app/                     # Streamlit application
│   │   ├── __init__.py
│   │   └── app.py              # Main Streamlit dashboard application
│   ├── models/                  # Model-related modules
│   │   └── __init__.py
│   ├── preprocessing/           # Data preprocessing utilities
│   │   └── __init__.py
│   ├── utils/                   # Helper functions and utilities
│   │   └── __init__.py
│   ├── config/                  # Configuration files
│   │   ├── __init__.py
│   │   └── config.py           # Path configurations and constants
│   └── __init__.py
│
├── notebooks/                    # Jupyter notebooks
│   ├── exploration/             # Exploratory Data Analysis (EDA)
│   │   └── data_visulisation.ipynb
│   ├── preprocessing/           # Data cleaning and preprocessing
│   │   └── data_cleaning.ipynb
│   └── training/                # Model training and evaluation
│       └── model_training.ipynb
│
├── data/                        # Data files organized by processing stage
│   ├── raw/                     # Original, unprocessed data
│   │   ├── .gitkeep
│   │   └── data.csv
│   ├── processed/               # Cleaned and processed data
│   │   ├── .gitkeep
│   │   └── cleaned_data.csv
│   └── external/                # External/test data files
│       ├── .gitkeep
│       ├── test_fraud_sample.csv
│       └── all_fraud_sample.csv
│
├── models/                      # Trained models and artifacts
│   ├── saved/                   # Saved model files (.pkl)
│   │   ├── .gitkeep
│   │   ├── LogisticRegression_model.pkl
│   │   ├── GradientBoosting_model.pkl
│   │   ├── AdaBoost_model.pkl
│   │   ├── XGBoost_model.pkl
│   │   └── ensemble_model.pkl  # Final ensemble model
│   └── artifacts/               # Model artifacts, metadata, logs
│
├── reports/                     # Reports, visualizations, and presentations
│   ├── figures/                 # Generated plots and images
│   │   ├── Channel_vs_Fraud.jpg
│   │   ├── Device_Type_vs_Fraud.jpg
│   │   ├── Merchant_Category_vs_Fraud.jpg
│   │   ├── Transaction_Time_vs_Fraud.jpg
│   │   ├── Transaction_Amount_Distribution_by_Fraud.jpg
│   │   └── fraud_vs_non_fraud_count.jpg
│   └── presentations/           # Presentation files
│       └── Fraud-Detection-in-Financial-Transactions-using-Ensemble-Machine-Learning.pptx
│
├── tests/                       # Unit and integration tests
│   └── README.md
│
├── docs/                        # Additional documentation
│   └── README.md
│
├── scripts/                     # Utility and automation scripts
│   └── README.md
│
├── .gitignore                   # Git ignore rules
├── requirements.txt             # Python package dependencies
├── run_app.py                   # Application entry point script
├── README.md                    # Main project documentation
└── PROJECT_STRUCTURE.md         # This file
```

## Directory Descriptions

### `src/`
Contains all source code organized into logical modules:
- **app/**: Streamlit web application for fraud detection
- **models/**: Model training and evaluation code
- **preprocessing/**: Data preprocessing and feature engineering utilities
- **utils/**: Shared utility functions
- **config/**: Configuration files for paths and constants

### `notebooks/`
Jupyter notebooks organized by purpose:
- **exploration/**: Exploratory data analysis and visualization
- **preprocessing/**: Data cleaning and feature engineering
- **training/**: Model training, evaluation, and ensemble creation

### `data/`
Data files organized by processing stage:
- **raw/**: Original, unprocessed datasets
- **processed/**: Cleaned and feature-engineered datasets
- **external/**: Test datasets and external data sources

### `models/`
Trained machine learning models:
- **saved/**: Serialized model files (.pkl) ready for inference
- **artifacts/**: Model metadata, training logs, and other artifacts

### `reports/`
Generated reports and visualizations:
- **figures/**: Charts, plots, and visualization images
- **presentations/**: Presentation slides and documents

### `tests/`
Unit tests, integration tests, and test utilities.

### `docs/`
Additional project documentation beyond the main README.

### `scripts/`
Utility scripts for automation, deployment, and maintenance tasks.

## File Naming Conventions

- **Python files**: Use snake_case (e.g., `app.py`, `config.py`)
- **Notebooks**: Use descriptive names with underscores (e.g., `data_cleaning.ipynb`)
- **Data files**: Use descriptive names indicating content and processing stage
- **Model files**: Use format `{ModelName}_model.pkl` or `ensemble_model.pkl`

## Best Practices

1. **Keep data organized**: Always place data files in the appropriate subdirectory based on processing stage
2. **Version control**: Large files (.pkl, .csv) are gitignored; use Git LFS if needed
3. **Documentation**: Update README files when adding new modules or significant changes
4. **Configuration**: Use `src/config/config.py` for all path configurations
5. **Testing**: Add tests in `tests/` directory as you develop new features

## Adding New Files

When adding new files:
- Source code → `src/` (appropriate subdirectory)
- Notebooks → `notebooks/` (appropriate subdirectory)
- Data files → `data/` (raw/processed/external based on stage)
- Models → `models/saved/`
- Visualizations → `reports/figures/`
- Tests → `tests/`
- Documentation → `docs/`

