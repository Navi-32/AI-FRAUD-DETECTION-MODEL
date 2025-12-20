# Quick Start Guide

Get up and running with the AI Fraud Detection Model in minutes!

## Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

## Installation

1. **Clone the repository** (if applicable)
   ```bash
   git clone <repository-url>
   cd AI-Fraud-Detection-Model
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Create the ensemble model** (Required for first-time setup)
   ```bash
   # The ensemble model is not included in git (large binary file)
   # This script will create it from individual trained models
   python scripts/create_ensemble_model.py
   ```
   
   **Note:** This step is required before running the app. The script will:
   - Load all available individual models
   - Create and train an ensemble model
   - Save it to `models/saved/ensemble_model.pkl`
   
   If you skip this step, the app will use XGBoost as a fallback, but the ensemble model provides better performance.

## Running the Application

### Option 1: Using the run script (Recommended)
```bash
python run_app.py
```

### Option 2: Direct Streamlit command
```bash
streamlit run src/app/app.py
```

The application will automatically open in your default web browser at `http://localhost:8501`

## Using the Application

### 1. Single Transaction Check
- Navigate to the **"Check Your Transaction"** tab
- Fill in the transaction details
- Click **"Analyze Transaction Risk"**
- View the fraud probability and risk status

### 2. Batch Analysis
- Navigate to the **"Check Your Transaction Dataset"** tab
- Upload a CSV file with transaction data
- Wait for analysis to complete
- Download results as CSV
- View visualizations and statistics

### 3. Dashboard
- Navigate to the **"Dashboard"** tab
- View KPIs and recent transaction summaries
- Explore visualizations based on analyzed data

## CSV File Format

Your CSV file must contain these columns:
- `transaction_time` (0-23)
- `transaction_amount` (numeric)
- `customer_age` (numeric)
- `merchant_category` (numeric: 1-7)
- `channel` (Online, In-Store, Mobile)
- `device_type` (Desktop, Mobile, Tablet)
- `card_present` (Yes/No or 1/0)

**Note**: Do NOT include engineered features (is_night, amount_per_age, etc.) - they are generated automatically.

## Project Structure Overview

```
├── src/app/app.py          # Main Streamlit application
├── models/saved/           # Trained model files
├── data/                   # Data files (raw, processed, external)
├── notebooks/              # Jupyter notebooks for analysis
└── run_app.py             # Application entry point
```

## Troubleshooting

### Model file not found
- Ensure `ensemble_model.pkl` exists in `models/saved/`
- If missing, run the training notebook: `notebooks/training/model_training.ipynb`

### Import errors
- Make sure all dependencies are installed: `pip install -r requirements.txt`
- Verify you're using the correct Python environment

### Port already in use
- Streamlit uses port 8501 by default
- Change port: `streamlit run src/app/app.py --server.port 8502`

## Next Steps

- Explore the notebooks in `notebooks/` to understand the data pipeline
- Review `PROJECT_STRUCTURE.md` for detailed project organization
- Check `README.md` for comprehensive project documentation

## Support

For issues or questions, refer to the main README.md or contact the development team.

