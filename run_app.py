"""
Main entry point for running the Streamlit Fraud Detection Application
"""
import subprocess
import sys
from pathlib import Path

# Get the project root
PROJECT_ROOT = Path(__file__).parent

# Path to the Streamlit app
APP_PATH = PROJECT_ROOT / "src" / "app" / "app.py"

if __name__ == "__main__":
    # Run streamlit app
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(APP_PATH)])

