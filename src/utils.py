"""
Utility functions for the sentiment analysis project.
"""

import os
import subprocess
import sys
from logging_config import logger

def create_project_structure():
    """
    Create the necessary project directories.
    """
    try:
        project_dirs = [
            'data/raw',
            'data/processed',
            'data/external',
            'src',
            'models',
            'reports',
            'reports/figures',
            'reports/tables',
            'models/saved_models',
            'logs'
        ]

        for directory in project_dirs:
            os.makedirs(directory, exist_ok=True)
            logger.info(f"Created: {directory}")

        logger.info("Project structure ready!")
        print("Project structure ready!")
    except Exception as e:
        logger.error(f"Error creating project structure: {e}")
        raise

def check_and_install_packages(required_packages):
    """
    Check if required packages are installed, install if not.
    """
    print("Checking installed packages...")
    for package in required_packages:
        try:
            __import__(package)
            print(f"✓ {package} is already installed")
            logger.info(f"Package {package} is already installed")
        except ImportError:
            print(f"✗ {package} not found. Installing...")
            logger.info(f"Installing package: {package}")
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", package])
                logger.info(f"Successfully installed {package}")
            except subprocess.CalledProcessError as e:
                logger.error(f"Failed to install {package}: {e}")
                raise

def download_nltk_data():
    """
    Download required NLTK data.
    """
    import nltk
    nltk_downloads = ['stopwords', 'punkt', 'wordnet', 'averaged_perceptron_tagger']
    for download in nltk_downloads:
        try:
            nltk.download(download, quiet=True)
            print(f"✓ Downloaded: {download}")
            logger.info(f"Downloaded NLTK data: {download}")
        except Exception as e:
            print(f"✗ Could not download: {download}")
            logger.warning(f"Could not download NLTK data {download}: {e}")