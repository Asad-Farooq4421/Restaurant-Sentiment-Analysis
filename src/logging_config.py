"""
Logging configuration for the sentiment analysis project.
"""

import logging
import os
from datetime import datetime

def setup_logging(log_level=logging.INFO, log_file='logs/sentiment_analysis.log'):
    """
    Setup logging configuration.

    Args:
        log_level: Logging level (e.g., logging.INFO)
        log_file: Path to log file
    """
    # Create logs directory
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    # Configure logging
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

    # Create logger
    logger = logging.getLogger('sentiment_analysis')
    logger.info("Logging initialized")

    return logger

# Global logger instance
logger = setup_logging()