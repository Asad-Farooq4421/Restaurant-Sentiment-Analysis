"""
Data loading functions for sentiment analysis.
"""

import os
import pandas as pd
import shutil
from logging_config import logger

def load_data_files(data_dir, historic_file='a1_RestaurantReviews_HistoricDump.tsv',
                   fresh_file='a2_RestaurantReviews_FreshDump.tsv'):
    """
    Load historic and fresh data files.

    Args:
        data_dir (str): Directory containing the data files
        historic_file (str): Name of historic data file
        fresh_file (str): Name of fresh data file

    Returns:
        tuple: (historic_df, fresh_df) or (historic_df, None) if files missing
    """
    historic_path = os.path.join(data_dir, historic_file)
    fresh_path = os.path.join(data_dir, fresh_file)

    historic_df = None
    fresh_df = None

    try:
        if os.path.exists(historic_path):
            historic_df = pd.read_csv(historic_path, delimiter='\t', encoding='utf-8')
            print(f"Historic data loaded: {historic_df.shape[0]} rows, {historic_df.shape[1]} columns")

        if os.path.exists(fresh_path):
            fresh_df = pd.read_csv(fresh_path, delimiter='\t', encoding='utf-8')
            print(f"Fresh data loaded: {fresh_df.shape[0]} rows, {fresh_df.shape[1]} columns")

        # Copy to project structure
        if historic_df is not None:
            shutil.copy(historic_path, 'data/raw/a1_RestaurantReviews_HistoricDump.tsv')
        if fresh_df is not None:
            shutil.copy(fresh_path, 'data/raw/a2_RestaurantReviews_FreshDump.tsv')

    except Exception as e:
        print(f"Error loading data: {e}")
        # Return sample data if loading fails
        historic_df = create_sample_data()
        fresh_df = None

    return historic_df, fresh_df

def create_sample_data():
    """
    Create sample data for testing.

    Returns:
        pd.DataFrame: Sample dataframe
    """
    sample_data = {
        'Review': [
            'The food was absolutely delicious and the service was excellent!',
            'Terrible experience, the staff was rude and food was cold.',
            'Average meal, nothing special but not bad either.',
            'Loved the ambiance and the dessert was to die for!',
            'Waited for an hour and then got the wrong order.',
            'Good value for money, will come back again.',
            'Overpriced for what you get, not recommended.',
            'Best pizza I have ever had in my life!',
            'The place was dirty and smelled bad.',
            'Friendly staff and quick service.'
        ],
        'Liked': [1, 0, 1, 1, 0, 1, 0, 1, 0, 1]
    }
    return pd.DataFrame(sample_data)

def analyze_data_info(historic_df, fresh_df=None):
    """
    Analyze and print data information.

    Args:
        historic_df (pd.DataFrame): Historic data
        fresh_df (pd.DataFrame): Fresh data (optional)
    """
    try:
        print(f"\nTotal historic reviews: {len(historic_df)}")
        print(f"Missing values: {historic_df.isnull().sum().sum()}")

        if 'Liked' in historic_df.columns:
            sentiment_counts = historic_df['Liked'].value_counts()
            print(f"Positive (1): {sentiment_counts.get(1, 0)} reviews")
            print(f"Negative (0): {sentiment_counts.get(0, 0)} reviews")

        if fresh_df is not None:
            print(f"\nTotal fresh reviews to predict: {len(fresh_df)}")
            print("Sample of fresh reviews:")
            for i in range(min(3, len(fresh_df))):
                review = str(fresh_df['Review'].iloc[i])[:80]
                print(f"  Review {i+1}: \"{review}...\"")

        logger.info("Data analysis completed")
    except Exception as e:
        logger.error(f"Error in data analysis: {e}")
        raise

def save_cleaned_data(historic_df, fresh_df=None):
    """
    Save cleaned data to processed directory.
    """
    try:
        os.makedirs('data/processed', exist_ok=True)
        historic_df.to_csv('data/processed/historic_cleaned.csv', index=False)
        if fresh_df is not None:
            fresh_df.to_csv('data/processed/fresh_cleaned.csv', index=False)
        print("✓ Saved cleaned data to data/processed/")
        logger.info("Cleaned data saved successfully")
    except Exception as e:
        logger.error(f"Error saving cleaned data: {e}")
        raise