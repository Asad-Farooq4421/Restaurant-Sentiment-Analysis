"""
Text preprocessing functions for sentiment analysis.
"""

import re
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from tqdm import tqdm

def preprocess_text_simple(text, remove_stopwords=True):
    """
    Simplified text preprocessing function.

    Args:
        text (str): Input text to preprocess
        remove_stopwords (bool): Whether to remove stopwords

    Returns:
        str: Preprocessed text
    """
    # Convert to lowercase
    text = str(text).lower()

    # Remove special characters and punctuation
    text = re.sub(r'[^\w\s]', ' ', text)

    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    # Simple tokenization (split by whitespace)
    tokens = text.split()

    if remove_stopwords:
        try:
            stop_words = set(stopwords.words('english'))
            # Keep negation words
            negation_words = {'not', 'no', 'nor', 'neither', 'never', 'none'}
            stop_words = stop_words - negation_words
            tokens = [word for word in tokens if word not in stop_words]
        except:
            # If stopwords not available, continue without filtering
            pass

    # Simple stemming
    stemmer = PorterStemmer()
    tokens = [stemmer.stem(word) for word in tokens]

    return ' '.join(tokens)

def preprocess_dataframe(df, text_column='Review', progress_desc="Processing reviews"):
    """
    Apply text preprocessing to a dataframe column.

    Args:
        df (pd.DataFrame): Input dataframe
        text_column (str): Name of the text column
        progress_desc (str): Description for progress bar

    Returns:
        pd.DataFrame: Dataframe with added 'Cleaned_Review' column
    """
    try:
        tqdm.pandas(desc=progress_desc)
        df['Cleaned_Review'] = df[text_column].progress_apply(preprocess_text_simple)
    except:
        # Without tqdm
        df['Cleaned_Review'] = df[text_column].apply(preprocess_text_simple)

    return df

def analyze_text_lengths(df, original_col='Review', cleaned_col='Cleaned_Review'):
    """
    Analyze text lengths before and after preprocessing.

    Args:
        df (pd.DataFrame): Dataframe with text columns

    Returns:
        dict: Analysis results
    """
    df = df.copy()
    df['Original_Length'] = df[original_col].apply(lambda x: len(str(x).split()))
    df['Cleaned_Length'] = df[cleaned_col].apply(lambda x: len(str(x).split()))

    original_avg = df['Original_Length'].mean()
    cleaned_avg = df['Cleaned_Length'].mean()
    reduction = ((original_avg - cleaned_avg) / original_avg * 100)

    return {
        'original_avg': original_avg,
        'cleaned_avg': cleaned_avg,
        'reduction_percent': reduction,
        'dataframe': df
    }