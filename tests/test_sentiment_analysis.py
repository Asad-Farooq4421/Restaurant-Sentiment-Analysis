"""
Unit tests for sentiment analysis modules.
"""

import sys
import os
import pytest
import pandas as pd
import numpy as np
sys.path.append('src')

from preprocessing import preprocess_text_simple, preprocess_dataframe, analyze_text_lengths
from data_loader import create_sample_data, analyze_data_info
from models import create_tfidf_vectorizer, train_models
from utils import create_project_structure

class TestPreprocessing:
    """Test preprocessing functions."""

    def test_preprocess_text_simple(self):
        """Test basic text preprocessing."""
        text = "Wow... Loved this place!"
        result = preprocess_text_simple(text)
        assert isinstance(result, str)
        assert "wow" in result.lower()
        assert "love" in result

    def test_preprocess_dataframe(self):
        """Test dataframe preprocessing."""
        df = pd.DataFrame({
            'Review': ['Great food!', 'Bad service.'],
            'Sentiment': [1, 0]
        })
        result = preprocess_dataframe(df, text_column='Review')
        assert 'Cleaned_Review' in result.columns
        assert len(result) == 2

    def test_analyze_text_lengths(self):
        """Test text length analysis."""
        df = pd.DataFrame({
            'Review': ['Short', 'This is a longer review with more words'],
            'Cleaned_Review': ['short', 'longer review word']
        })
        result = analyze_text_lengths(df)
        assert 'original_avg' in result
        assert 'cleaned_avg' in result
        assert result['reduction_percent'] >= 0

class TestDataLoader:
    """Test data loading functions."""

    def test_create_sample_data(self):
        """Test sample data creation."""
        df = create_sample_data()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 10
        assert 'Review' in df.columns
        assert 'Liked' in df.columns

    def test_analyze_data_info(self, capsys):
        """Test data analysis (capture print output)."""
        df = create_sample_data()
        analyze_data_info(df)
        captured = capsys.readouterr()
        assert "Total historic reviews:" in captured.out

class TestModels:
    """Test model functions."""

    def test_create_tfidf_vectorizer(self):
        """Test TF-IDF vectorizer creation."""
        vectorizer = create_tfidf_vectorizer(max_features=100)
        assert vectorizer is not None
        assert vectorizer.max_features == 100

    def test_train_models(self):
        """Test model training pipeline."""
        # Create sample data
        df = create_sample_data()
        df = preprocess_dataframe(df, text_column='Review')

        X = df['Cleaned_Review']
        y = df['Liked']

        # Split (small dataset, so use all for training)
        vectorizer = create_tfidf_vectorizer(max_features=50)
        results = train_models(X, y, X, y, vectorizer)

        assert 'results_df' in results
        assert 'best_model_name' in results
        assert len(results['results_df']) > 0

class TestUtils:
    """Test utility functions."""

    def test_create_project_structure(self):
        """Test project structure creation."""
        # This should not raise an error
        create_project_structure()
        assert os.path.exists('data')
        assert os.path.exists('models')

if __name__ == "__main__":
    pytest.main([__file__])