"""
Model training, evaluation, and prediction functions.
"""

import os
import pickle
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def create_tfidf_vectorizer(max_features=2000, ngram_range=(1, 1)):
    """
    Create a TF-IDF vectorizer.

    Args:
        max_features (int): Maximum number of features
        ngram_range (tuple): N-gram range

    Returns:
        TfidfVectorizer: Configured vectorizer
    """
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        stop_words='english'
    )

def train_models(X_train, y_train, X_test, y_test, vectorizer):
    """
    Train multiple models and evaluate them.

    Args:
        X_train, X_test: Training and test features (text)
        y_train, y_test: Training and test labels
        vectorizer: Fitted TF-IDF vectorizer

    Returns:
        dict: Results with models, scores, and best model
    """
    # Transform data
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Multinomial Naive Bayes': MultinomialNB(),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Support Vector Machine': SVC(kernel='linear', random_state=42)
    }

    results = []

    for model_name, model in models.items():
        # Train
        model.fit(X_train_tfidf, y_train)

        # Predict
        y_pred = model.predict(X_test_tfidf)

        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        results.append({
            'Model': model_name,
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'model_object': model
        })

    results_df = pd.DataFrame(results)
    best_model_name = results_df.loc[results_df['Accuracy'].idxmax(), 'Model']
    best_model = models[best_model_name]

    return {
        'results_df': results_df,
        'best_model_name': best_model_name,
        'best_model': best_model,
        'vectorizer': vectorizer,
        'X_train_tfidf': X_train_tfidf,
        'X_test_tfidf': X_test_tfidf
    }

def save_model_and_vectorizer(model, vectorizer, model_dir='models/saved_models'):
    """
    Save the trained model and vectorizer.

    Args:
        model: Trained model
        vectorizer: Fitted vectorizer
        model_dir (str): Directory to save in

    Returns:
        dict: Paths to saved files
    """
    os.makedirs(model_dir, exist_ok=True)

    # Save vectorizer
    vectorizer_path = os.path.join(model_dir, 'tfidf_vectorizer.pkl')
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)

    # Save model
    model_path = os.path.join(model_dir, 'best_sentiment_model.pkl')
    joblib.dump(model, model_path)

    return {
        'model_path': model_path,
        'vectorizer_path': vectorizer_path
    }

def load_model_and_vectorizer(model_dir='models/saved_models'):
    """
    Load the saved model and vectorizer.

    Args:
        model_dir (str): Directory with saved files

    Returns:
        tuple: (model, vectorizer)
    """
    vectorizer_path = os.path.join(model_dir, 'tfidf_vectorizer.pkl')
    model_path = os.path.join(model_dir, 'best_sentiment_model.pkl')

    with open(vectorizer_path, 'rb') as f:
        vectorizer = pickle.load(f)

    model = joblib.load(model_path)

    return model, vectorizer

def make_predictions(model, vectorizer, texts):
    """
    Make predictions on new texts.

    Args:
        model: Trained model
        vectorizer: Fitted vectorizer
        texts: List of texts or Series

    Returns:
        dict: Predictions and probabilities
    """
    # Preprocess if needed (assume texts are already cleaned)
    if isinstance(texts, pd.Series):
        texts = texts.tolist()

    # Transform
    X_tfidf = vectorizer.transform(texts)

    # Predict
    predictions = model.predict(X_tfidf)

    # Probabilities if available
    probabilities = None
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(X_tfidf)

    return {
        'predictions': predictions,
        'probabilities': probabilities
    }

def create_prediction_summary(fresh_df, predictions, model_name, accuracy, paths):
    """
    Create a summary of predictions.

    Args:
        fresh_df (pd.DataFrame): Fresh data with predictions
        predictions (np.array): Prediction array
        model_name (str): Name of the model used
        accuracy (float): Model accuracy
        paths (dict): Paths to saved files

    Returns:
        pd.DataFrame: Summary dataframe
    """
    summary_data = {
        'Metric': ['Total Reviews', 'Positive Predictions', 'Negative Predictions',
                   'Positive Percentage', 'Negative Percentage', 'Best Model',
                   'Test Accuracy', 'Model Saved At', 'Predictions Saved At'],
        'Value': [
            len(fresh_df),
            (predictions == 1).sum(),
            (predictions == 0).sum(),
            f'{((predictions == 1).sum()/len(predictions)*100):.1f}%',
            f'{((predictions == 0).sum()/len(predictions)*100):.1f}%',
            model_name,
            f'{accuracy:.4f}',
            paths['model_path'],
            paths['predictions_path']
        ]
    }

    return pd.DataFrame(summary_data)