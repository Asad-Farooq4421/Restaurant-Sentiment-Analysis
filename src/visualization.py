"""
Visualization functions for sentiment analysis results.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from wordcloud import WordCloud
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

def plot_sentiment_distribution(historic_df, save_path=None):
    """
    Plot sentiment distribution from historic data.
    """
    if 'Liked' not in historic_df.columns:
        return

    sentiment_counts = historic_df['Liked'].value_counts()
    colors = ['#FF6B6B', '#4ECDC4']  # Red for negative, Teal for positive

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # Bar chart
    bars = ax1.bar(['Negative (0)', 'Positive (1)'],
                   [sentiment_counts.get(0, 0), sentiment_counts.get(1, 0)],
                   color=colors, alpha=0.8)
    ax1.set_title('Sentiment Distribution\n(Historic Data)', fontweight='bold', fontsize=12)
    ax1.set_xlabel('Sentiment Label', fontsize=10)
    ax1.set_ylabel('Number of Reviews', fontsize=10)
    ax1.grid(axis='y', alpha=0.3)

    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                 f'{int(height)}', ha='center', va='bottom')

    # Pie chart
    ax2.pie(sentiment_counts.values, labels=['Negative', 'Positive'],
            colors=colors, autopct='%1.1f%%', startangle=90)
    ax2.set_title('Sentiment Proportion', fontweight='bold', fontsize=12)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.show()

def plot_model_comparison(results_df, save_path=None):
    """
    Plot model performance comparison.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Bar chart for accuracy
    models_sorted = results_df.sort_values('Accuracy')
    ax1.barh(range(len(models_sorted)), models_sorted['Accuracy'], color='skyblue')
    ax1.set_yticks(range(len(models_sorted)))
    ax1.set_yticklabels(models_sorted['Model'])
    ax1.set_xlabel('Accuracy')
    ax1.set_title('Model Accuracy Comparison', fontweight='bold')
    ax1.set_xlim([0, 1])
    ax1.grid(axis='x', alpha=0.3)

    # Add accuracy values
    for i, acc in enumerate(models_sorted['Accuracy']):
        ax1.text(acc + 0.01, i, f'{acc:.3f}', va='center')

    # Confusion matrix for best model (placeholder - would need actual data)
    ax2.text(0.5, 0.5, 'Confusion Matrix\n(for best model)',
             ha='center', va='center', fontsize=12, transform=ax2.transAxes)
    ax2.set_title('Confusion Matrix', fontweight='bold')
    ax2.axis('off')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.show()

def plot_prediction_results(predictions_df, save_path=None):
    """
    Create comprehensive visualization of prediction results.
    """
    fig = plt.figure(figsize=(15, 10))

    # 1. Prediction Distribution
    plt.subplot(2, 3, 1)
    sentiment_counts = predictions_df['Predicted_Sentiment_Label'].value_counts()
    colors = ['#FF6B6B', '#4ECDC4']  # Red for negative, Teal for positive
    wedges, texts, autotexts = plt.pie(sentiment_counts.values,
                                       labels=sentiment_counts.index,
                                       colors=colors,
                                       autopct='%1.1f%%',
                                       startangle=90,
                                       explode=(0.05, 0))
    plt.title('Prediction Distribution\n(Fresh Reviews)', fontweight='bold', fontsize=12)

    # 2. Confidence Distribution (if available)
    if 'Prediction_Proba_Positive' in predictions_df.columns:
        plt.subplot(2, 3, 2)
        plt.hist(predictions_df['Prediction_Proba_Positive'], bins=20, color='skyblue', alpha=0.7)
        plt.axvline(x=0.5, color='red', linestyle='--', alpha=0.7)
        plt.xlabel('Positive Probability')
        plt.ylabel('Frequency')
        plt.title('Prediction Confidence Distribution', fontweight='bold', fontsize=12)
        plt.grid(alpha=0.3)

    # 3. Top Positive Words
    plt.subplot(2, 3, 3)
    positive_reviews = predictions_df[predictions_df['Predicted_Sentiment'] == 1]['Cleaned_Review']
    if len(positive_reviews) > 0:
        positive_text = ' '.join(positive_reviews.astype(str))
        wordcloud_pos = WordCloud(width=400, height=300,
                                  background_color='white',
                                  colormap='Greens',
                                  max_words=50).generate(positive_text)
        plt.imshow(wordcloud_pos, interpolation='bilinear')
        plt.axis('off')
        plt.title('Top Words in Positive Reviews', fontweight='bold', fontsize=12)
    else:
        plt.text(0.5, 0.5, 'No positive predictions',
                 ha='center', va='center', fontsize=12)
        plt.axis('off')

    # 4. Top Negative Words
    plt.subplot(2, 3, 4)
    negative_reviews = predictions_df[predictions_df['Predicted_Sentiment'] == 0]['Cleaned_Review']
    if len(negative_reviews) > 0:
        negative_text = ' '.join(negative_reviews.astype(str))
        wordcloud_neg = WordCloud(width=400, height=300,
                                  background_color='white',
                                  colormap='Reds',
                                  max_words=50).generate(negative_text)
        plt.imshow(wordcloud_neg, interpolation='bilinear')
        plt.axis('off')
        plt.title('Top Words in Negative Reviews', fontweight='bold', fontsize=12)
    else:
        plt.text(0.5, 0.5, 'No negative predictions',
                 ha='center', va='center', fontsize=12)
        plt.axis('off')

    # 5. Review Length vs Sentiment
    plt.subplot(2, 3, 5)
    predictions_df['Review_Length'] = predictions_df['Review'].apply(lambda x: len(str(x).split()))
    positive_lengths = predictions_df[predictions_df['Predicted_Sentiment'] == 1]['Review_Length']
    negative_lengths = predictions_df[predictions_df['Predicted_Sentiment'] == 0]['Review_Length']

    if len(positive_lengths) > 0 and len(negative_lengths) > 0:
        bp = plt.boxplot([negative_lengths, positive_lengths],
                         labels=['Negative', 'Positive'],
                         patch_artist=True)

        # Color the boxes
        colors_box = ['#FF6B6B', '#4ECDC4']
        for patch, color in zip(bp['boxes'], colors_box):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        plt.title('Review Length by Sentiment', fontweight='bold', fontsize=12)
        plt.ylabel('Word Count')
    else:
        plt.text(0.5, 0.5, 'Insufficient data for boxplot',
                 ha='center', va='center', fontsize=12)
        plt.title('Review Length by Sentiment', fontweight='bold', fontsize=12)

    # 6. Placeholder for additional plot
    plt.subplot(2, 3, 6)
    plt.text(0.5, 0.5, 'Additional\nAnalysis',
             ha='center', va='center', fontsize=14, fontweight='bold')
    plt.axis('off')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.show()