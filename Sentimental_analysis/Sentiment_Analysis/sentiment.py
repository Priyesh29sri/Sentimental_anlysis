"""
Sentiment Analysis Script
Author: Priyesh
Description:
    Performs sentiment analysis on cleaned text data using VADER.
    Calculates sentiment scores and saves results to CSV.
"""

import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk
import os

# Download VADER lexicon if not present
nltk.download('vader_lexicon')

def analyze_sentiment(text):
    """Analyze sentiment of text using VADER"""
    if pd.isna(text) or text.strip() == "":
        return {'compound': 0, 'pos': 0, 'neu': 0, 'neg': 0}

    sia = SentimentIntensityAnalyzer()
    scores = sia.polarity_scores(text)
    return scores

def classify_sentiment(compound_score):
    """Classify sentiment based on compound score"""
    if compound_score >= 0.05:
        return 'positive'
    elif compound_score <= -0.05:
        return 'negative'
    else:
        return 'neutral'

if __name__ == "__main__":
    # Load cleaned data
    input_path = "data/processed/cleaned_text.csv"
    if not os.path.exists(input_path):
        print(f"❌ Input file not found: {input_path}")
        exit(1)

    df = pd.read_csv(input_path)

    print("🔍 Analyzing sentiment...")

    # Apply sentiment analysis
    sentiment_scores = df['cleaned_text'].apply(analyze_sentiment)
    df_sentiment = pd.DataFrame(list(sentiment_scores))

    # Merge with original data
    df_combined = pd.concat([df, df_sentiment], axis=1)

    # Add sentiment label
    df_combined['sentiment'] = df_combined['compound'].apply(classify_sentiment)

    # Save results
    output_dir = "data/processed"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "sentiment_analysis.csv")
    df_combined.to_csv(output_path, index=False)

    print(f"✅ Sentiment analysis complete — saved to {output_path}")

    # Summary statistics
    sentiment_counts = df_combined['sentiment'].value_counts()
    print("\n📊 Sentiment Summary:")
    print(sentiment_counts)

    print(f"\nTotal texts analyzed: {len(df_combined)}")
    print(".2f")
    print(".2f")
    print(".2f")