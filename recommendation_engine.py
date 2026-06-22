"""
Advanced Drug Recommendation System
====================================
Features:
- TF-IDF + Cosine Similarity (Content-Based Filtering)
- Sentiment Analysis on reviews
- Drug safety scoring
- Multi-condition support
- Caching for fast responses
"""

import pandas as pd
import numpy as np
import re
import json
from functools import lru_cache
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
# TEXT UTILITIES
# ─────────────────────────────────────────────

def clean_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', str(text))
    return text.lower().strip()


def simple_sentiment(review):
    """Rule-based sentiment: returns score 0–1."""
    positive = ['excellent', 'great', 'amazing', 'effective', 'helped', 'works',
                 'wonderful', 'good', 'best', 'love', 'perfect', 'relief']
    negative = ['terrible', 'horrible', 'bad', 'awful', 'useless', 'worse',
                'side effects', 'didn\'t work', 'no effect', 'harmful']
    text = review.lower()
    pos = sum(1 for w in positive if w in text)
    neg = sum(1 for w in negative if w in text)
    total = pos + neg
    return round(pos / total, 2) if total > 0 else 0.5


# ─────────────────────────────────────────────
# DATA LOADING & PREPROCESSING
# ─────────────────────────────────────────────

def load_and_preprocess(filepath='drugsComTrain_raw.csv'):
    df = pd.read_csv(filepath)
    df = df[['drugName', 'condition', 'review', 'rating', 'usefulCount']].copy()
    df.dropna(inplace=True)

    # Clean condition
    df['condition'] = df['condition'].astype(str).str.lower().str.strip()
    df = df[~df['condition'].str.contains('users found this comment helpful')]
    df = df[df['condition'].str.len() > 2]

    # Clean drug name
    df['drugName'] = df['drugName'].str.strip()

    # Sentiment score
    df['sentiment'] = df['review'].apply(simple_sentiment)

    # Clean review
    df['clean_review'] = df['review'].apply(clean_text)

    # Combined content for TF-IDF
    df['content'] = df['condition'] + ' ' + df['clean_review']

    # Normalize rating to 0–1
    scaler = MinMaxScaler()
    df['norm_rating'] = scaler.fit_transform(df[['rating']])
    df['norm_useful'] = scaler.fit_transform(df[['usefulCount']])

    # Composite score: rating + sentiment + usefulness
    df['composite_score'] = (
        0.5 * df['norm_rating'] +
        0.3 * df['sentiment'] +
        0.2 * df['norm_useful']
    )

    return df


def build_model(df):
    tfidf = TfidfVectorizer(
        stop_words='english',
        max_features=8000,
        ngram_range=(1, 2)   # unigrams + bigrams for better matching
    )
    matrix = tfidf.fit_transform(df['content'])
    return tfidf, matrix


# ─────────────────────────────────────────────
# RECOMMENDATION ENGINE
# ─────────────────────────────────────────────

def recommend(condition_input, df, tfidf, matrix, top_n=6):
    clean_input = clean_text(condition_input)
    vec = tfidf.transform([clean_input])
    scores = cosine_similarity(vec, matrix).flatten()

    df = df.copy()
    df['similarity'] = scores

    # Filter weak matches
    df = df[df['similarity'] > 0.01]
    df = df[df['rating'] >= 5]

    # Final ranking: similarity + composite score
    df['final_score'] = 0.6 * df['similarity'] + 0.4 * df['composite_score']
    df = df.sort_values('final_score', ascending=False)

    # Deduplicate by drug name
    df = df.drop_duplicates(subset='drugName')

    top = df.head(top_n)

    results = []
    for _, row in top.iterrows():
        results.append({
            'drugName': row['drugName'],
            'condition': row['condition'].title(),
            'rating': round(float(row['rating']), 1),
            'usefulCount': int(row['usefulCount']),
            'sentiment': round(float(row['sentiment']) * 100),
            'similarity': round(float(row['similarity']) * 100, 1),
            'finalScore': round(float(row['final_score']) * 100, 1),
            'safetyLevel': get_safety_level(row['rating'], row['sentiment']),
        })

    return results


def get_safety_level(rating, sentiment):
    score = (rating / 10) * 0.6 + sentiment * 0.4
    if score >= 0.7:
        return 'High'
    elif score >= 0.5:
        return 'Moderate'
    else:
        return 'Low'


def get_stats(df):
    """Return summary statistics for the dashboard."""
    return {
        'total_drugs': int(df['drugName'].nunique()),
        'total_conditions': int(df['condition'].nunique()),
        'total_reviews': len(df),
        'avg_rating': round(float(df['rating'].mean()), 1),
    }


def get_top_conditions(df, n=8):
    return df['condition'].value_counts().head(n).index.tolist()
