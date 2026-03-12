"""
feature_engineering.py
Converts cleaned text into TF-IDF numerical features.
Splits data into train/test sets and saves the vectorizer.
"""

import os
import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from config import PROCESSED_DATA_PATH, VECTORIZER_PATH, MAX_FEATURES, NGRAM_RANGE, TEST_SIZE, RANDOM_STATE


def load_processed_data(path):
    print(f"[Feature Engineering] Loading processed data from: {path}")
    df = pd.read_csv(path)
    print(f"[Feature Engineering] {len(df)} samples loaded.")
    return df


def build_features(df):
    """TF-IDF vectorization with stopword removal and n-grams."""
    print(f"[Feature Engineering] Building TF-IDF features (max_features={MAX_FEATURES}, ngram_range={NGRAM_RANGE})...")

    X = df["text"]
    y = df["label"]

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=NGRAM_RANGE,
        stop_words="english",
        sublinear_tf=True       # apply log normalization to TF
    )

    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    print(f"[Feature Engineering] Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    # Save vectorizer
    os.makedirs(os.path.dirname(VECTORIZER_PATH), exist_ok=True)
    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer, f)
    print(f"[Feature Engineering] Vectorizer saved to: {VECTORIZER_PATH}")

    return X_train, X_test, y_train, y_test


def run_feature_engineering():
    df = load_processed_data(PROCESSED_DATA_PATH)
    return build_features(df)


if __name__ == "__main__":
    run_feature_engineering()
