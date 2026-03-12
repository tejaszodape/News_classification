"""
data_preprocessing.py
Loads the AG News dataset, cleans text, and saves processed data.
"""

import os
import re
import pandas as pd
from config import RAW_DATA_PATH, PROCESSED_DATA_PATH, CLASS_NAMES


def load_data(path):
    """Load raw CSV; handle the leading filepath comment in the file."""
    print(f"[Preprocessing] Loading data from: {path}")
    # The raw file has a comment line at top (filepath), skip it
    try:
        df = pd.read_csv(path, header=0, names=["class_index", "title", "description"],
                         skiprows=1, on_bad_lines="skip")
    except TypeError:
        # older pandas
        df = pd.read_csv(path, header=0, names=["class_index", "title", "description"],
                         skiprows=1, error_bad_lines=False)
    print(f"[Preprocessing] Loaded {len(df)} rows.")
    return df


def handle_missing(df):
    """Drop rows with missing title or description."""
    before = len(df)
    df = df.dropna(subset=["title", "description"])
    df["class_index"] = pd.to_numeric(df["class_index"], errors="coerce")
    df = df.dropna(subset=["class_index"])
    df["class_index"] = df["class_index"].astype(int)
    after = len(df)
    print(f"[Preprocessing] Dropped {before - after} rows with missing values. Remaining: {after}")
    return df


def clean_text(text):
    """Lowercase, remove HTML, symbols, extra whitespace."""
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)               # remove HTML tags
    text = re.sub(r"\\[nrt]", " ", text)             # remove escaped chars
    text = re.sub(r"[^a-z0-9\s]", " ", text)         # keep only alphanumeric
    text = re.sub(r"\s+", " ", text).strip()         # collapse whitespace
    return text


def preprocess(df):
    """Combine title + description, clean, map labels."""
    print("[Preprocessing] Cleaning text...")
    df["text"] = df["title"] + " " + df["description"]
    df["text"] = df["text"].apply(clean_text)
    df["label"] = df["class_index"].map(CLASS_NAMES)

    # Keep only needed columns
    df = df[["text", "label", "class_index"]].reset_index(drop=True)
    print(f"[Preprocessing] Class distribution:\n{df['label'].value_counts().to_string()}")
    return df


def save_processed(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[Preprocessing] Saved processed data to: {path}")


def run_preprocessing():
    df = load_data(RAW_DATA_PATH)
    df = handle_missing(df)
    df = preprocess(df)
    save_processed(df, PROCESSED_DATA_PATH)
    return df


if __name__ == "__main__":
    run_preprocessing()
