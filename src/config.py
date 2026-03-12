import os

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data paths
RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "train.csv")
PROCESSED_DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "cleaned_data.csv")

# Model paths
MODEL_PATH = os.path.join(BASE_DIR, "models", "news_classifier.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl")

# Results path
METRICS_PATH = os.path.join(BASE_DIR, "results", "metrics.txt")
CONFUSION_MATRIX_PATH = os.path.join(BASE_DIR, "results", "confusion_matrix.txt")

# Dataset config
# AG News: 1=World, 2=Sports, 3=Business, 4=Sci/Tech
CLASS_NAMES = {
    1: "World",
    2: "Sports",
    3: "Business",
    4: "Sci/Tech"
}

# Model config
TEST_SIZE = 0.2
RANDOM_STATE = 42
MAX_FEATURES = 50000  # TF-IDF max features
NGRAM_RANGE = (1, 2)  # Unigrams + bigrams

# Comparison results path
COMPARISON_PATH = os.path.join(BASE_DIR, "results", "model_comparison.txt")
