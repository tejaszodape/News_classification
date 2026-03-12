# News Article Classification

A machine learning pipeline that classifies news articles into 4 categories using the AG News dataset and Logistic Regression with TF-IDF features.

---

## Dataset Source

**AG News Dataset** – Publicly available on Kaggle:  
https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset

- 120,000 training articles across 4 categories: **World**, **Sports**, **Business**, **Sci/Tech**
- Each row: `Class Index, Title, Description`

---

## Folder Structure

```
news_classification_project/
│
├── data/
│   ├── raw/              ← Place train.csv here
│   └── processed/        ← Auto-generated cleaned data
│
├── src/
│   ├── config.py             ← All path and model config
│   ├── data_preprocessing.py ← Load, clean, save data
│   ├── feature_engineering.py← TF-IDF vectorization + train/test split
│   ├── train.py              ← Train Logistic Regression model
│   └── evaluate.py           ← Evaluate + save metrics
│
├── models/
│   ├── news_classifier.pkl   ← Saved trained model
│   └── tfidf_vectorizer.pkl  ← Saved TF-IDF vectorizer
│
├── results/
│   └── metrics.txt           ← Accuracy + confusion matrix
│
├── requirements.txt
├── README.md
└── main.py                   ← Entry point
```

---

## Steps to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place the dataset
# Copy train.csv to: data/raw/train.csv

# 3. Run the full pipeline
python main.py
```

---

## Model Used

**Logistic Regression** with:
- TF-IDF vectorization (50,000 features, unigrams + bigrams)
- English stopword removal
- Sublinear TF scaling
- L2 regularization (C=5.0), multinomial solver

---

## Final Result Summary

| Metric | Value |
|--------|-------|
| Model | Logistic Regression |
| Features | TF-IDF (50k, bigrams) |
| Test Accuracy | ~92–93% |
| Classes | World, Sports, Business, Sci/Tech |

Full metrics saved in `results/metrics.txt` after running.

---

## GitHub & Video

- **GitHub**: _Add your repository link here_
- **Video**: _Add your explanation video link here_
