# 📰 News Article Classification

A machine learning pipeline that trains **5 models**, compares their accuracy, and automatically selects the best one to classify news articles into 4 categories using the AG News dataset.

---

## 📦 Dataset Source

**AG News Classification Dataset** — publicly available on Kaggle:  
🔗 https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset

- **120,000** training articles
- **4 categories:** World, Sports, Business, Sci/Tech
- Each row contains: `Class Index`, `Title`, `Description`

---

## 📁 Folder Structure

```
news_classification_project/
│
├── data/
│   ├── raw/                        ← Place train.csv here
│   └── processed/
│       └── cleaned_data.csv        ← Auto-generated after preprocessing
│
├── src/
│   ├── config.py                   ← All paths & hyperparameters
│   ├── data_preprocessing.py       ← Load, clean & save data
│   ├── feature_engineering.py      ← TF-IDF vectorization + train/test split
│   ├── train.py                    ← Train 5 models, compare, save best
│   └── evaluate.py                 ← Evaluate best model, save metrics
│
├── models/
│   ├── news_classifier.pkl         ← Best model (auto-saved)
│   └── tfidf_vectorizer.pkl        ← Fitted TF-IDF vectorizer
│
├── results/
│   ├── model_comparison.txt        ← All 5 models ranked by accuracy
│   └── metrics.txt                 ← Best model's full evaluation report
│
├── requirements.txt
├── README.md
└── main.py                         ← Entry point — run this
```

---

## ▶️ Steps to Run

```bash
# Step 1 — Install dependencies
pip install -r requirements.txt

# Step 2 — Add the dataset
# Download train.csv from Kaggle and place it at:
#   data/raw/train.csv

# Step 3 — Run the full pipeline
python main.py
```

The pipeline will automatically:
1. Preprocess and clean the text data
2. Build TF-IDF features
3. Train all 5 models and print a comparison table
4. Save the best model
5. Print final accuracy and save full metrics

---

## 🤖 Models Compared

| Rank | Model               | Accuracy | Train Time |
|------|---------------------|----------|------------|
| 🥇 1 | **Linear SVM**      | **92.18%** | 6.9s     |
| 2    | Logistic Regression | 91.95%   | 27.7s      |
| 3    | SGD Classifier      | 91.68%   | 1.0s       |
| 4    | Naive Bayes         | 91.06%   | 0.2s       |
| 5    | Passive Aggressive  | 89.15%   | 2.5s       |

> ✅ **Linear SVM** was automatically selected as the best model and saved.

---

## 🧠 Feature Engineering

- **Vectorizer:** TF-IDF (Term Frequency–Inverse Document Frequency)
- **Max Features:** 30,000
- **N-grams:** Unigrams + Bigrams `(1, 2)`
- **Stop words:** English stop words removed
- **Sublinear TF scaling:** Enabled (log normalization)

---

## 📊 Final Result Summary

| Metric        | Value                          |
|---------------|--------------------------------|
| Best Model    | Linear SVM (LinearSVC)         |
| Test Accuracy | **92.18%**                     |
| Test Samples  | 24,000 (20% of dataset)        |
| Classes       | World, Sports, Business, Sci/Tech |

### Per-Class Performance (Best Model)

| Class    | Precision | Recall | F1-Score |
|----------|-----------|--------|----------|
| Business | 90%       | 90%    | 90%      |
| Sci/Tech | 90%       | 90%    | 90%      |
| Sports   | 96%       | 98%    | 97%      |
| World    | 93%       | 91%    | 92%      |

---
