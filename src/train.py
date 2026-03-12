"""
train.py
Trains 5 different models, compares their accuracy, saves the best one.

Models:
  1. Logistic Regression
  2. Naive Bayes (Multinomial)
  3. Linear SVM
  4. Random Forest
  5. SGD Classifier
"""

import os
import time
import pickle
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score
from config import MODEL_PATH, RANDOM_STATE, COMPARISON_PATH
from feature_engineering import run_feature_engineering


MODELS = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, C=5.0, solver="lbfgs", random_state=RANDOM_STATE
    ),
    "Naive Bayes": MultinomialNB(alpha=0.1),
    "Linear SVM": LinearSVC(
        C=1.0, max_iter=2000, random_state=RANDOM_STATE
    ),
    "Passive Aggressive": PassiveAggressiveClassifier(
        C=1.0, max_iter=1000, random_state=RANDOM_STATE, n_jobs=-1
    ),
    "SGD Classifier": SGDClassifier(
        loss="hinge", alpha=1e-4, max_iter=100,
        random_state=RANDOM_STATE, n_jobs=-1
    ),
}


def train_all_models(X_train, X_test, y_train, y_test):
    results = {}
    best_name = None
    best_model = None
    best_acc = 0.0

    print("\n" + "=" * 55)
    print(f"  {'MODEL':<25} {'ACCURACY':>10}  {'TIME':>8}")
    print("=" * 55)

    for name, model in MODELS.items():
        start = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - start

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        results[name] = {"accuracy": acc, "model": model, "time": elapsed}

        if acc > best_acc:
            best_acc = acc
            best_name = name
            best_model = model

        print(f"  {name:<25} {acc*100:>9.2f}%  {elapsed:>6.1f}s")

    print("=" * 55)
    print(f"  Best Model: {best_name}  ({best_acc*100:.2f}%)")
    print("=" * 55 + "\n")

    return results, best_name, best_model


def save_model(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"[Training] Best model saved to: {path}")


def save_comparison(results, best_name, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lines = []
    lines.append("=" * 55)
    lines.append("  MODEL COMPARISON RESULTS")
    lines.append("=" * 55)
    lines.append(f"  {'MODEL':<25} {'ACCURACY':>10}  {'TIME':>8}")
    lines.append("-" * 55)

    sorted_results = sorted(results.items(), key=lambda x: x[1]["accuracy"], reverse=True)
    for name, info in sorted_results:
        tag = "  <- BEST" if name == best_name else ""
        lines.append(f"  {name:<25} {info['accuracy']*100:>9.2f}%  {info['time']:>6.1f}s{tag}")

    lines.append("=" * 55)
    lines.append(f"\n  Best Model Selected: {best_name}")
    lines.append(f"  Saved to: models/news_classifier.pkl")

    content = "\n".join(lines)
    with open(path, "w") as f:
        f.write(content)
    print(f"[Training] Comparison table saved to: {path}")


def run_training():
    X_train, X_test, y_train, y_test = run_feature_engineering()
    results, best_name, best_model = train_all_models(X_train, X_test, y_train, y_test)
    save_model(best_model, MODEL_PATH)
    save_comparison(results, best_name, COMPARISON_PATH)
    return best_model, best_name, X_test, y_test


if __name__ == "__main__":
    run_training()
