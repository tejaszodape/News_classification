"""
evaluate.py
Loads the best saved model, evaluates it on the test set,
saves full metrics + confusion matrix to results/metrics.txt
"""

import os
import pickle
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from config import MODEL_PATH, METRICS_PATH, COMPARISON_PATH
from feature_engineering import run_feature_engineering


def load_model(path):
    print(f"[Evaluation] Loading best model from: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)


def format_confusion_matrix(cm, labels):
    col_width = max(len(str(l)) for l in labels) + 2
    header = " " * col_width + "  ".join(f"{l:>{col_width}}" for l in labels)
    rows = []
    for i, label in enumerate(labels):
        row = f"{label:>{col_width}}  " + "  ".join(f"{cm[i][j]:>{col_width}}" for j in range(len(labels)))
        rows.append(row)
    return header + "\n" + "\n".join(rows)


def load_comparison(path):
    if os.path.exists(path):
        with open(path) as f:
            return f.read()
    return ""


def run_evaluation():
    _, X_test, _, y_test = run_feature_engineering()
    model = load_model(MODEL_PATH)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    labels = sorted(set(y_test))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_str = format_confusion_matrix(cm, labels)

    comparison_block = load_comparison(COMPARISON_PATH)

    content = f"""
============================
  NEWS CLASSIFICATION RESULTS
============================

Dataset : AG News (Kaggle) - 120,000 articles
Classes : World | Sports | Business | Sci/Tech

----------------------------
  MODEL COMPARISON
----------------------------
{comparison_block}

----------------------------
  BEST MODEL PERFORMANCE
----------------------------
Model         : {type(model).__name__}
Test Accuracy : {accuracy:.4f} ({accuracy*100:.2f}%)

----------------------------
  CLASSIFICATION REPORT
----------------------------
{report}
----------------------------
  CONFUSION MATRIX
----------------------------
Rows = Actual | Columns = Predicted

{cm_str}
"""
    os.makedirs(os.path.dirname(METRICS_PATH), exist_ok=True)
    with open(METRICS_PATH, "w") as f:
        f.write(content)

    print(content)
    print(f"[Evaluation] Full results saved to: {METRICS_PATH}")
    return accuracy


if __name__ == "__main__":
    run_evaluation()
