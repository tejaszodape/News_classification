"""
main.py  -  News Classification Pipeline Entry Point
Usage: python main.py

Pipeline:
  1. Data Preprocessing
  2. Feature Engineering (TF-IDF)
  3. Train 5 Models + Compare
  4. Evaluate Best Model
"""

import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_preprocessing import run_preprocessing
from train import run_training
from evaluate import run_evaluation


def main():
    print("=" * 55)
    print("  NEWS ARTICLE CLASSIFICATION PIPELINE")
    print("  5 Models | Auto-selects Best")
    print("=" * 55)

    start = time.time()

    print("\n[Step 1/3] Data Preprocessing")
    print("-" * 40)
    run_preprocessing()

    print("\n[Step 2/3] Training 5 Models & Comparing")
    print("-" * 40)
    best_model, best_name, X_test, y_test = run_training()

    print("\n[Step 3/3] Evaluating Best Model")
    print("-" * 40)
    accuracy = run_evaluation()

    elapsed = time.time() - start
    print("\n" + "=" * 55)
    print(f"  PIPELINE COMPLETE")
    print(f"  Best Model    : {best_name}")
    print(f"  Test Accuracy : {accuracy*100:.2f}%")
    print(f"  Total Time    : {elapsed:.1f}s")
    print("=" * 55)


if __name__ == "__main__":
    main()
