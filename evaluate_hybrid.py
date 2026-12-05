
import pandas as pd
import time
import importlib

from unittest.mock import patch

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

from reviews.classifier_v1 import classify

# Import the module containing the classifier
classifier = importlib.import_module(classify.__module__)


# ============================================================
# 1. LOAD AND SPLIT DATASET
# ============================================================

df = pd.read_csv("data/reviews.csv")

df = df.dropna(
    subset=["text", "theme", "sentiment"]
)

train, test = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["theme"]
)

print("Total labelled reviews:", len(df))
print("Training reviews:", len(train))
print("Testing reviews:", len(test))

test_texts = test["text"].tolist()

results = []


# ============================================================
# 2. EVALUATION FUNCTION
# ============================================================

def evaluate(model_name, predictions, elapsed):

    for target in ["theme", "sentiment"]:

        actual = test[target].tolist()

        predicted = [
            item[target] for item in predictions
        ]

        accuracy = accuracy_score(actual, predicted)

        macro_f1 = f1_score(
            actual,
            predicted,
            average="macro"
        )

        print("\n" + "=" * 60)
        print("MODEL:", model_name)
        print("TARGET:", target.upper())
        print("=" * 60)

        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")
        print(f"Time: {elapsed:.4f} seconds")

        print("\nClassification Report:")

        print(classification_report(
            actual,
            predicted,
            zero_division=0
        ))

        results.append({
            "model": model_name,
            "target": target,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "time_seconds": elapsed
        })

        # Save incorrect predictions
        errors = test[
            ["review_id", "text", target]
        ].copy()

        errors["predicted"] = predicted

        errors = errors[
            errors[target] != errors["predicted"]
        ]

        filename = model_name.lower().replace(" ", "_")

        errors.to_csv(
            f"errors_{filename}_{target}.csv",
            index=False
        )


# ============================================================
# 3. KEYWORD BASELINE
# ============================================================

start = time.perf_counter()

baseline_predictions = []

for text in test_texts:

    normalized = text.strip().lower()

    baseline_predictions.append({
        "theme": classifier._fallback_theme(normalized),
        "sentiment": classifier._fallback_sentiment(normalized)
    })

elapsed = time.perf_counter() - start

evaluate(
    "Keyword Baseline",
    baseline_predictions,
    elapsed
)


# ============================================================
# 4. EXISTING HYBRID CLASSIFIER
# ============================================================

# Use ONLY the training reviews
training_reviews = train.to_dict("records")

# Clear any previously cached models
classifier._get_models.cache_clear()

start = time.perf_counter()

try:

    # Temporarily replace load_reviews so the classifier
    # cannot train on the held-out testing reviews.

    with patch.object(
        classifier,
        "load_reviews",
        return_value=training_reviews
    ):

        hybrid_predictions = classifier.classify(
            test_texts
        )

finally:

    classifier._get_models.cache_clear()

elapsed = time.perf_counter() - start

evaluate(
    "Hybrid Classifier",
    hybrid_predictions,
    elapsed
)


# ============================================================
# 5. COMBINED MODEL COMPARISON
# ============================================================

new_results = pd.DataFrame(results)

previous_results = pd.read_csv(
    "evaluation_results.csv"
)

combined_results = pd.concat(
    [previous_results, new_results],
    ignore_index=True
)

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

print(combined_results.to_string(index=False))

combined_results.to_csv(
    "combined_evaluation_results.csv",
    index=False
)

print(
    "\nResults saved to combined_evaluation_results.csv"
)
