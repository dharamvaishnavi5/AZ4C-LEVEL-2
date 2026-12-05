
import pandas as pd
import numpy as np
import importlib

from unittest.mock import patch

from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


# ============================================================
# 1. IMPORT CLASSIFIERS
# ============================================================

v1 = importlib.import_module("reviews.classifier_v1")
v2 = importlib.import_module("reviews.classifier")

# ============================================================
# 2. LOAD DATASET
# ============================================================

df = pd.read_csv("data/reviews.csv")

df = df.dropna(
    subset=["text", "theme", "sentiment"]
).reset_index(drop=True)

print("Total labelled reviews:", len(df))

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []


# ============================================================
# 3. BUILD STANDALONE ML MODELS
# ============================================================

def build_model(use_char=False):

    features = [
        ("word", TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            sublinear_tf=True
        ))
    ]

    if use_char:

        features.append(
            ("char", TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                sublinear_tf=True
            ))
        )

    return Pipeline([
        ("features", FeatureUnion(features)),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))
    ])


# ============================================================
# 4. EVALUATION FUNCTION
# ============================================================

def evaluate(name, target, actual, predicted, fold):

    accuracy = accuracy_score(
        actual, predicted
    )

    macro_f1 = f1_score(
        actual,
        predicted,
        average="macro",
        zero_division=0
    )

    results.append({
        "model": name,
        "target": target,
        "fold": fold,
        "accuracy": accuracy,
        "macro_f1": macro_f1
    })

    print(
        f"{name:25s} | "
        f"{target:10s} | "
        f"Accuracy: {accuracy:.4f} | "
        f"Macro F1: {macro_f1:.4f}"
    )


# ============================================================
# 5. RUN CROSS-VALIDATION
# ============================================================

for fold, (train_idx, test_idx) in enumerate(
    cv.split(df["text"], df["theme"]),
    start=1
):

    print("\n" + "=" * 70)
    print(f"FOLD {fold}/5")
    print("=" * 70)

    train = df.iloc[train_idx]
    test = df.iloc[test_idx]

    test_texts = test["text"].tolist()

    # Standalone ML models
    for name, use_char in [
        ("Word TF-IDF + LR", False),
        ("Word + Char TF-IDF + LR", True)
    ]:

        for target in ["theme", "sentiment"]:

            model = build_model(use_char)

            model.fit(
                train["text"],
                train[target]
            )

            predictions = model.predict(
                test["text"]
            )

            evaluate(
                name,
                target,
                test[target],
                predictions,
                fold
            )

    # Hybrid classifiers
    for name, module in [
        ("Hybrid V1", v1),
        ("Hybrid V2", v2)
    ]:

        module._get_models.cache_clear()

        try:

            with patch.object(
                module,
                "load_reviews",
                return_value=train.to_dict("records")
            ):

                predictions = module.classify(
                    test_texts
                )

        finally:

            module._get_models.cache_clear()

        for target in ["theme", "sentiment"]:

            predicted = [
                item[target]
                for item in predictions
            ]

            evaluate(
                name,
                target,
                test[target],
                predicted,
                fold
            )


# ============================================================
# 6. SAVE DETAILED RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    "cross_validation_detailed.csv",
    index=False
)


# ============================================================
# 7. CALCULATE MEAN AND STANDARD DEVIATION
# ============================================================

summary = results_df.groupby(
    ["model", "target"]
).agg(
    mean_accuracy=("accuracy", "mean"),
    std_accuracy=("accuracy", "std"),
    mean_macro_f1=("macro_f1", "mean"),
    std_macro_f1=("macro_f1", "std")
).reset_index()

print("\n" + "=" * 70)
print("FINAL CROSS-VALIDATION RESULTS")
print("=" * 70)

print(
    summary.round(4).to_string(index=False)
)

summary.to_csv(
    "cross_validation_summary.csv",
    index=False
)

print("\nFiles generated:")
print("1. cross_validation_detailed.csv")
print("2. cross_validation_summary.csv")
