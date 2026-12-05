
import pandas as pd
import time

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# 1. Load dataset
df = pd.read_csv("data/reviews.csv")

# 2. Keep only labelled reviews
df = df.dropna(subset=["text", "theme", "sentiment"])

print("Total labelled reviews:", len(df))

# 3. Split dataset
train, test = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["theme"]
)

print("Training reviews:", len(train))
print("Testing reviews:", len(test))


# 4. Build model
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


# 5. Evaluate models
results = []

for model_name, use_char in [
    ("Word TF-IDF + LR", False),
    ("Word + Char TF-IDF + LR", True)
]:

    for target in ["theme", "sentiment"]:

        print("\n" + "=" * 60)
        print("MODEL:", model_name)
        print("TARGET:", target.upper())
        print("=" * 60)

        model = build_model(use_char)

        start = time.perf_counter()

        model.fit(train["text"], train[target])

        predictions = model.predict(test["text"])
        
        
        # Analyze incorrect predictions
        errors = test[["review_id", "text", target]].copy()

        errors["predicted"] = predictions

        errors = errors[
            errors[target] != errors["predicted"]
        ]

        print("\n========== MISCLASSIFIED REVIEWS ==========")
        print("Total incorrect predictions:", len(errors))

        for _, row in errors.iterrows():

            print("\nReview ID:", row["review_id"])
            print("Review:", row["text"])
            print("Actual:", row[target])
            print("Predicted:", row["predicted"])
            print("-" * 60)

        # Save errors for research documentation
        feature_type = "word_char" if use_char else "word"

        errors.to_csv(
            f"errors_{feature_type}_{target}.csv",
            index=False
        )


        elapsed = time.perf_counter() - start

        accuracy = accuracy_score(
            test[target], predictions
        )

        macro_f1 = f1_score(
            test[target],
            predictions,
            average="macro"
        )

        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")
        print(f"Time: {elapsed:.4f} seconds")

        print("\nClassification Report:")
        print(classification_report(
            test[target],
            predictions,
            zero_division=0
        ))

        print("Confusion Matrix:")

        labels = sorted(df[target].unique())

        matrix = confusion_matrix(
            test[target],
            predictions,
            labels=labels
        )

        print(pd.DataFrame(
            matrix,
            index=labels,
            columns=labels
        ))

        results.append({
            "model": model_name,
            "target": target,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "time_seconds": elapsed
        })

# 6. Compare results
results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# 7. Save evaluation results
results_df.to_csv("evaluation_results.csv", index=False)

print("\nResults saved to evaluation_results.csv")
