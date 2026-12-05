
import time
import statistics
import importlib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.linear_model import LogisticRegression

v1 = importlib.import_module("reviews.classifier_v1")
v2 = importlib.import_module("reviews.classifier")

df = pd.read_csv("data/reviews.csv")

labelled = df.dropna(
    subset=["text", "theme", "sentiment"]
)

unlabelled = df[
    df["theme"].isna() & df["sentiment"].isna()
]

texts = unlabelled["text"].dropna().tolist()

if not texts:
    raise ValueError("No unlabelled reviews available.")

# Create a workload of exactly 1,000 reviews.
texts = (
    texts * (1000 // len(texts) + 1)
)[:1000]

results = []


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


def benchmark(name, predict, training_time=0):

    # Warm-up
    predict(texts[:10])

    timings = []

    for _ in range(5):

        start = time.perf_counter()

        predictions = predict(texts)

        elapsed = time.perf_counter() - start

        assert len(predictions) == 1000

        timings.append(elapsed)

    median_time = statistics.median(timings)

    results.append({
        "model": name,
        "training_seconds": training_time,
        "seconds_per_1000_reviews": median_time,
        "seconds_per_2000_reviews": median_time * 2,
        "api_cost_inr": 0
    })

    print(
        f"{name:25s} | "
        f"{median_time:.4f} sec / 1000 reviews"
    )


# 1. Keyword baseline

def keyword_predict(texts):

    return [
        {
            "theme": v1._fallback_theme(text.lower()),
            "sentiment": v1._fallback_sentiment(text.lower())
        }
        for text in texts
    ]


benchmark(
    "Keyword Baseline",
    keyword_predict
)


# 2. Standalone ML models

for name, use_char in [
    ("Word TF-IDF + LR", False),
    ("Word + Char TF-IDF + LR", True)
]:

    start = time.perf_counter()

    theme_model = build_model(use_char)
    sentiment_model = build_model(use_char)

    theme_model.fit(
        labelled["text"],
        labelled["theme"]
    )

    sentiment_model.fit(
        labelled["text"],
        labelled["sentiment"]
    )

    training_time = time.perf_counter() - start

    def predict(texts):

        themes = theme_model.predict(texts)
        sentiments = sentiment_model.predict(texts)

        return [
            {"theme": theme, "sentiment": sentiment}
            for theme, sentiment in zip(
                themes, sentiments
            )
        ]

    benchmark(
        name,
        predict,
        training_time
    )


# 3. Hybrid classifiers

for name, module in [
    ("Hybrid V1", v1),
    ("Hybrid V2", v2)
]:

    module._get_models.cache_clear()

    start = time.perf_counter()

    module._get_models()

    training_time = time.perf_counter() - start

    benchmark(
        name,
        module.classify,
        training_time
    )


# 4. Save results

results_df = pd.DataFrame(results)

print("\n" + "=" * 70)
print("FINAL COST AND SPEED COMPARISON")
print("=" * 70)

print(
    results_df.round(4).to_string(index=False)
)

results_df.to_csv(
    "benchmark_results.csv",
    index=False
)

print("\nResults saved to benchmark_results.csv")
