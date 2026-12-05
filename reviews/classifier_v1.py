
"""
Theme and sentiment for TiffinRocket reviews,
and the weekly report.
"""

from __future__ import annotations

import csv
import re

from pathlib import Path
from functools import lru_cache
from datetime import date, timedelta
from collections import defaultdict

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression


THEMES = (
    "late_delivery",
    "cold_food",
    "wrong_item",
    "rude_staff",
    "price",
    "app_issue",
    "other"
)

SENTIMENTS = (
    "positive",
    "negative",
    "neutral"
)

DATA = Path(__file__).resolve().parents[1] / "data" / "reviews.csv"


# ============================================================
# 1. LOAD REVIEWS
# ============================================================

def load_reviews(path: str | Path = DATA) -> list[dict]:
    """Load every row of reviews.csv as a dictionary."""

    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ============================================================
# 2. TRAIN MACHINE LEARNING MODELS
# ============================================================

@lru_cache(maxsize=1)
def _get_models():

    reviews = load_reviews()

    texts = []
    theme_labels = []
    sentiment_labels = []

    for review in reviews:

        text = (review.get("text") or "").strip()

        if not text:
            continue

        texts.append(text)

        theme = (review.get("theme") or "").strip()
        sentiment = (review.get("sentiment") or "").strip()

        theme_labels.append(
            theme if theme in THEMES else ""
        )

        sentiment_labels.append(
            sentiment if sentiment in SENTIMENTS else ""
        )

    def train_model(labels):

        training_data = [
            (text, label)
            for text, label in zip(texts, labels)
            if label
        ]

        if len(training_data) < 2:
            return None

        X = [item[0] for item in training_data]
        y = [item[1] for item in training_data]

        if len(set(y)) < 2:
            return None

        features = FeatureUnion([
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True
                )
            ),
            (
                "character",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    min_df=1,
                    sublinear_tf=True
                )
            )
        ])

        model = Pipeline([
            ("features", features),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced"
                )
            )
        ])

        model.fit(X, y)

        return model

    theme_model = train_model(theme_labels)
    sentiment_model = train_model(sentiment_labels)

    return theme_model, sentiment_model


# ============================================================
# 3. FALLBACK THEME CLASSIFICATION
# ============================================================

def _fallback_theme(text):
    """Identify the earliest-mentioned complaint using rules."""

    patterns = {

        "late_delivery": [
            r"\blate\b",
            r"\bdelay(?:ed)?\b",
            r"\bwaiting\b",
            r"\bwaited\b",
            r"\bderi\b",
            r"\btime par nahi\b",
            r"\bdelivery late\b"
        ],

        "cold_food": [
            r"\bcold\b",
            r"\bthanda\b",
            r"\bthandi\b",
            r"\bnot hot\b",
            r"\btemperature\b"
        ],

        "wrong_item": [
            r"\bwrong item\b",
            r"\bwrong order\b",
            r"\bmissing\b",
            r"\bincorrect\b",
            r"\bgalat\b",
            r"\bnot what i ordered\b"
        ],

        "rude_staff": [
            r"\brude\b",
            r"\bunfriendly\b",
            r"\bimpolite\b",
            r"\bbad attitude\b",
            r"\bpoor behaviour\b",
            r"\bnot very friendly\b"
        ],

        "price": [
            r"\bexpensive\b",
            r"\boverpriced\b",
            r"\bprice\b",
            r"\bcost\b",
            r"\bcharged\b",
            r"\btoo costly\b"
        ],

        "app_issue": [
            r"\bapp\b",
            r"\bcrash(?:ed)?\b",
            r"\bbug\b",
            r"\blogin\b",
            r"\bpayment failed\b",
            r"\btechnical issue\b"
        ]
    }

    matches = []

    for theme, keywords in patterns.items():

        for keyword in keywords:

            match = re.search(keyword, text)

            if match:
                matches.append((match.start(), theme))
                break

    if not matches:
        return "other"

    return min(matches, key=lambda item: item[0])[1]


# ============================================================
# 4. FALLBACK SENTIMENT CLASSIFICATION
# ============================================================

def _fallback_sentiment(text):

    negative_words = [
        "bad", "worst", "terrible", "poor", "hate",
        "disappointed", "unhappy", "rude", "late",
        "cold", "wrong", "missing", "expensive",
        "problem", "issue", "not good", "bekar",
        "bura", "kharab", "faltu"
    ]

    positive_words = [
        "good", "great", "excellent", "amazing",
        "love", "delicious", "perfect", "happy",
        "tasty", "awesome", "nice", "wonderful",
        "fantastic", "yummy", "achha", "accha",
        "mast", "best"
    ]

    negative_score = sum(
        word in text for word in negative_words
    )

    positive_score = sum(
        word in text for word in positive_words
    )

    if negative_score > positive_score:
        return "negative"

    if positive_score > negative_score:
        return "positive"

    return "neutral"


# ============================================================
# 5. DETECT CLEARLY POSITIVE REVIEWS
# ============================================================

def _is_clearly_positive(text):

    positive_words = [
        "delicious",
        "tasty",
        "excellent",
        "amazing",
        "wonderful",
        "perfect",
        "yummy",
        "fantastic",
        "very good",
        "really good"
    ]

    negative_words = [
        "bad",
        "worst",
        "terrible",
        "disappointed",
        "not good",
        "not tasty",
        "hate",
        "poor"
    ]

    has_positive = any(
        word in text for word in positive_words
    )

    has_negative = any(
        word in text for word in negative_words
    )

    return has_positive and not has_negative


# ============================================================
# 6. DETECT SARCASM
# ============================================================

def _is_sarcastic(text):

    patterns = [

        r"\b(great|awesome|amazing|wonderful|fantastic)"
        r"\b.{0,80}\b(only|just|still|late|cold|wrong|missing)\b",

        r"\b(love|enjoy)\b.{0,40}\b(waiting|delay|late)\b",

        r"\bthanks for nothing\b",

        r"\byeah right\b",

        r"\bwhat a joke\b"
    ]

    return any(
        re.search(pattern, text, re.IGNORECASE)
        for pattern in patterns
    )


# ============================================================
# 7. MAIN CLASSIFICATION FUNCTION
# ============================================================

def classify(texts: list[str]) -> list[dict]:
    """
    Return one theme and sentiment prediction per review.
    """

    if not texts:
        return []

    # Get trained models
    theme_model, sentiment_model = _get_models()

    # Clean reviews
    cleaned_texts = [
        str(text or "").strip()
        for text in texts
    ]

    results = []

    # Predict themes
    if theme_model is not None:
        theme_predictions = theme_model.predict(
            cleaned_texts
        ).tolist()
    else:
        theme_predictions = [None] * len(cleaned_texts)

    # Predict sentiments
    if sentiment_model is not None:
        sentiment_predictions = sentiment_model.predict(
            cleaned_texts
        ).tolist()
    else:
        sentiment_predictions = [None] * len(cleaned_texts)

    # Process each review
    for text, predicted_theme, predicted_sentiment in zip(
        cleaned_texts,
        theme_predictions,
        sentiment_predictions
    ):

        normalized = text.lower()

        # Determine theme
        if _is_clearly_positive(normalized):
            theme = "other"

        else:
            rule_theme = _fallback_theme(normalized)

            if rule_theme != "other":
                theme = rule_theme

            elif predicted_theme in THEMES:
                theme = predicted_theme

            else:
                theme = "other"

        # Determine sentiment
        if predicted_sentiment in SENTIMENTS:
            sentiment = predicted_sentiment
        else:
            sentiment = _fallback_sentiment(normalized)

        # Correct obvious positive reviews
        if _is_clearly_positive(normalized):
            sentiment = "positive"

        # Correct sarcastic reviews
        if _is_sarcastic(normalized):
            sentiment = "negative"

        # IMPORTANT: Store each prediction
        results.append({
            "theme": theme,
            "sentiment": sentiment
        })

    return results


# ============================================================
# 8. WEEKLY REPORT FUNCTION
# ============================================================

def weekly_report(
    reviews: list[dict],
    week_start: str
) -> list[dict]:
    """
    Return the top three negative complaint themes
    for a seven-day period.
    """

    start = date.fromisoformat(week_start)
    end = start + timedelta(days=6)

    weekly_reviews = []

    # Select reviews belonging to the requested week
    for index, review in enumerate(reviews):

        review_date = date.fromisoformat(review["date"])

        if start <= review_date <= end:

            weekly_reviews.append({
                "index": index,
                "date": review_date,
                "text": review.get("text", "") or "",
                "theme": review.get("theme", "") or "",
                "sentiment": review.get("sentiment", "") or ""
            })

    if not weekly_reviews:
        return []

    # Find reviews with missing labels
    missing_indices = [
        i
        for i, review in enumerate(weekly_reviews)
        if not review["theme"] or not review["sentiment"]
    ]

    # Classify reviews that need predictions
    if missing_indices:

        missing_texts = [
            weekly_reviews[i]["text"]
            for i in missing_indices
        ]

        predictions = classify(missing_texts)

        for i, prediction in zip(
            missing_indices,
            predictions
        ):

            weekly_reviews[i]["theme"] = prediction["theme"]
            weekly_reviews[i]["sentiment"] = prediction["sentiment"]

    # Group negative reviews by theme
    grouped = defaultdict(list)

    for review in weekly_reviews:

        theme = review["theme"]
        sentiment = review["sentiment"]

        if sentiment == "negative" and theme != "other":

            grouped[theme].append(review)

    # Sort by count descending and theme alphabetically
    sorted_themes = sorted(
        grouped.items(),
        key=lambda item: (-len(item[1]), item[0])
    )

    report = []

    # Select the top three themes
    for theme, theme_reviews in sorted_themes[:3]:

        # Find earliest review
        earliest = min(
            theme_reviews,
            key=lambda review: (
                review["date"],
                review["index"]
            )
        )

        report.append({
            "theme": theme,
            "count": len(theme_reviews),
            "example": earliest["text"]
        })

    return report
