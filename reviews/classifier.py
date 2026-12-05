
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

    
    def train_model(labels, use_char=False):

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

        features = [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True
                )
            )
        ]

        if use_char:

            features.append(
                (
                    "character",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        min_df=1,
                        sublinear_tf=True
                    )
                )
            )

        model = Pipeline([
            ("features", FeatureUnion(features)),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42
                )
            )
        ])

        model.fit(X, y)

        return model

    theme_model = train_model(
        theme_labels,
        use_char=True
    )

    sentiment_model = train_model(
        sentiment_labels,
        use_char=False
    )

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

    text = text.lower().strip()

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
        "poor",
        "late",
        "cold",
        "rude",
        "missing",
        "wrong",
        "expensive",
        "crashed",
        "failed",
        "delay",
        "refund",
        "bakwas",
        "thanda",
        "kharab",
        "problem",
        "issue"
    ]

    has_positive = any(
        word in text for word in positive_words
    )

    has_negative = any(
        word in text for word in negative_words
    )

    has_contrast = bool(
        re.search(
            r"\b(but|however|although|except)\b",
            text
        )
    )

    return (
        has_positive
        and not has_negative
        and not has_contrast
        and not _is_sarcastic(text)
    )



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

    if not texts:
        return []

    theme_model, sentiment_model = _get_models()

    cleaned_texts = [
        str(text or "").strip()
        for text in texts
    ]

    results = []

    # Theme predictions and confidence
    if theme_model is not None:

        theme_predictions = theme_model.predict(
            cleaned_texts
        ).tolist()

        theme_confidences = (
            theme_model.predict_proba(cleaned_texts)
            .max(axis=1)
            .tolist()
        )

    else:

        theme_predictions = [None] * len(cleaned_texts)
        theme_confidences = [0.0] * len(cleaned_texts)

    # Sentiment predictions
    if sentiment_model is not None:

        sentiment_predictions = sentiment_model.predict(
            cleaned_texts
        ).tolist()

    else:

        sentiment_predictions = [None] * len(cleaned_texts)

    # Process each review
    for text, predicted_theme, predicted_sentiment, confidence in zip(
        cleaned_texts,
        theme_predictions,
        sentiment_predictions,
        theme_confidences
    ):

        normalized = text.lower()

        rule_theme = _fallback_theme(normalized)

        # ML-first theme classification
        if predicted_theme in THEMES:

            theme = predicted_theme

            # Use keyword rules only when the
            # ML prediction has low confidence.
            if confidence < 0.35 and rule_theme != "other":

                theme = rule_theme

        else:

            theme = rule_theme

        # ML-first sentiment classification
        if predicted_sentiment in SENTIMENTS:

            sentiment = predicted_sentiment

        else:

            sentiment = _fallback_sentiment(normalized)

        # Handle sarcastic complaints
        if _is_sarcastic(normalized):

            sentiment = "negative"

            if rule_theme != "other":

                theme = rule_theme

        # Handle clearly positive reviews
        elif _is_clearly_positive(normalized):

            theme = "other"
            sentiment = "positive"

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
