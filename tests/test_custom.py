
from reviews import classify, weekly_report


def test_sarcastic_review():

    result = classify([
        "Great, only 90 minutes late"
    ])

    assert result == [
        {
            "theme": "late_delivery",
            "sentiment": "negative"
        }
    ]


def test_mixed_positive_negative_review():

    result = classify([
        "The pizza was delicious but arrived cold"
    ])

    assert result == [
        {
            "theme": "cold_food",
            "sentiment": "negative"
        }
    ]


def test_positive_review():

    result = classify([
        "The food was delicious!"
    ])

    assert result == [
        {
            "theme": "other",
            "sentiment": "positive"
        }
    ]


def test_empty_input():

    assert classify([]) == []


def test_batch_output_length():

    texts = [
        "Food arrived late",
        "Item missing",
        "Excellent food",
        "App crashed during payment"
    ]

    assert len(classify(texts)) == len(texts)


def test_valid_labels():

    themes = {
        "late_delivery",
        "cold_food",
        "wrong_item",
        "rude_staff",
        "price",
        "app_issue",
        "other"
    }

    sentiments = {
        "positive",
        "negative",
        "neutral"
    }

    results = classify([
        "thanda",
        "it was okay",
        "very bad experience",
        "😡😡😡"
    ])

    for result in results:

        assert result["theme"] in themes
        assert result["sentiment"] in sentiments


def test_week_boundary():

    reviews = [
        {
            "date": "2026-09-28",
            "text": "Food arrived late",
            "theme": "late_delivery",
            "sentiment": "negative"
        },
        {
            "date": "2026-10-04",
            "text": "Very late delivery",
            "theme": "late_delivery",
            "sentiment": "negative"
        },
        {
            "date": "2026-10-05",
            "text": "Late again",
            "theme": "late_delivery",
            "sentiment": "negative"
        }
    ]

    report = weekly_report(
        reviews,
        "2026-09-28"
    )

    assert len(report) == 1
    assert report[0]["theme"] == "late_delivery"
    assert report[0]["count"] == 2


def test_report_excludes_other_and_positive():

    reviews = [
        {
            "date": "2026-09-28",
            "text": "Excellent delivery",
            "theme": "late_delivery",
            "sentiment": "positive"
        },
        {
            "date": "2026-09-28",
            "text": "Food tasted bad",
            "theme": "other",
            "sentiment": "negative"
        },
        {
            "date": "2026-09-28",
            "text": "Food was cold",
            "theme": "cold_food",
            "sentiment": "negative"
        }
    ]

    report = weekly_report(
        reviews,
        "2026-09-28"
    )

    assert len(report) == 1
    assert report[0]["theme"] == "cold_food"
    assert report[0]["count"] == 1
