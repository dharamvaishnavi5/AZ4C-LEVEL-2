
from reviews import classify, weekly_report, THEMES, SENTIMENTS


def test_empty_classification():
    assert classify([]) == []


def test_classification_output():
    texts = [
        "My food arrived very late.",
        "The food was delicious!"
    ]

    results = classify(texts)

    assert len(results) == 2

    for result in results:
        assert set(result.keys()) == {"theme", "sentiment"}
        assert result["theme"] in THEMES
        assert result["sentiment"] in SENTIMENTS


def test_weekly_report():
    reviews = [
        {
            "date": "2026-09-28",
            "text": "Delivery was late.",
            "theme": "late_delivery",
            "sentiment": "negative"
        },
        {
            "date": "2026-09-29",
            "text": "Food was cold.",
            "theme": "cold_food",
            "sentiment": "negative"
        },
        {
            "date": "2026-09-30",
            "text": "Wrong item received.",
            "theme": "wrong_item",
            "sentiment": "negative"
        },
        {
            "date": "2026-10-01",
            "text": "Delivery was delayed again.",
            "theme": "late_delivery",
            "sentiment": "negative"
        },
        {
            "date": "2026-10-02",
            "text": "Excellent food!",
            "theme": "other",
            "sentiment": "positive"
        },
        {
            "date": "2026-10-10",
            "text": "Outside the week.",
            "theme": "late_delivery",
            "sentiment": "negative"
        }
    ]

    report = weekly_report(reviews, "2026-09-28")

    assert len(report) == 3

    assert report[0]["theme"] == "late_delivery"
    assert report[0]["count"] == 2
    assert report[0]["example"] == "Delivery was late."

    assert report[1]["theme"] == "cold_food"
    assert report[2]["theme"] == "wrong_item"


def test_weekly_report_empty():
    assert weekly_report([], "2026-09-28") == []
