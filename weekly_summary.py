
from datetime import date, timedelta
from reviews import load_reviews, weekly_report


def main():

    reviews = load_reviews()

    if not reviews:
        print("No reviews available.")
        return

    dates = [
        date.fromisoformat(review["date"])
        for review in reviews
    ]

    first_date = min(dates)
    last_date = max(dates)

    week_start = first_date - timedelta(
        days=first_date.weekday()
    )

    print("=" * 70)
    print("TIFFINROCKET - WEEKLY CUSTOMER COMPLAINT REPORT")
    print("=" * 70)

    print(f"Total reviews: {len(reviews)}")
    print(f"Dataset period: {first_date} to {last_date}")

    week_number = 1

    while week_start <= last_date:

        week_end = week_start + timedelta(days=6)

        report = weekly_report(
            reviews,
            week_start.isoformat()
        )

        print("\n" + "=" * 70)

        print(
            f"WEEK {week_number}: "
            f"{week_start} to {week_end}"
        )

        print("=" * 70)

        if not report:

            print("No negative complaint themes found.")

        else:

            for rank, item in enumerate(report, start=1):

                theme = item["theme"].replace(
                    "_", " "
                ).title()

                print(f"\nRank {rank}: {theme}")
                print(f"Complaints: {item['count']}")
                print(f"Example: {item['example']}")

        week_start += timedelta(days=7)
        week_number += 1

    print("\n" + "=" * 70)
    print("END OF REPORT")
    print("=" * 70)


if __name__ == "__main__":
    main()
