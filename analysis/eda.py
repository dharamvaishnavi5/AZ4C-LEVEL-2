
import pandas as pd

# Load dataset
df = pd.read_csv("data/reviews.csv")

print("\n========== DATASET OVERVIEW ==========")

print("Total reviews:", len(df))
print("Columns:", df.columns.tolist())

print("\n========== FIRST 10 REVIEWS ==========")
print(df.head(10).to_string(index=False))

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# Identify labelled and unlabelled reviews
labelled = df[
    df["theme"].notna() &
    df["sentiment"].notna()
]

unlabelled = df[
    df["theme"].isna() |
    df["sentiment"].isna()
]

print("\n========== LABEL DISTRIBUTION ==========")

print("Labelled reviews:", len(labelled))
print("Unlabelled reviews:", len(unlabelled))

print("\nTheme distribution:")
print(labelled["theme"].value_counts())

print("\nSentiment distribution:")
print(labelled["sentiment"].value_counts())

print("\n========== SAMPLE REVIEWS ==========")

for _, row in labelled.head(15).iterrows():
    print("\nReview:", row["text"])
    print("Theme:", row["theme"])
    print("Sentiment:", row["sentiment"])
