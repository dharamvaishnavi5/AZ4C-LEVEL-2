
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load dataset
df = pd.read_csv("data/reviews.csv")

# Keep only reviews with both labels
labelled = df.dropna(subset=["theme", "sentiment"])

# Create output folder
output_dir = Path("analysis/plots")
output_dir.mkdir(parents=True, exist_ok=True)

# -------------------------------
# 1. Theme distribution
# -------------------------------

theme_counts = labelled["theme"].value_counts()

plt.figure(figsize=(10, 5))
theme_counts.plot(kind="bar")
plt.title("Distribution of Review Themes")
plt.xlabel("Theme")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.savefig(output_dir / "theme_distribution.png")
plt.close()

# -------------------------------
# 2. Sentiment distribution
# -------------------------------

sentiment_counts = labelled["sentiment"].value_counts()

plt.figure(figsize=(8, 5))
sentiment_counts.plot(kind="bar")
plt.title("Distribution of Review Sentiments")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(output_dir / "sentiment_distribution.png")
plt.close()

# -------------------------------
# 3. Theme vs sentiment
# -------------------------------

theme_sentiment = pd.crosstab(
    labelled["theme"],
    labelled["sentiment"]
)

theme_sentiment.plot(kind="bar", figsize=(11, 6))
plt.title("Sentiment Distribution Across Themes")
plt.xlabel("Theme")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=35, ha="right")
plt.legend(title="Sentiment")
plt.tight_layout()
plt.savefig(output_dir / "theme_vs_sentiment.png")
plt.close()

print("Visualizations generated successfully!")
print("Saved inside:", output_dir)
