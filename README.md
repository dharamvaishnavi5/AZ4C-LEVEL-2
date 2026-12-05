# AZ4C Campus Assignment, Level 2: What are customers complaining about?

This is a Level 2 assignment for AZ4C's campus drive. It should take **about 8 to 10 hours**, and you have
**3 days** to submit it. You only need free tools: Python 3.10 or newer, Git and a GitHub account. An AI model is
optional.

> **Keep the `reviews` folder and its function names as they are.** Our hidden tests run your code through
> them, so a renamed or moved folder can't be graded. Add your own files and modules around them. We grade
> one problem: if you started another level first, delete that level's folder before you hand in.

## The business

TiffinRocket (a made-up company) delivers food from local restaurants. Customers leave about 2,000 reviews a
week. Nobody has time to read them, so the same problems come back week after week: late riders, cold food,
missing items.

The operations manager wants two things:

1. Every review tagged with a **theme** (what it is about) and a **sentiment** (how the customer feels).
2. A **weekly report**: the top 3 problems this week, how many reviews complained about each, and one example
   review for each, so she knows what to fix first.

## The labels

| Theme | What it means | Example |
| --- | --- | --- |
| `late_delivery` | The order came late | "waited 90 mins for my food" |
| `cold_food` | The food arrived cold | "biryani was ice cold" |
| `wrong_item` | Wrong or missing items | "ordered momos, got fries" |
| `rude_staff` | Rude rider, restaurant or support staff | "rider shouted at me" |
| `price` | Prices, fees, value for money | "delivery charge is more than the food" |
| `app_issue` | The app, payments, coupons, refunds | "payment deducted but order not placed" |
| `other` | No problem from the list: praise, "it was ok", or a different complaint (such as the taste) | "loved the dosa 😋" |

Sentiment is `positive`, `negative` or `neutral`. Sarcasm counts as what the customer means:
"great, only 90 minutes late 👏" is `late_delivery`, `negative`. When a review has two problems, the theme is the
one the customer complains about first and most.

Real reviews are messy, and yours are too: typos, Hinglish ("khana bilkul thanda tha"), emojis, sarcasm, very short
reviews and reviews with two problems. Some reviews are honestly borderline (is "a little late but ok" neutral or
negative?), so nobody gets 100%.

## Get started

```bash
python data/generate.py --me your.email@example.com   # use the email your invitation was sent to
pip install -r requirements.txt
python -m pytest            # the sample tests: they fail until you write your code
```

`generate.py` makes **your own** `data/reviews.csv`: about 1,500 reviews over four weeks (a sample of the real volume). Only **600 are labelled**
(theme and sentiment filled in); the rest are blank. The labels were made by a busy intern, so a few may be wrong.
Please don't edit the file: we regenerate the same file from your email. If you label more reviews yourself, keep
them in a file of your own and say so in RESEARCH.md.

## Step 1: Research first (RESEARCH.md)

Before you build, compare at least two of these on your labelled data, and fill in `RESEARCH.md` (one page):

- **Keywords and rules**: lists of words per theme ("late", "thanda", "rude"...) and simple rules.
- **A small trained model**: for example Naive Bayes or logistic regression on word counts (scikit-learn is fine,
  or write it yourself).
- **An AI model** (optional): `reviews/llm.py` is ready to call any OpenAI-compatible model, such as Ollama on
  your laptop (free) or Azure for Students.

For each one, report **theme accuracy**, **sentiment accuracy** and the **cost per 1,000 reviews** (time and money).
Measure accuracy on labelled reviews the method did **not** learn from (keep some aside). Also say how you used the
900 unlabelled reviews, if you did: that is part of the research.

## Step 2: Build it

Write the two functions in `reviews/classifier.py`. Each docstring says exactly what it must do.

| Function | What it does |
| --- | --- |
| `classify(texts)` | One `{"theme": ..., "sentiment": ...}` per text, same order |
| `weekly_report(reviews, week_start)` | The top 3 negative themes in that week: `[{"theme", "count", "example"}, ...]` |

`from reviews import classify, weekly_report` must keep working: we call these on reviews you have never seen.
Your code may train when it starts (from `data/reviews.csv`) or load a model file you commit. If you use an AI model,
read the settings from the environment (`llm.py` does): we run it with our own model, so every student is scored
the same way. Write **your own tests** in `tests/` for the cases you found tricky. We read them.

Then add a small script or notebook that prints the weekly report for each week of your data.

## Deliverables

1. A **public GitHub repository** with your code, `RESEARCH.md` and this README.
2. Replace "Your notes" below with: how to run your code; what was hard and how you solved it; what you would
   improve with more time; and an honest note on **how you used AI tools** (ChatGPT, Copilot or others). Using them
   is allowed. Be honest: it counts.
3. A **video of at most 5 minutes** (screen and voice): run your code, show this week's report, and explain one design
   choice in your own words (for example why you picked your method, or how you handle sarcasm). Upload it unlisted to
   YouTube, Loom or Google Drive.

Send the repository link and the video link with the submit link in your invitation email, before the deadline.

## How we score

| Part | Points |
| --- | --- |
| Hidden checks on 300 reviews you have not seen: theme accuracy (20), sentiment accuracy (15), the weekly report (15) | 50 |
| RESEARCH.md: a fair comparison, a clear choice, honest numbers | 15 |
| Video | 15 |
| Code quality | 10 |
| Your own tests | 5 |
| README and AI note | 5 |

Accuracy points come in steps, so a partial solution still earns points. Level 2 adds a bonus of 5.
Working code you understand beats clever code you can't explain. Good luck.


# Your Notes — Solution Implementation

## Project Overview

The idea behind this project was to build a system that could automatically read food-delivery customer reviews and classify them into seven complaint themes and three sentiment categories.

Apart from classifying reviews, I also wanted the system to generate weekly reports showing the three most common negative complaints, how often they occurred and an example of each complaint. This would help the business understand what customers are unhappy about and which problems need more attention.

After trying different classification approaches and comparing their results, I decided to use a hybrid NLP approach that combines TF-IDF, Logistic Regression and rule-based classification.

## Technologies Used

- Python
- Scikit-learn
- Pandas
- NumPy
- Pytest
- Regular expressions
- TF-IDF and Logistic Regression

## How to Run

### 1. Create a virtual environment

```
python -m venv venv
```

Activate it on Windows:

```
venv\Scripts\activate
```

On Linux or macOS:

```
source venv/bin/activate
```

### 2. Install dependencies

```
pip install -r requirements.txt
```

### 3. Generate the dataset

```
python data/generate.py --me your.email@example.com
```

Replace the example email address with the email used for the assignment invitation. I have not included the generated dataset in the repository, so it needs to be generated before running the solution.

### 4. Run the classifier

```
python -c "from reviews import classify; print(classify(['My food arrived late', 'The food was delicious!', 'Great, only 90 minutes late']))"
```

This is a quick way to check how the classifier responds to positive reviews, negative reviews and sarcastic complaints.

### 5. Generate weekly reports

```
python weekly_summary.py
```

This script generates a report for each week in the dataset, showing the three most frequent negative complaint themes, their counts and representative customer reviews.

### 6. Run unit tests

```
python -m pytest -v
```

All 16 tests passed when I tested the solution locally. This includes eight custom tests that I added to check scenarios such as sarcasm, mixed feedback, empty inputs, valid labels and weekly reporting boundaries.

### 7. Reproduce the research experiments

```
python evaluate.py
python evaluate_hybrid.py
python evaluate_hybrid_v2.py
python cross_validate.py
python benchmark.py
```

These are the scripts I used to experiment with different classification approaches, analyse incorrect predictions, perform cross-validation and measure processing speed.

## Solution Architecture

The system first loads the generated dataset and uses the labelled reviews to train two separate Logistic Regression classifiers. One identifies the complaint theme, while the other predicts the sentiment of the review.

The main components of the solution are:

- **Theme classification:** Uses both word-level and character-level TF-IDF features to identify complaint categories.
- **Sentiment classification:** Uses word-level TF-IDF features to classify the sentiment of a review.
- **Keyword fallback:** Helps classify reviews when the theme model is not confident about its prediction.
- **Sarcasm detection:** Uses specific rules to recognise negative feedback disguised as positive statements.
- **Model caching:** Avoids training the models repeatedly during the same execution.
- **Weekly reporting:** Groups and counts negative complaints within a seven-day period.

For weekly reporting, I use the existing labels wherever they are available and classify reviews that still need labels. The function then counts the negative complaints, excludes the `other` category and returns the three most frequent problems along with representative examples.

The final Hybrid V2 classifier is implemented in `reviews/classifier.py`. I also kept the earlier Hybrid V1 implementation in `reviews/classifier_v1.py` so that the experimental comparisons can be reproduced.

## Experimental Results

After testing and comparing the different approaches, I obtained the following results for Hybrid V2.

| Metric | Result |
|---|---:|
| Total reviews | 1,480 |
| Labelled reviews | 600 |
| Unlabelled reviews | 880 |
| Theme accuracy — 80:20 split | 88.33% |
| Sentiment accuracy — 80:20 split | 92.50% |
| Mean theme accuracy — 5-fold CV | 88.17% |
| Mean sentiment accuracy — 5-fold CV | 86.83% |
| Mean theme Macro F1 — 5-fold CV | 86.74% |
| Mean sentiment Macro F1 — 5-fold CV | 83.94% |
| Prediction time per 1,000 reviews | 0.3251 seconds |
| Estimated prediction time per 2,000 reviews | 0.6502 seconds |
| API cost | ₹0 |
| Tests passed | 16/16 |

For the speed comparison, I ran the benchmark five times locally and used the median prediction time. These timings do not include model training. Hardware and electricity costs were also not considered.

Since I used the same labelled dataset during development and cross-validation, these results reflect internal validation performance rather than accuracy on an independent hidden-test dataset.

More details about the experiments, model comparisons and evaluation limitations can be found in `RESEARCH.md`.

## Weekly Report Results

I tested the weekly reporting function on the entire generated dataset and successfully generated reports for all four weeks.

| Week | Most frequent complaint | Count |
|---|---|---:|
| 28 September – 4 October | Rude staff | 49 |
| 5–11 October | Late delivery | 59 |
| 12–18 October | Rude staff | 51 |
| 19–25 October | App issue | 56 |

While going through the weekly reports, I noticed that wrong or missing items appeared among the top three complaints every week.

Although the most frequent complaint changed from week to week, missing or incorrect orders remained a recurring issue. Based on these results, order verification and packaging could be areas worth investigating.

These observations are based on the generated dataset, its existing labels and the classifier's predictions, rather than actual business records.

## Challenges Faced and Solutions

### Hinglish and spelling variations

One of the first challenges I noticed was that customers do not always write reviews in proper English. Many reviews contain Hinglish, informal expressions, abbreviations and spelling mistakes.

To handle this better, I added character-level n-grams alongside word-level TF-IDF features. This helps the theme classifier recognise parts of words even when customers use different spellings or writing styles.

### Sarcasm

Sarcasm was another challenge because positive words do not always mean that a customer had a good experience.

For example, "Great, only 90 minutes late" contains the positive word "great", but the customer is actually complaining about late delivery.

I added specific sarcasm rules to help the classifier handle such reviews instead of relying entirely on positive or negative words.

### Mixed complaints

Some customers mention more than one problem in a single review, while others appreciate one part of the service but complain about another.

This makes it difficult to assign a single theme or sentiment to every review. I decided to rely mainly on the machine-learning predictions and use keyword-based rules only when necessary.

### Limited and noisy labels

Out of the 1,480 reviews, only 600 were labelled. While analysing incorrect predictions, I also noticed that some labels were ambiguous and could be interpreted differently.

I decided not to change the original labels because doing so would introduce my own judgement into the evaluation.

Instead, I used balanced class weights, stratified validation and Macro F1 to better understand how the model performed across different complaint categories.

### Rule-based interference

When I developed Hybrid V1, I initially expected that adding more rules would improve the classifier. However, the experimental results showed that this was not always the case.

Some rules were overriding predictions that the machine-learning model had already classified correctly.

This was one of the main reasons I developed Hybrid V2. I made the fallback mechanism more selective and reduced unnecessary rule-based overrides. This resulted in better cross-validation performance compared to Hybrid V1.

## Future Improvements

Although the current solution meets the main project requirements, there are still several things I would like to explore with more development time:

- Collect more training examples with consistent and accurate labels.
- Improve the model's understanding of Hinglish and other multilingual expressions.
- Explore confidence calibration to better handle uncertain predictions.
- Improve the detection of complex sarcasm and reviews containing multiple complaints.
- Test the final classifier on a completely independent dataset to understand how well it generalises.
- Build a simple dashboard to visualise weekly complaint trends and compare them over time.

## AI Tool Usage

I used ChatGPT as a development assistant throughout this project. It helped me understand the problem statement, explore different classification approaches, write and refine Python code, create evaluation scripts, develop additional test cases and prepare the documentation.

I ran the code, experiments and tests locally and checked the outputs at each stage. Whenever something did not work as expected, I used the results to understand the problem and make further improvements.

For example, the decision to move from Hybrid V1 to Hybrid V2 was based on the experimental results and the problems I noticed during error analysis.

The reported accuracy scores and benchmark timings are based on actual local executions. The processing time for 2,000 reviews is an estimate calculated from the measured benchmark for 1,000 reviews.

Although I used ChatGPT during development, the final application does not require an external LLM or paid AI API to run.

## Conclusion

One of my main takeaways from this project was that the model with the highest accuracy is not necessarily the best choice for every problem. I also had to consider processing speed, cost, the type of language customers use and how useful the predictions would be for weekly reporting.

After comparing different approaches, I found Hybrid V2 to provide a good balance between these factors. It performs well across complaint categories, runs locally and does not require any paid APIs.

The project also helped me understand the importance of error analysis, testing and evaluating different approaches before selecting a final model.

The final solution takes unstructured customer feedback and converts it into useful weekly complaint reports while maintaining the interfaces provided in the original starter pack.