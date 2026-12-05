# Research Note — Customer Complaint Classification

## 1. What I compared

I started by exploring the dataset, which contains 1,480 food-delivery reviews. Out of these, 600 were labelled and 880 were unlabelled.

I experimented with five different classification approaches to see which one worked best for identifying complaint themes and sentiments. For the initial comparison, I used an 80:20 stratified split based on theme, with 480 reviews for training and 120 for validation (`random_state=42`). To avoid data leakage, I fitted the vectorizers and classifiers only on the training data.

| Approach | Theme accuracy | Sentiment accuracy | Time / 1,000 reviews | API cost |
|---|---:|---:|---:|---:|
| Keywords and rules | 61.67% | 45.83% | 0.1079 s | ₹0 |
| Word TF-IDF + LR | 85.00% | 94.17% | 0.0403 s | ₹0 |
| Word + Character TF-IDF + LR | 89.17% | 93.33% | 0.2060 s | ₹0 |
| Hybrid V1 | 84.17% | 91.67% | 0.3519 s | ₹0 |
| Hybrid V2 | 88.33% | 92.50% | 0.3251 s | ₹0 |

To compare processing speed, I ran each approach five times on a workload of 1,000 reviews prepared from the unlabelled data and recorded the median prediction time. Training time was not included.

All five approaches run locally, so there are no API charges. Hardware and electricity costs were not included in the comparison.

### Five-fold cross-validation

I wanted to check whether the models performed consistently rather than relying on the results of just one training and validation split. For this reason, I also performed stratified five-fold cross-validation.

| Approach | Theme accuracy | Theme Macro F1 | Sentiment accuracy | Sentiment Macro F1 |
|---|---:|---:|---:|---:|
| Word TF-IDF + LR | 87.50% | 85.80% | 87.67% | 84.73% |
| Word + Character TF-IDF + LR | 88.17% | 86.02% | 86.83% | 83.82% |
| Hybrid V1 | 82.83% | 81.45% | 85.50% | 82.40% |
| Hybrid V2 | 88.17% | 86.74% | 86.83% | 83.94% |

## 2. Labels

I used the original 600 labelled reviews provided in the dataset without making any changes or manually adding new labels. The remaining 880 unlabelled reviews were used for predictions, speed testing and generating weekly complaint reports.

While going through the incorrect predictions, I noticed that some reviews had unclear sentiments, potentially inconsistent labels or more than one complaint.

Although I felt that a few reviews could fit into a different category, I decided to keep the original labels unchanged. Changing them based on my own interpretation could have introduced bias into the evaluation.

## 3. What I chose and why

After comparing the results, I decided to use Hybrid V2 as my final classifier.

It uses a combination of word and character TF-IDF for theme classification and word TF-IDF for sentiment classification. Both classifiers use Logistic Regression with balanced class weights. I also included keyword-based fallback rules for low-confidence predictions and specific rules for handling sarcasm.

Hybrid V2 did not perform the best in every metric. The word-only model performed slightly better at sentiment classification. However, Hybrid V2 achieved the highest theme Macro F1 score during cross-validation.

Since the main purpose of this project is to identify customer complaints and generate weekly reports, I gave more importance to theme classification when choosing the final model.

Processing speed and cost were also important factors. Based on the benchmark results, Hybrid V2 would take approximately 0.6502 seconds to process 2,000 reviews after training. It also runs locally without any API charges, making it a practical choice for TiffinRocket's weekly reporting requirements.

## 4. Where it goes wrong

While testing the different models, I came across a few interesting cases where the predictions were incorrect.

- **Hinglish:** The review "deliver hone mein bahut time laga" was classified as `price` by the word-and-character model, even though the complaint was about `late_delivery`.
- **Multiple complaints:** One review mentioned both an app freeze and high delivery charges. The model predicted `app_issue`, while the original label was `price`. This shows how difficult it can be to select a single theme when a review mentions multiple problems.
- **Ambiguous sentiment:** The phrase "average taste" was classified as negative by the word-only model, although the original sentiment label was neutral.

Looking at these mistakes helped me understand where the initial models were struggling and what needed to be improved in the hybrid approach.

However, the final model still has some limitations. Unfamiliar slang, complex sarcasm, reviews with multiple complaints and potentially inconsistent labels can affect its predictions.

Another limitation is that I used the same labelled dataset during model development and cross-validation. Therefore, the reported results give an idea of the model's performance during internal validation but do not guarantee the same performance on an independent hidden-test dataset.

## 5. One number that shows it works

The result I would highlight is the **86.74% theme Macro F1 score** achieved by Hybrid V2 across five validation folds.

I chose this metric because it gives equal importance to every complaint category, including those with fewer training examples, rather than focusing only on overall accuracy.

The final model also achieved 88.17% mean theme accuracy and 86.83% mean sentiment accuracy. Apart from the classification results, it passed all 16 tests and successfully generated weekly complaint reports for all four weeks in the dataset.

Overall, I found Hybrid V2 to be a good balance between classification performance, processing speed and cost. There is still room for improvement, especially in understanding informal language and more complex customer reviews, but the current solution meets the main requirements of the project.