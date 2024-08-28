# SMS Spam Filter

An interactive spam checker for text messages, like the filter built into a phone's messaging app.
Paste a message and it tells you how likely it is to be spam, which folder it would go to, and
which words drove that decision.

Under the hood it compares six classic statistical-learning classifiers, tunes each one with
cross-validation, and ships the best one with a decision threshold chosen so that real messages
are almost never hidden.

![The app scoring a fake delivery-fee scam](reports/figures/app.png)

## Results

Each model was tuned by 5-fold cross-validation on 80% of the messages and scored once on the
held-out 20% (1,035 messages) at a 0.5 threshold.

| Model | Inputs | CV error | Test error | Real messages flagged | Spam caught | AUC |
|---|---|---|---|---|---|---|
| **Logistic regression, ridge** | words | **1.28%** | **1.06%** | 0.11% | 92.4% | 0.985 |
| Logistic regression, LASSO | words | 1.33% | 1.35% | 0.33% | 91.6% | 0.978 |
| Naive Bayes | words | 1.60% | 1.26% | 0.55% | 93.9% | 0.976 |
| KNN (K = 9) | message statistics | 1.91% | 2.03% | 0.88% | 90.1% | 0.966 |
| QDA | message statistics | 2.18% | 2.51% | 0.88% | 86.3% | 0.974 |
| LDA | message statistics | 2.66% | 2.22% | 0.11% | 83.2% | 0.977 |

* **The words matter more than the shape of the message.** The three bag-of-words models beat the
  three models that only see length, capitals, digits, links and prices.
* **LASSO keeps 200 of about 3,000 words** with almost the same accuracy as ridge, which uses all of
  them. That short list is a readable summary of what spam looks like.
* **Threshold.** The app flags a message as spam at a probability of **0.13**, the lowest threshold
  that keeps real messages flagged under 1 in 200 on cross-validated training predictions. On the
  test set that catches **93%** of spam while flagging **0.3%** of real messages.

![Cross-validation curves](reports/figures/cv_curves.png)

| | |
|---|---|
| ![ROC curves](reports/figures/roc.png) | ![Threshold trade-off](reports/figures/threshold.png) |
| ![Top words](reports/figures/top_words.png) | ![Confusion matrix](reports/figures/confusion.png) |

The cross-validation curves show the bias–variance trade-off directly: training error keeps
falling as each model gets more flexible (less smoothing, a weaker penalty, a smaller *K*), while
cross-validated error levels off or rises.

## How it works

1. **Features.** Messages are lower-cased and links, prices, long numbers and other numbers are
   replaced with placeholder words. Each message then becomes a vector of word counts (words seen
   in at least two messages), plus eight "shape" statistics for the models that need a small set of
   continuous inputs.
2. **Models.** Naive Bayes, logistic regression (ridge and LASSO), LDA, QDA and K-nearest
   neighbours, each wrapped in a scikit-learn pipeline.
3. **Model selection.** 5-fold stratified cross-validation picks each model's tuning parameter and
   the best model overall; the test split is only used for the final report.
4. **Decision threshold.** Chosen from out-of-fold predictions so that wrongly hiding a real message
   is rare.
5. **Explanations.** For logistic regression, each word's coefficient is its contribution to the
   log-odds of spam, which the app uses to colour the message.

More detail is in [docs/how-it-works.md](docs/how-it-works.md), which the app also shows.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m spamfilter.train       # downloads the data, compares the models, writes reports/ and models/
streamlit run app.py             # opens the app at http://localhost:8501
pytest                           # unit tests
```

The app trains the model on first launch if `models/spam_model.joblib` does not exist yet.

## Project layout

```
app.py                  Streamlit app
spamfilter/
  data.py               download and load the dataset
  features.py           text normalisation and message statistics
  models.py             the six candidate pipelines and their tuning grids
  train.py              cross-validation, model choice, threshold, figures
  explain.py            per-word log-odds explanations
tests/                  unit tests
reports/                results table and figures from the last training run
docs/how-it-works.md    method write-up shown in the app
```

## Data

[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), T. A. Almeida
and J. M. Gómez Hidalgo (2011), UCI Machine Learning Repository,
[doi:10.24432/C5CC84](https://doi.org/10.24432/C5CC84), licensed CC BY 4.0. The data is downloaded
at training time and is not stored in this repository. After removing duplicate messages there are
5,171 messages, 12.6% of them spam.

## License

Code: MIT, see [LICENSE](LICENSE).
