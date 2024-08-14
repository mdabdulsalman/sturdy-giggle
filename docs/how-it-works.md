### The problem

Every message is either **spam** (unwanted, usually trying to sell something or trick you) or **ham**
(a real message). That makes this a two-class **classification** problem: given the text, estimate
the probability that it is spam, then decide which folder it goes in.

### Turning text into numbers

* **Bag of words.** Each message becomes a row of word counts. Before counting, links, prices,
  long numbers (phone or short codes) and other numbers are replaced with placeholder words
  (`[link]`, `[price]`, `[long number]`, `[number]`), because the exact number matters less than
  the fact that there is one. About 3,000 words appear in at least two messages.
* **Message statistics.** Eight numbers describe each message's shape: its length, word count,
  share of digits, share of capital letters, exclamation marks, and whether it contains a link,
  a price or a long number. These feed the models that need a small set of continuous inputs.

### The models compared

| Model | Idea |
|---|---|
| Naive Bayes | Models how words are distributed in spam and in ham, treats words as independent, and uses Bayes' rule to turn that into a spam probability. |
| Logistic regression (ridge) | Models the log-odds of spam as a weighted sum of words; a ridge penalty shrinks all weights towards zero to stop the model memorising rare words. |
| Logistic regression (LASSO) | Same, but the LASSO penalty sets most weights exactly to zero, so it also picks a short list of words that matter. |
| LDA / QDA | Model the message statistics in each class as multivariate normal distributions (shared covariance for LDA, separate for QDA), then classify with Bayes' rule. |
| KNN | Labels a message by the majority of its *K* most similar training messages, measured on the scaled statistics. |

### Training and testing honestly

* 20% of messages are held back as a **test set** and used once, at the very end.
* Each model's tuning knob (smoothing for naive Bayes, penalty strength for logistic regression,
  regularisation for QDA, *K* for KNN) is chosen by **5-fold cross-validation** on the other 80%.
* The cross-validation curves show the **bias–variance trade-off**: as a model becomes more
  flexible its training error keeps falling, but its cross-validated error falls and then rises
  again once it starts fitting noise.

### Choosing the threshold

A 50% cut-off treats both mistakes as equally bad, but hiding a real message is worse than letting
one spam through. The default threshold is the lowest one (catching the most spam) that still
flags no more than **1 in 200** real messages, measured on cross-validated predictions from the
training data. You can move it with the slider and watch the verdict change.

### Explaining a score

For the logistic regression model, every word has a weight: its contribution to the log-odds of
spam. The highlighted message shows those weights, red pushing towards spam and green towards a
real message. Hover over a word to see its exact weight.

### Data

[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) by Tiago A.
Almeida and José María Gómez Hidalgo (2011), UCI Machine Learning Repository, CC BY 4.0.
Duplicate messages are removed before training, leaving 5,171 unique messages (12.6% spam).
