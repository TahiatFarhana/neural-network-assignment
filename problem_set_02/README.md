# Term Deposit Subscription Prediction

The goal is to predict whether a bank customer will subscribe to a term deposit, using Logistic Regression. The data is the Bank Marketing dataset linked in the assignment. The notebook downloads it, so it is not stored here.

## Approach and methodology

I first explored the data: column types, missing values, duplicates, class balance and subscription rates by job, month and previous campaign result.

Number columns are scaled and text columns are one-hot encoded. The data is split 80% for training and 20% for testing, keeping the same share of "yes" customers in both. The regularisation strength and class weighting are chosen with 5-fold cross-validation, and so is the decision threshold.

The call duration is only known after a call, so the main model leaves it out. A second model includes it to show how much difference it makes.

I report precision, recall, F1 and ROC AUC as well as accuracy, because accuracy alone can mislead when one class is much larger.

## Findings

Only about 12% of customers subscribed, so the classes are very imbalanced.

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|---|
| Without duration (main) | 0.20 | 87.4% | 46.0% | 44.5% | 0.45 | 0.77 |
| With duration | 0.21 | 89.0% | 52.3% | 65.6% | 0.58 | 0.91 |

The test set has 9,043 customers, of whom 1,058 subscribed. The main model found 471 of them, missed 587 and wrongly picked 553 who did not subscribe.

Its accuracy (87.4%) is slightly lower than always answering "no" (88.3%). That does not make it useless, because always answering "no" finds no subscribers at all. About 46% of the customers it picks do subscribe, compared with about 12% of all customers, so it is roughly four times better than calling people at random.

Adding call duration raises ROC AUC from 0.77 to 0.91. This looks much better, but duration is not known before a call, so it would not be a fair result for predicting in advance.

A successful previous campaign was the strongest positive sign, and about 65% of those customers subscribed again. Students and retired people had the highest subscription rates by job, and blue-collar workers the lowest. March, September, October and December had high rates, while May was the lowest. An unknown contact type, a failed previous campaign and January had negative coefficients. These are patterns in the data and do not prove cause. The month effects in particular may come from how the campaigns were run.

The bank could use the model to decide whom to call first, starting with customers who said yes before. The threshold can be lowered to reach more subscribers, at the cost of more wasted calls.

## How to run

Open `term_deposit_logistic_regression.ipynb` in Google Colab and choose **Run all**.
