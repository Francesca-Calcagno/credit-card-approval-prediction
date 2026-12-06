# Credit Card Approval Prediction

Supervised learning project in R: predicting whether a credit card application is **rejected**, comparing six classifiers on an imbalanced dataset and tuning the decision threshold on F1. The full write-up is in [`report/report.pdf`](report/report.pdf); the analysis source is [`analysis.Rmd`](analysis.Rmd).

## Dataset

[Credit Card Details](https://www.kaggle.com/datasets/rohitudageri/credit-card-details) (Kaggle): demographic, financial and employment information on applicants. The target `Label` is 1 when the application is rejected and 0 when it is approved, so the positive class is **rejection**, about 10% of the cases. The data is **not included** in this repository: download it from Kaggle and place the training and test CSV files in `data/` with the names expected by `analysis.Rmd` (`credit_card_train.csv`, `credit_card_test.csv`).

## Approach

**Exploratory analysis.** Missing values, class imbalance, skewed numeric variables (income, employment days), rare categories, correlations (e.g. `Children` and `Family_Members`) and the relationship between income type and the outcome. The placeholder value 365243 in `Employed_days` is treated as missing.

**Feature engineering.** `log_income` (log1p of annual income), `age` and `years_work` (converted from day counts to years).

**Preprocessing** (`recipes` pipeline): grouping of rare categories, median/mode imputation, dummy encoding, removal of zero and near-zero variance predictors, Yeo-Johnson transformation and normalisation. The analysed sample has 995 applications, split 80/20 into 797 for training and 198 for validation.

**Models.** Logistic regression, LDA, QDA, decision tree, Random Forest and Gradient Boosting, trained with 10-fold cross-validation optimising ROC, with in-fold downsampling of the majority class. For each model, the decision threshold is chosen to maximise F1 on the validation set.

## Results

| Model | CV AUC (mean) | Validation AUC | F1 at tuned threshold |
|---|---|---|---|
| **Random Forest** | 0.702 | **0.737** | **0.393** |
| Gradient Boosting | 0.716 | 0.693 | 0.377 |
| Decision tree | 0.644 | 0.693 | 0.303 |
| Logistic regression | 0.584 | 0.577 | 0.248 |
| QDA | 0.598 | 0.504 | 0.232 |
| LDA | 0.577 | 0.523 | 0.217 |

Tree-based methods outperform the linear ones, consistent with non-linear relationships between predictors and outcome.

**Selected model: Random Forest** (threshold 0.59). On the validation set it catches 12 of the 21 rejected applications (recall 0.57, precision 0.30, balanced accuracy 0.71), with 28 false positives and 9 false negatives. The most important predictors are `years_work`, `age` and `log_income`, followed by family size and marital status. The final model is also applied to the test set to produce a rejection probability and a decision for each applicant.

## Limitations

- Moderate discriminative power (AUC 0.74): this is a first-pass model, not a deployable scoring system.
- The validation set contains only **21 rejected applications**, so all metrics have wide uncertainty.
- The decision threshold is tuned on the same validation split used to report the metrics, so the F1 values are optimistic.

## Reproduce

Install the R packages used in the report (among others `tidyverse`, `caret`, `recipes`, `pROC`, `randomForest`, `gbm`, `rpart`, `MASS`, `DataExplorer`, `precrec`), put the data in `data/` and knit `analysis.Rmd`.

## Author

**Francesca Calcagno**, Master's student in Data Science
[LinkedIn](https://www.linkedin.com/in/francesca-calcagno-9554a5381/) · [GitHub](https://github.com/Francesca-Calcagno)
