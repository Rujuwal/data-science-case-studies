# 3. Ola: predicting driver attrition

**Goal:** predict whether a driver will leave Ola, so retention effort goes to the drivers most likely to go.

**Data:** 19,104 monthly records of 2,381 drivers (Jan 2019 to Dec 2020), collapsed to one row per driver. 67.9% have left.

## Approach
1. Date parsing and aggregation of monthly rows into driver-level features (rating and income changes, business value, months reported).
2. KNN imputation for missing age and gender, validated against hold-out values.
3. Class-imbalance treatment with **SMOTE-NC applied inside each cross-validation fold** (no leakage into validation folds).
4. Random Forest (bagging), Gradient Boosting and XGBoost (boosting) tuned by 5-fold randomised search; logistic regression as the baseline.
5. Leakage check: months reported lifts AUC to 0.96 but is only known after the fact, so it is excluded.

## Results
| Model | Test ROC AUC |
|---|---|
| Logistic regression (baseline) | 0.856 |
| Random Forest | 0.898 |
| XGBoost | 0.904 |
| Gradient Boosting | 0.907 |

- The three ensembles are statistically indistinguishable (95% intervals overlap); test accuracy is about 80%.
- **The latest quarterly rating is the clearest signal:** 82% of drivers with rating 1 left versus 9% with rating 4. Low business value, months without business and low income also go with leaving.

| | | |
|---|---|---|
| ![ROC](images/roc.png) | ![feature importance](images/importance.png) | ![confusion matrix](images/confusion.png) |

Full write-up: [report/OLA_EnsembleLearning_RujuwalGarg.pdf](report/OLA_EnsembleLearning_RujuwalGarg.pdf)

## Data source
- **Dataset:** Ola driver monthly records (`ola_driver.csv` in the case-study brief), 19,104 rows x 13 columns including an index, supplied by Scaler for the Ola business case.
- **Access:** the file is available to Scaler learners from the case-study page on the Scaler platform. There is no public download link, and the data is not redistributed in this repo.

## How to run
Save the Ola file into `src/` as `data.csv`, then from `src/`:
```bash
python analysis.py
python build_pdf.py
```
