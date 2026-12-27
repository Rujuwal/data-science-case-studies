# 2. LoanTap: predicting personal loan default

**Goal:** decide whether a personal-loan applicant should get a credit line, and show how the cut-off should be chosen. Target: Charged Off (1) versus Fully Paid (0).

**Data:** 396,030 loans, 27 columns; 19.6% charged off. Stratified 80/20 split (316,824 train, 79,206 test).

## Approach
1. EDA of loan terms, borrower profile and credit history; chi-square tests for state and zip code.
2. Missing values (mort_acc, emp_length, revol_util and others) imputed with group medians or modes; outliers capped; engineered flags and year features.
3. Logistic regression (statsmodels for inference, scikit-learn for comparison) on 35 features after a VIF check.
4. Evaluation with ROC AUC, average precision, precision-recall trade-off and threshold analysis rather than accuracy alone.

## Results
- **ROC AUC 0.707**, average precision 0.366 (no-skill 0.196); train and test match, so no overfitting.
- The default 0.5 cut-off catches only 7.6% of defaulters. **A cut-off of 0.21 catches 59.7% of defaulters at 32.7% precision**; 0.14 catches 81.7% at 26.6%.
- Drivers of default: interest rate (grade), 60-month term, DTI, lower income, high revolving utilisation, renting.
- Zip code almost perfectly separates defaulters but appears in all 51 states, so it was treated as a data artefact and kept out of the model.

| | | |
|---|---|---|
| ![ROC](images/roc.png) | ![threshold](images/threshold.png) | ![coefficients](images/coef.png) |

Full write-up: [report/LoanTap_LogisticRegression_RujuwalGarg.pdf](report/LoanTap_LogisticRegression_RujuwalGarg.pdf)

## Data source
- **Dataset:** LoanTap loan data (`LoanTapData.csv` in the case-study brief), 396,030 rows x 27 columns, supplied by Scaler for the LoanTap business case.
- **Access:** the file is available to Scaler learners from the case-study page on the Scaler platform. There is no public download link, and the data is not redistributed in this repo.

## How to run
Save the LoanTap file into `src/` as `data.csv`, then from `src/`:
```bash
python analysis.py
python build_pdf.py
```
