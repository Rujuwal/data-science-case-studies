# 1. Jamboree: predicting graduate admission chances

**Goal:** show which applicant attributes drive the chance of admission and build an explainable model that predicts it, for a "chance of admit" tool on Jamboree's website.

**Data:** 500 applicants, 7 predictors (GRE, TOEFL, University Rating, SOP, LOR, CGPA, Research) and a continuous target between 0 and 1. No missing values or duplicates. 80/20 split (400 train, 100 test).

## Approach
1. Cleaning (stripped column names, dropped the row id) and univariate and bivariate EDA.
2. OLS regression with statsmodels; multicollinearity checked with VIF; non-significant predictors removed.
3. Ridge and Lasso compared with OLS; assumption checks (linearity, residual mean, homoscedasticity, normality) with robust HC3 errors as a sensitivity test.

## Results
- Final model on GRE, TOEFL, LOR, CGPA and Research: **test R² 0.816**, MAE 0.043 (about 4.3 percentage points), RMSE 0.061. Train and test scores are close, so there is no sign of overfitting.
- **CGPA is the strongest driver** (+0.115 chance per CGPA point). University Rating and SOP are not significant once the other variables are in.
- Residual variance is not constant and residuals are left-skewed; conclusions about the drivers hold under robust standard errors.

| | | |
|---|---|---|
| ![correlation](images/corr.png) | ![predicted vs actual](images/pred_actual.png) | ![coefficients](images/coef.png) |

Full write-up: [report/Jamboree_LinearRegression_RujuwalGarg.pdf](report/Jamboree_LinearRegression_RujuwalGarg.pdf)

## Data source
- **Dataset:** Jamboree graduate admissions data, 500 rows x 9 columns, supplied with the Scaler case study.
- **Download:** [Jamboree_Admission.csv](https://d2beiqkhq929f0.cloudfront.net/public_assets/assets/000/001/839/original/Jamboree_Admission.csv) (public link from the case-study brief).
- The file is not redistributed in this repo.

## How to run
Download the file above into `src/` as `Jamboree_Admission.csv`, then from `src/`:
```bash
python analysis.py     # analysis, figures, results.pkl
python build_pdf.py    # builds the PDF report
```
