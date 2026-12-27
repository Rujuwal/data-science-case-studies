# 6. AdEase: Wikipedia page-view forecasting

**Goal:** forecast the next 30 days of Wikipedia page views for each language, with and without an ad-campaign signal, so an ad company can plan where to place ads. Includes a pipeline that runs the same model search on any number of series.

**Data:** daily views for 145,063 Wikipedia pages over 550 days (1 Jul 2015 to 31 Dec 2016), plus a 0/1 campaign flag for English (54 flagged days). Page names carry language, access type and agent. 7.8% of cells are empty.

## Approach
1. Parse `TITLE_language.wikipedia.org_access_agent` names (titles can contain underscores), group pages into 7 languages plus Media / other, profile missing values (mostly pages that start late) and explore views, weekday patterns, growth and spikes.
2. Pivot to one daily series per language, test stationarity (ADF and KPSS), decompose with STL, read ACF and PACF.
3. Model log views with **ARIMA**, **SARIMA** (grid search on AIC, d = 1, D = 1, s = 7), **SARIMAX** (English, campaign flag as exogenous) and **Prophet** (changepoint prior tuned), against a seasonal-naive baseline.
4. Score on three rolling 30-day windows (MAPE and RMSE), check residuals (Ljung-Box), and forecast 30 days ahead with 95% intervals.
5. All of it runs through one function, `run_pipeline(name, series, exog=None)`, in parallel across series.
6. Answers the seven questionnaire items in the report.

## Results
- **English SARIMAX: mean MAPE 5.7%, December holdout 4.4%**, against 7.5% for the seasonal naive and 6.0% for SARIMA without the flag.
- Best mean MAPE for the other series: Chinese 5.3%, Japanese 5.7%, German 5.9%, French 7.8%, Russian 10.7%, Spanish 14.1%, Media / other 14.8%.
- Campaign days are about **20% busier** in the SARIMAX model (95% interval 18% to 21%); the raw median uplift against nearby unflagged days is 29%. Flagged days come in a few clusters, so read this as indicative.
- All eight series become stationary after one difference of the log series; weekly seasonality is strongest in Spanish (about 40% peak-to-trough) and weakest in Russian.
- Spanish December traffic drops 24 to 30% against November, and Russian has a 3.3x surge in July and August 2016, which is why those series are hard to forecast.
- Known weakness: the Japanese and German forward forecasts start from end-of-year spikes and are probably too high.

| | | |
|---|---|---|
| ![MAPE by model](images/mape_heatmap.png) | ![English holdout](images/holdout_english.png) | ![30-day forecast](images/forward.png) |

Full write-up: [report/AdEase_TimeSeries_RujuwalGarg.pdf](report/AdEase_TimeSeries_RujuwalGarg.pdf)

## Data source
- **Page views:** `train_1.csv` (about 278 MB), the Wikipedia web-traffic data used in the Kaggle "Web Traffic Time Series Forecasting" competition, as shipped in Scaler's [Google Drive folder](https://drive.google.com/drive/folders/1mdgQscjqnCtdg7LGItomyK0abN6lcHBb).
- **Campaign flag:** `Exog_Campaign_eng` (550 rows, header `Exog`) from the same folder.
- The data is not redistributed in this repo.
- Note: summing all rows of a language counts all-access, desktop and mobile-web rows together, so absolute levels are about twice true views; percentages, growth and MAPE are not affected.

## How to run
Place `train_1.csv` and `Exog_Campaign_eng` in `src/`. Needs `statsmodels`, `prophet`, `pandas`, `matplotlib`, `seaborn` and `reportlab` (about 10 minutes on two cores). From `src/`:
```bash
python prep.py             # parse, nulls, EDA, language series
python stationarity.py     # ADF, KPSS, STL, ACF and PACF
python forecast.py         # model grids, rolling evaluation, forward forecast
python campaign_effect.py  # size of the campaign effect
python yearly_check.py     # side check: yearly seasonality in Prophet
python make_figs.py        # forecast figures
python build_pdf.py
```
