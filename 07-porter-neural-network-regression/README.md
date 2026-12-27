# 7. Porter: delivery time estimation with neural networks

**Goal:** predict how many minutes a food delivery will take, at the moment the order is placed, from the order contents, the restaurant, the order channel, the time of day and how many delivery partners are free.

**Data:** 175,777 deliveries over four weeks (21 Jan to 18 Feb 2015), 14 columns. No missing values in this copy of the file, 949 rows with impossible values (negative counts or prices, maximum price below minimum, zero subtotal) dropped, then 5.2% of rows flagged as outliers with a 3 x IQR rule.

## Approach
1. Build the target (`actual_delivery_time - created_at`, as a pandas Timedelta, in minutes), plus hour of day, day of week and a weekend flag.
2. Data-quality rules, null handling (median / mode fallback), one-hot encoding of market, order protocol, store category (73), hour and weekday; engineered busy ratio, free partners, orders per partner, average item price (126 model inputs).
3. EDA with count plots, scatter plots and a correlation matrix; outliers by IQR, z-score and percentile methods, box plots and distributions before and after.
4. 70 / 10 / 20 split, standard scaling fitted on the training rows only, mean baseline, linear regression, **random forest** and gradient boosting.
5. **Keras neural network**: ten configurations (depth, activation, optimizer, learning rate, dropout, batch norm, loss), early stopping, selection on the validation set, longer final run.
6. Checks: outlier removal against none, train-on-early-weeks / test-on-last-week split, feature importance.

## Results (test set, 33,155 deliveries, RMSE and MAE in minutes)
| Model | RMSE | MAE | R-squared |
|---|---|---|---|
| Mean baseline | 9.06 | 7.27 | 0.000 |
| Linear regression | 2.68 | 1.87 | 0.912 |
| Random forest | 2.14 | 1.62 | 0.944 |
| Gradient boosting | 0.99 | 0.76 | 0.988 |
| **Neural network (128-64-32, ReLU, Adam 0.01)** | **0.33** | **0.27** | **0.9987** |

- Adam with learning rate 0.01 was the best of ten configurations; SGD with momentum, RMSprop, a lower learning rate, Huber loss, batch normalisation and dropout were all worse in the same 60 epochs (dropout by far).
- Outstanding orders, busy and on-shift partners, and estimated driving time matter most. Delivery time peaks when the busy ratio is near 1, a shape linear models cannot follow.
- The split by date gives almost the same accuracy as the random split.
- **Caveat:** every delivery time is a whole number of minutes, none is under 32 minutes, and the network explains 99.9% of the variance. Real delivery times are never that predictable, so this file looks synthetic or heavily processed; expect lower accuracy on live data.

| | | |
|---|---|---|
| ![loss curves](images/loss_curves.png) | ![predicted vs actual](images/pred_vs_actual.png) | ![importance](images/importance.png) |

Full write-up: [report/Porter_NeuralNetworkRegression_RujuwalGarg.pdf](report/Porter_NeuralNetworkRegression_RujuwalGarg.pdf)

## Data source
- **File:** `data_2.csv` (15.7 MB) from Scaler's case-study link: https://drive.google.com/file/d/1kkgBGldeswHBgVKEJiqqG7VZvqZNMc-5/view
- In the file the partner columns are named `*_dashers`; the case brief calls them partners.
- The data is not redistributed in this repo.

## How to run
Place `data_2.csv` in `src/` (about 10 minutes on two CPU cores; needs `tensorflow` or `tensorflow-cpu`). From `src/`:
```bash
python prep_eda.py   # target, features, cleaning, EDA, outliers
python models.py     # split, scaling, RF, ten neural network configurations, robustness checks
python build_pdf.py
```
