"""Descriptive size of the campaign effect on English views: each flagged day against non-flagged days within +/-10 days
(same weekday where one exists), and the Russian spike in the same weeks, for context."""
import pickle
import numpy as np, pandas as pd
tot = pd.read_pickle("lang_total.pkl"); ex = pd.read_pickle("exog.pkl")["Exog"]
y = np.log(tot["English"]); rows = []
for d in ex.index[ex == 1]:
    near = y[(abs((y.index - d).days) <= 10) & (ex == 0)]
    same = near[near.index.dayofweek == d.dayofweek]
    if len(same): rows.append((d, float(np.exp(y[d] - same.mean()) - 1)))
eff = pd.DataFrame(rows, columns=["date", "uplift"])
ru = tot["Russian"]; ru_peak = ru["2016-07-25":"2016-08-10"].median() / ru["2016-06-01":"2016-07-10"].median()
F = pickle.load(open("forecast_results.pkl", "rb"))["results"]["English"]
c, se = F["exog_coef"], F["exog_se"]
out = {"n_flag": int((ex == 1).sum()), "n_compared": len(eff), "median_uplift": float(eff.uplift.median()), "mean_uplift": float(eff.uplift.mean()),
       "q25": float(eff.uplift.quantile(.25)), "q75": float(eff.uplift.quantile(.75)),
       "coef": c, "coef_lo": c - 1.96 * se, "coef_hi": c + 1.96 * se, "model_uplift": float(np.exp(c) - 1),
       "model_lo": float(np.exp(c - 1.96 * se) - 1), "model_hi": float(np.exp(c + 1.96 * se) - 1), "russian_ratio": float(ru_peak),
       "en_plateau_ratio": float(tot["English"]["2016-07-25":"2016-08-10"].median() / tot["English"]["2016-06-01":"2016-07-10"].median())}
pickle.dump(out, open("campaign_effect.pkl", "wb")); print(out)
