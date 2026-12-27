"""Exploratory check: does yearly seasonality help Prophet with only 18 months of data? Also Dec/Nov ratios in both years."""
import pickle, logging, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); logging.getLogger("cmdstanpy").setLevel(logging.ERROR); logging.getLogger("prophet").setLevel(logging.ERROR)
from prophet import Prophet

tot = pd.read_pickle("lang_total.pkl")
mape = lambda a, f: float(np.mean(np.abs(a - f) / a) * 100)
rows = []
for l in tot.columns:
    y = np.log(tot[l])
    for k, end in enumerate((460, 490, 520)):
        tr, te = y.iloc[:end], y.iloc[end:end + 30]
        r = {"Series": l, "Fold": k + 1}
        for name, yr in [("weekly only", False), ("weekly + yearly", 3)]:
            m = Prophet(yearly_seasonality=yr, weekly_seasonality=True, daily_seasonality=False, changepoint_prior_scale=0.05)
            m.fit(pd.DataFrame({"ds": tr.index, "y": tr.values}))
            p = m.predict(pd.DataFrame({"ds": te.index}))["yhat"].values
            r[name] = mape(np.exp(te.values), np.exp(p))
        rows.append(r)
res = pd.DataFrame(rows)
mm = lambda s, p: tot[tot.index.to_period("M") == p].mean()
ratio = pd.DataFrame({"Dec/Nov 2015": mm(tot, "2015-12") / mm(tot, "2015-11"), "Dec/Nov 2016": mm(tot, "2016-12") / mm(tot, "2016-11")})
pickle.dump({"prophet_yearly": res, "dec_nov": ratio}, open("yearly_check.pkl", "wb"))
print(res.groupby("Series")[["weekly only", "weekly + yearly"]].mean().round(1)); print(ratio.round(3))
