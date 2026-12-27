"""Part 3: ARIMA, SARIMA/SARIMAX and Prophet for every language with one reusable pipeline."""
import pickle, time, warnings, logging, itertools
from multiprocessing import Pool
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
logging.getLogger("cmdstanpy").setLevel(logging.ERROR); logging.getLogger("prophet").setLevel(logging.ERROR)

H = 30                                   # forecast horizon in days
FOLD_ENDS = [460, 490, 520]              # training windows (days); each is followed by a 30-day test window
ARIMA_GRID = [(p, 1, q) for p in range(4) for q in range(3)]                                  # d = 1 from the stationarity tests
SARIMA_GRID = [((p, 1, q), (P, 1, Q, 7)) for p in range(3) for q in range(3) for (P, Q) in [(0, 1), (1, 1), (1, 0)]]   # D = 1, s = 7
PROPHET_CPS = [0.01, 0.05, 0.2, 0.5]


# ----------------------------------------------------------------------------- metrics
def mape(actual, pred): return float(np.mean(np.abs(actual - pred) / actual) * 100)
def rmse(actual, pred): return float(np.sqrt(np.mean((actual - pred) ** 2)))


# ----------------------------------------------------------------------------- models (all work on log(views) and return views)
def fit_arima_grid(y_log, steps):
    from statsmodels.tsa.arima.model import ARIMA
    best = None
    for order in ARIMA_GRID:
        try:
            m = ARIMA(y_log, order=order).fit()
        except Exception:
            continue
        if best is None or m.aic < best[0].aic: best = (m, order)
    m, order = best
    fc = m.get_forecast(steps); ci = fc.conf_int(alpha=0.05)
    return {"order": order, "aic": float(m.aic), "fc": np.exp(fc.predicted_mean.values), "lo": np.exp(ci.iloc[:, 0].values), "hi": np.exp(ci.iloc[:, 1].values), "model": m}


def fit_sarimax_grid(y_log, steps, exog_train=None, exog_future=None):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    best = None
    for order, sorder in SARIMA_GRID:
        try:
            m = SARIMAX(y_log, exog=exog_train, order=order, seasonal_order=sorder).fit(disp=False, maxiter=60)
        except Exception:
            continue
        if not np.isfinite(m.aic): continue
        if best is None or m.aic < best[0].aic: best = (m, order, sorder)
    m, order, sorder = best
    fc = m.get_forecast(steps, exog=exog_future); ci = fc.conf_int(alpha=0.05)
    return {"order": order, "seasonal_order": sorder, "aic": float(m.aic), "fc": np.exp(fc.predicted_mean.values), "lo": np.exp(ci.iloc[:, 0].values), "hi": np.exp(ci.iloc[:, 1].values), "model": m}


def fit_prophet(y_log, steps, exog_train=None, exog_future=None, cps=None):
    from prophet import Prophet

    def _fit(train_y, train_x, cp):
        d = pd.DataFrame({"ds": train_y.index, "y": train_y.values})
        if train_x is not None: d["exog"] = train_x.values
        m = Prophet(yearly_seasonality=False, weekly_seasonality=True, daily_seasonality=False, changepoint_prior_scale=cp, interval_width=0.95)
        if train_x is not None: m.add_regressor("exog")
        m.fit(d); return m

    def _predict(m, idx, x):
        f = pd.DataFrame({"ds": idx})
        if x is not None: f["exog"] = x.values
        return m.predict(f)

    if cps is None:                       # tune the changepoint flexibility on the last 30 days of the training window
        inner_tr, inner_te = y_log.iloc[:-H], y_log.iloc[-H:]
        scores = {}
        for cp in PROPHET_CPS:
            m = _fit(inner_tr, None if exog_train is None else exog_train.iloc[:-H], cp)
            p = _predict(m, inner_te.index, None if exog_train is None else exog_train.iloc[-H:])["yhat"].values
            scores[cp] = mape(np.exp(inner_te.values), np.exp(p))
        cps = min(scores, key=scores.get)
    m = _fit(y_log, exog_train, cps)
    idx = pd.date_range(y_log.index[-1] + pd.Timedelta(days=1), periods=steps, freq="D")
    f = _predict(m, idx, exog_future)
    return {"cps": cps, "fc": np.exp(f["yhat"].values), "lo": np.exp(f["yhat_lower"].values), "hi": np.exp(f["yhat_upper"].values), "model": m}


def seasonal_naive(y, steps):
    return np.tile(y.iloc[-7:].values, steps // 7 + 1)[:steps]


# ----------------------------------------------------------------------------- pipeline for one series
def run_pipeline(name, series, exog=None):
    """Walk-forward evaluation of every model on one series; returns scores, orders and the forecasts of the last fold."""
    out = {"name": name, "folds": [], "final": {}}
    y_log_all = np.log(series)
    for k, end in enumerate(FOLD_ENDS):
        tr, te = series.iloc[:end], series.iloc[end:end + H]
        y_log = np.log(tr)
        ex_tr = None if exog is None else exog.iloc[:end]; ex_te = None if exog is None else exog.iloc[end:end + H]
        res = {}
        res["Seasonal naive"] = {"fc": seasonal_naive(tr, H)}
        res["ARIMA"] = fit_arima_grid(y_log, H)
        res["SARIMA"] = fit_sarimax_grid(y_log, H)                                   # seasonal ARIMA without exogenous variable
        if exog is not None: res["SARIMAX"] = fit_sarimax_grid(y_log, H, ex_tr, ex_te)  # with the campaign flag
        res["Prophet"] = fit_prophet(y_log, H, ex_tr, ex_te)
        row = {"fold": k + 1, "train_end": tr.index[-1], "test_start": te.index[0], "test_end": te.index[-1], "scores": {}, "orders": {}}
        for mname, r in res.items():
            row["scores"][mname] = {"MAPE": mape(te.values, r["fc"]), "RMSE": rmse(te.values, r["fc"])}
            if "order" in r: row["orders"][mname] = (r["order"], r.get("seasonal_order"), r["aic"])
            if "cps" in r: row["orders"][mname] = ("cps=%s" % r["cps"], None, None)
        out["folds"].append(row)
        if k == len(FOLD_ENDS) - 1:
            out["final"] = {"train": tr.iloc[-60:], "test": te, "fc": {m: r["fc"] for m, r in res.items()}, "lo": {m: r.get("lo") for m, r in res.items()}, "hi": {m: r.get("hi") for m, r in res.items()}}
            # residual check and exogenous effect from the final-fold seasonal models
            from statsmodels.stats.diagnostic import acorr_ljungbox
            key = "SARIMAX" if exog is not None else "SARIMA"
            m = res[key]["model"]; resid = pd.Series(m.resid).iloc[10:]
            out["ljung_p"] = float(acorr_ljungbox(resid, lags=[14], return_df=True)["lb_pvalue"].iloc[0])
            out["resid_sd"] = float(resid.std())
            if exog is not None:
                out["exog_coef"] = float(m.params["Exog"]); out["exog_se"] = float(m.bse["Exog"]); out["exog_p"] = float(m.pvalues["Exog"])
    # forward forecast: refit on all data and forecast the next 30 days (no campaign assumed for English)
    last = series.index[-1]; fut_idx = pd.date_range(last + pd.Timedelta(days=1), periods=H, freq="D")
    ex_fut = None if exog is None else pd.Series(0, index=fut_idx, name="Exog")
    key = "SARIMAX" if exog is not None else "SARIMA"
    fw = fit_sarimax_grid(y_log_all, H, exog, ex_fut)
    out["forward"] = {"model": key, "order": fw["order"], "seasonal_order": fw["seasonal_order"], "idx": fut_idx, "fc": fw["fc"], "lo": fw["lo"], "hi": fw["hi"]}
    return out


def _job(args):
    name, series, exog = args
    t = time.time(); r = run_pipeline(name, series, exog); r["seconds"] = time.time() - t; print(f"{name}: {r['seconds']:.0f}s", flush=True); return r


if __name__ == "__main__":
    tot = pd.read_pickle("lang_total.pkl"); ex = pd.read_pickle("exog.pkl")["Exog"]
    jobs = [("English", tot["English"], ex)] + [(l, tot[l], None) for l in tot.columns if l != "English"]
    t0 = time.time()
    with Pool(2) as pool:
        results = pool.map(_job, jobs, chunksize=1)
    # English without the exogenous variable is reported through its "SARIMA" row, with it through "SARIMAX"
    res = {r["name"]: r for r in results}
    rows = []
    for l, r in res.items():
        for f in r["folds"]:
            for mname, sc in f["scores"].items():
                rows.append({"Series": l, "Fold": f["fold"], "Model": mname, "MAPE": sc["MAPE"], "RMSE": sc["RMSE"]})
    scores = pd.DataFrame(rows)
    pickle.dump({"results": res, "scores": scores, "H": H, "fold_ends": FOLD_ENDS}, open("forecast_results.pkl", "wb"))
    print("total", round(time.time() - t0), "s")
    pd.set_option("display.width", 200)
    print(scores.pivot_table(index="Series", columns="Model", values="MAPE", aggfunc="mean").round(2))
    print(scores[scores.Fold == 3].pivot_table(index="Series", columns="Model", values="MAPE").round(2))
    print({l: (r["ljung_p"], r.get("exog_coef"), r.get("exog_p")) for l, r in res.items()})
