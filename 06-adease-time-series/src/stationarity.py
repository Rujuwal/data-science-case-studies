"""Part 2: stationarity tests, transformations, decomposition, ACF/PACF."""
import pickle, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf
from statsmodels.tsa.seasonal import STL, seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", font_scale=0.9)
BLUE, RED, GREY, GREEN, ORANGE = "#2f5d8c", "#c0392b", "#8a99a8", "#2e8b57", "#e08e2b"
tot = pd.read_pickle("lang_total.pkl"); order = list(tot.columns)
S = {}


def adf_p(x):
    x = pd.Series(x).dropna()
    r = adfuller(x, autolag="AIC"); return r[1], r[0], r[2]


def kpss_p(x):
    x = pd.Series(x).dropna()
    r = kpss(x, regression="c", nlags="auto"); return r[1]          # p-value is clipped to [0.01, 0.10] by statsmodels


def verdict(a, k):
    """stationary only if ADF rejects the unit root (p < 0.05) and KPSS does not reject stationarity (p > 0.05)"""
    if a < 0.05 and k > 0.05: return "stationary"
    if a >= 0.05 and k <= 0.05: return "non-stationary"
    return "disagree"


TF = {
    "Level": lambda s: s,
    "Log": np.log,
    "Log, minus 28-day rolling mean": lambda s: np.log(s) - np.log(s).rolling(28).mean(),
    "Log, first difference (d = 1)": lambda s: np.log(s).diff(),
    "Log, seasonal difference (lag 7)": lambda s: np.log(s).diff(7),
    "Log, d = 1 and lag-7 difference": lambda s: np.log(s).diff().diff(7),
    "Level, first difference": lambda s: s.diff(),
}
# ---------------------------------------------------------------- English: all transformations
rows = []
for name, f in TF.items():
    x = f(tot["English"]).dropna(); a, st, nl = adf_p(x); k = kpss_p(x)
    rows.append({"Transformation": name, "n": len(x), "ADF statistic": st, "ADF p": a, "KPSS p": k, "Verdict": verdict(a, k)})
S["en_transforms"] = pd.DataFrame(rows)

# ---------------------------------------------------------------- all series: log level, d = 1, d = 1 + lag 7
allrows = []; dsel = {}
for l in order:
    y = np.log(tot[l]); r = {"Series": l}
    for key, x in [("level", y), ("d1", y.diff().dropna()), ("d1s7", y.diff().diff(7).dropna())]:
        a, _, _ = adf_p(x); k = kpss_p(x); r[f"ADF p ({key})"] = a; r[f"KPSS p ({key})"] = k; r[f"V ({key})"] = verdict(a, k)
    allrows.append(r)
    if r["V (level)"] == "stationary": dsel[l] = 0
    elif r["V (d1)"] == "stationary": dsel[l] = 1
    else: dsel[l] = 1 if r["ADF p (d1)"] < 0.05 else 2
S["all_tests"] = pd.DataFrame(allrows); S["d_tests"] = dsel; S["d_selected"] = {l: 1 for l in order}   # d = 1 is used for every series (Spanish is borderline at d = 0)
# seasonal difference needed? strength of weekly seasonality from STL
# ---------------------------------------------------------------- decomposition
dec = {}
strengths = []
for l in order:
    y = np.log(tot[l]); res = STL(y, period=7, robust=True).fit(); dec[l] = res
    R_, T_, Se_ = res.resid, res.trend, res.seasonal
    Ft = max(0, 1 - R_.var() / (T_ + R_).var()); Fs = max(0, 1 - R_.var() / (Se_ + R_).var())
    wk = Se_.groupby(Se_.index.dayofweek).mean(); strengths.append({"Series": l, "Trend strength": Ft, "Weekly seasonality strength": Fs, "Weekly swing (peak vs trough, %)": (np.exp(wk.max() - wk.min()) - 1) * 100,
                                                          "Residual SD (log)": R_.std()})
S["strength"] = pd.DataFrame(strengths)
en_add = seasonal_decompose(tot["English"], model="additive", period=7)
en_mul = seasonal_decompose(tot["English"], model="multiplicative", period=7)
S["en_resid_add_sd_ratio"] = float(en_add.resid.dropna().std() / tot["English"].mean()); S["en_resid_mul_sd"] = float(en_mul.resid.dropna().std())
S["en_season_idx"] = pd.Series(en_mul.seasonal.iloc[:7].values, index=tot.index[:7].day_name())
S["en_trend_start_end"] = (float(dec["English"].trend.iloc[:30].mean()), float(dec["English"].trend.iloc[-30:].mean()))

fig, ax = plt.subplots(4, 1, figsize=(11, 7.4), sharex=True)
r = dec["English"]; obs = np.log(tot["English"])
ax[0].plot(obs.index, obs, color=BLUE, lw=0.9); ax[0].set_ylabel("log views"); ax[0].set_title("STL decomposition of English log views (period 7)")
ax[1].plot(r.trend.index, r.trend, color=GREEN); ax[1].set_ylabel("trend")
ax[2].plot(r.seasonal.index, r.seasonal, color=ORANGE, lw=0.8); ax[2].set_ylabel("weekly seasonal")
ax[3].plot(r.resid.index, r.resid, color=RED, lw=0.8); ax[3].axhline(0, color="k", lw=0.5); ax[3].set_ylabel("residual")
plt.tight_layout(); plt.savefig("figs/decomp_en.png", dpi=170); plt.close()

fig, ax = plt.subplots(2, 4, figsize=(11.5, 4.4), sharex=True)
for a, l in zip(ax.ravel(), order):
    t_ = dec[l].trend; a.plot(t_.index, np.exp(t_) / np.exp(t_.iloc[:30].mean()), color=BLUE); a.set_title(l, fontsize=9); a.tick_params(labelsize=7)
plt.suptitle("Trend component by series (first 30 days = 1)", y=1.0, fontsize=10); plt.tight_layout(); plt.savefig("figs/decomp_trends.png", dpi=170); plt.close()

# ---------------------------------------------------------------- transformation plots for English
fig, ax = plt.subplots(2, 3, figsize=(11.5, 4.8), sharex=True)
y = tot["English"]
panels = [("Level (millions)", y / 1e6), ("Log", np.log(y)), ("Log, d = 1", np.log(y).diff()), ("Log, lag-7 difference", np.log(y).diff(7)),
          ("Log, d = 1 and lag 7", np.log(y).diff().diff(7)), ("Log minus 28-day rolling mean", np.log(y) - np.log(y).rolling(28).mean())]
for a, (t, x) in zip(ax.ravel(), panels):
    a.plot(x.index, x, color=BLUE, lw=0.8); a.set_title(t, fontsize=9); a.tick_params(labelsize=7)
plt.tight_layout(); plt.savefig("figs/transforms_en.png", dpi=170); plt.close()

# ---------------------------------------------------------------- ACF / PACF for English
LAGS = 28
fig, ax = plt.subplots(3, 2, figsize=(11.5, 6.6))
for i, (t, x) in enumerate([("log level", np.log(y)), ("log, d = 1", np.log(y).diff().dropna()), ("log, d = 1 and lag-7 difference", np.log(y).diff().diff(7).dropna())]):
    plot_acf(x, lags=LAGS, ax=ax[i, 0], color=BLUE, vlines_kwargs={"colors": BLUE}); ax[i, 0].set_title(f"ACF: {t}", fontsize=9)
    plot_pacf(x, lags=LAGS, ax=ax[i, 1], method="ywm", color=BLUE, vlines_kwargs={"colors": BLUE}); ax[i, 1].set_title(f"PACF: {t}", fontsize=9)
plt.tight_layout(); plt.savefig("figs/acf_pacf_en.png", dpi=170); plt.close()

# significant lags for all series (d = 1 and lag-7 difference)
sig = []
for l in order:
    x = np.log(tot[l]).diff().diff(7).dropna(); n = len(x); ci = 1.96 / np.sqrt(n)
    a_ = acf(x, nlags=14, fft=True); p_ = pacf(x, nlags=14, method="ywm")
    sig.append({"Series": l, "ACF significant lags": ", ".join(str(i) for i in range(1, 15) if abs(a_[i]) > ci) or "none",
                "PACF significant lags": ", ".join(str(i) for i in range(1, 15) if abs(p_[i]) > ci) or "none"})
S["sig_lags"] = pd.DataFrame(sig)
fig, ax = plt.subplots(2, 4, figsize=(11.5, 4.2), sharey=True)
for a, l in zip(ax.ravel(), order):
    x = np.log(tot[l]).diff().diff(7).dropna(); plot_acf(x, lags=21, ax=a, color=BLUE, vlines_kwargs={"colors": BLUE}); a.set_title(l, fontsize=9); a.tick_params(labelsize=7)
plt.suptitle("ACF of the log series after d = 1 and a lag-7 difference", y=1.0, fontsize=10); plt.tight_layout(); plt.savefig("figs/acf_all.png", dpi=170); plt.close()

# variance stabilisation: relative variation level against log
S["cv_level"] = {l: float(tot[l].diff().std() / tot[l].mean() * 100) for l in order}
pickle.dump(S, open("stationarity_results.pkl", "wb"))
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print(S["en_transforms"].round(4)); print(S["all_tests"].round(3).T); print(S["d_selected"]); print(S["strength"].round(3)); print(S["sig_lags"]); print(S["en_season_idx"].round(3)); print(S["en_trend_start_end"])
