"""Forecast figures for the AdEase report."""
import pickle
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
sns.set_theme(style="whitegrid", font_scale=0.85)
F = pickle.load(open("forecast_results.pkl", "rb")); RES, SC = F["results"], F["scores"]
tot = pd.read_pickle("lang_total.pkl")
COL = {"Seasonal naive": "#8a99a8", "ARIMA": "#e08e2b", "SARIMA": "#2f5d8c", "SARIMAX": "#2e8b57", "Prophet": "#c0392b"}
langs = list(RES.keys())

# 1. English holdout, all models
r = RES["English"]["final"]
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.plot(r["train"].index, r["train"].values / 1e6, color="#444", lw=1.2, label="Training (last 60 days)")
ax.plot(r["test"].index, r["test"].values / 1e6, color="black", lw=2, label="Actual")
for m, v in r["fc"].items():
    ax.plot(r["test"].index, np.asarray(v) / 1e6, color=COL[m], lw=1.3, ls="--" if m == "Seasonal naive" else "-", label=f"{m}  (MAPE {SC[(SC.Series=='English')&(SC.Fold==3)&(SC.Model==m)].MAPE.iloc[0]:.1f}%)")
if "SARIMAX" in r["lo"]:
    ax.fill_between(r["test"].index, np.asarray(r["lo"]["SARIMAX"]) / 1e6, np.asarray(r["hi"]["SARIMAX"]) / 1e6, color=COL["SARIMAX"], alpha=0.12, label="SARIMAX 95% interval")
ax.set_ylabel("English views per day (millions)"); ax.set_title("English: 30-day holdout, 2-31 Dec 2016 (models fitted on data to 1 Dec)"); ax.legend(fontsize=7, ncol=2, loc="upper left")
plt.tight_layout(); plt.savefig("figs/holdout_english.png", dpi=170); plt.close()

# 2. holdout small multiples: actual, SARIMA, Prophet
fig, axes = plt.subplots(2, 4, figsize=(12, 5.2))
for ax, l in zip(axes.ravel(), langs):
    r = RES[l]["final"]; s = lambda x: np.asarray(x) / 1e6
    ax.plot(r["test"].index, s(r["test"]), color="black", lw=1.8, label="Actual")
    for m in ["SARIMAX", "SARIMA", "Prophet"]:
        if m in r["fc"]:
            ax.plot(r["test"].index, s(r["fc"][m]), color=COL[m], lw=1.1, label=m)
    ax.set_title(l, fontsize=9); ax.tick_params(axis="x", labelsize=6.5, rotation=45); ax.tick_params(axis="y", labelsize=7)
axes[0, 0].legend(fontsize=6.5); fig.supylabel("views per day (millions)", fontsize=8)
plt.tight_layout(); plt.savefig("figs/holdout_all.png", dpi=170); plt.close()

# 3. forward 30-day forecasts
fig, axes = plt.subplots(2, 4, figsize=(12, 5.2))
for ax, l in zip(axes.ravel(), langs):
    f = RES[l]["forward"]; h = tot[l].iloc[-90:] / 1e6
    ax.plot(h.index, h.values, color="#444", lw=1)
    ax.plot(f["idx"], np.asarray(f["fc"]) / 1e6, color=COL["SARIMA"], lw=1.4)
    ax.fill_between(f["idx"], np.asarray(f["lo"]) / 1e6, np.asarray(f["hi"]) / 1e6, color=COL["SARIMA"], alpha=0.2)
    ax.set_title(f"{l}  {f['model']}", fontsize=8.5); ax.tick_params(axis="x", labelsize=6.5, rotation=45); ax.tick_params(axis="y", labelsize=7)
fig.supylabel("views per day (millions)", fontsize=8)
plt.tight_layout(); plt.savefig("figs/forward.png", dpi=170); plt.close()

# 4. MAPE heatmap (mean of 3 folds)
mm = SC.groupby(["Series", "Model"]).MAPE.mean().unstack()[["Seasonal naive", "ARIMA", "SARIMA", "SARIMAX", "Prophet"]].loc[langs]
fig, ax = plt.subplots(figsize=(7.5, 3.6))
sns.heatmap(mm, annot=True, fmt=".1f", cmap="RdYlGn_r", vmin=3, vmax=22, cbar_kws={"label": "mean MAPE (%)"}, ax=ax, linewidths=.5, annot_kws={"fontsize": 8})
ax.set_title("Mean MAPE over three 30-day test windows (lower is better)"); ax.set_ylabel(""); ax.set_xlabel("")
plt.tight_layout(); plt.savefig("figs/mape_heatmap.png", dpi=170); plt.close()
print(mm.round(2)); print(RES["English"]["final"]["test"].head(3)); print(RES["English"]["final"]["fc"].keys(), RES["English"]["final"]["lo"].keys())
