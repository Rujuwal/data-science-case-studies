"""Part 1: load, parse page names, null analysis, EDA, language-level series."""
import pickle, re, warnings, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", font_scale=0.9)
BLUE, RED, GREY, GREEN, ORANGE, PURPLE, TEAL, PINK = "#2f5d8c", "#c0392b", "#8a99a8", "#2e8b57", "#e08e2b", "#7d5ba6", "#17a2b8", "#e377c2"
os.makedirs("figs", exist_ok=True)
R = {}

raw = pd.read_csv("train_1.csv")
dates = pd.to_datetime(raw.columns[1:])
R["shape"] = raw.shape; R["date_range"] = (dates.min(), dates.max()); R["n_days"] = len(dates)
R["mem_mb"] = float(raw.memory_usage(deep=True).sum() / 1e6)
R["dtypes"] = raw.dtypes.astype(str).value_counts().to_dict()
R["dup_pages"] = int(raw["Page"].duplicated().sum())
import os
exog = pd.read_csv("Exog_Campaign_eng" if os.path.exists("Exog_Campaign_eng") else "Exog_Campaign_eng.raw")   # Scaler ships it without an extension
R["exog_len"] = len(exog); R["exog_days"] = int(exog["Exog"].sum()); R["exog_values"] = sorted(exog["Exog"].unique().tolist())
exog.index = dates
R["exog_dates"] = [d.strftime("%d %b %Y") for d in exog.index[exog["Exog"] == 1]]
exog.to_pickle("exog.pkl")

# ------------------------------------------------------------------ parse page name
# SPECIFIC NAME _ LANGUAGE.wikipedia.org _ ACCESS TYPE _ ACCESS ORIGIN ; the title itself can contain '_' so split from the right
parts = raw["Page"].str.rsplit("_", n=3, expand=True)
parts.columns = ["Title", "Domain", "Access", "Agent"]
R["parse_ok"] = int(parts.notna().all(axis=1).sum())
parts["Language"] = parts["Domain"].str.extract(r"^([a-z]{2})\.wikipedia\.org$")[0]
R["non_wikipedia_domains"] = parts.loc[parts["Language"].isna(), "Domain"].value_counts().to_dict()
parts["Language"] = parts["Language"].fillna("media")        # commons.wikimedia.org and www.mediawiki.org have no language
NAMES = {"en": "English", "ja": "Japanese", "de": "German", "fr": "French", "zh": "Chinese", "ru": "Russian", "es": "Spanish", "media": "Media / other"}
parts["LanguageName"] = parts["Language"].map(NAMES)
R["access_values"] = parts["Access"].value_counts().to_dict(); R["agent_values"] = parts["Agent"].value_counts().to_dict()
R["pages_by_lang"] = parts["LanguageName"].value_counts()
R["pages_by_access"] = parts["Access"].value_counts(); R["pages_by_agent"] = parts["Agent"].value_counts()
R["example_pages"] = raw["Page"].sample(4, random_state=3).tolist()
R["title_with_underscore"] = int(parts["Title"].str.contains("_").sum())
R["unique_titles"] = int(parts["Title"].nunique())
R["lang_access_agent"] = parts.groupby(["LanguageName", "Access", "Agent"]).size().unstack([1, 2]).fillna(0).astype(int)

V = raw.iloc[:, 1:].to_numpy(dtype=np.float32)
del raw
isn = np.isnan(V)
# ------------------------------------------------------------------ null analysis
n_null_cells = int(isn.sum()); R["null_cells"] = n_null_cells; R["null_pct"] = n_null_cells / V.size * 100
rows_null = isn.any(1); R["pages_with_null"] = int(rows_null.sum()); R["pages_all_null"] = int(isn.all(1).sum())
first_valid = np.where(isn.all(1), V.shape[1], (~isn).argmax(1)); last_valid = np.where(isn.all(1), -1, V.shape[1] - 1 - (~isn)[:, ::-1].argmax(1))
lead = first_valid; trail = V.shape[1] - 1 - last_valid
inner = np.zeros(len(V), int)
for_idx = np.where(rows_null & ~isn.all(1))[0]
for i in for_idx:
    inner[i] = int(isn[i, first_valid[i]:last_valid[i] + 1].sum())
cat = np.full(len(V), "No missing", dtype=object)
cat[rows_null & (lead > 0) & (trail == 0) & (inner == 0)] = "Leading only (page starts late)"
cat[rows_null & (lead == 0) & (trail > 0) & (inner == 0)] = "Trailing only (page stops)"
cat[rows_null & (lead > 0) & (trail > 0) & (inner == 0)] = "Leading and trailing"
cat[rows_null & (inner > 0)] = "Gaps inside the series"
cat[isn.all(1)] = "All missing"
R["null_pattern"] = pd.Series(cat).value_counts()
R["null_by_lang"] = pd.DataFrame({"pages": parts.groupby("LanguageName").size(), "with_null": pd.Series(rows_null).groupby(parts["LanguageName"].values).sum()}).assign(pct=lambda d: d["with_null"] / d["pages"] * 100)
R["null_by_access"] = pd.Series(rows_null).groupby(parts["Access"].values).mean() * 100
R["null_by_agent"] = pd.Series(rows_null).groupby(parts["Agent"].values).mean() * 100
null_by_day = isn.sum(0)
R["null_first_day"] = int(null_by_day[0]); R["null_last_day"] = int(null_by_day[-1])
R["null_share_by_day"] = pd.Series(null_by_day / len(V) * 100, index=dates)
# mean views of pages with missing against complete pages
mean_views = np.nanmean(np.where(isn.all(1)[:, None], np.nan, V), axis=1)
R["mean_views_missing"] = float(np.nanmedian(mean_views[rows_null])); R["mean_views_complete"] = float(np.nanmedian(mean_views[~rows_null]))
R["zero_cells"] = int((V == 0).sum()); R["zero_pct"] = float((V == 0).sum() / V.size * 100)
# are missing values leading mostly because the page did not yet exist? compare views just after the first valid day
R["lead_gt0_pages"] = int(((lead > 0) & ~isn.all(1)).sum()); R["lead_median_days"] = float(np.median(lead[(lead > 0) & ~isn.all(1)]))
R["trail_gt0_pages"] = int(((trail > 0) & ~isn.all(1)).sum())

# ------------------------------------------------------------------ language-level series (sum over pages; NaN = no recorded views -> 0)
Vz = np.nan_to_num(V, nan=0.0)
lang = parts["LanguageName"].values
order = ["English", "Japanese", "German", "French", "Chinese", "Russian", "Spanish", "Media / other"]
tot = pd.DataFrame({l: Vz[lang == l].sum(0, dtype=np.float64) for l in order}, index=dates)
cnt_active = pd.DataFrame({l: (~isn[lang == l]).sum(0) for l in order}, index=dates)
avg_page = tot / cnt_active.replace(0, np.nan)
tot.to_pickle("lang_total.pkl"); avg_page.to_pickle("lang_avg_per_page.pkl"); cnt_active.to_pickle("lang_active_pages.pkl")
R["lang_total_sum"] = tot.sum(); R["lang_share"] = tot.sum() / tot.sum().sum() * 100
R["lang_mean_daily"] = tot.mean(); R["lang_avg_page_mean"] = avg_page.mean()
R["total_views"] = float(tot.sum().sum())
R["lang_cv"] = (tot.std() / tot.mean() * 100)
R["lang_growth"] = (tot.iloc[-60:].mean() / tot.iloc[:60].mean() - 1) * 100
R["tot_overall"] = tot.sum(1)

# access / agent splits of views
tv = Vz.sum(1, dtype=np.float64)
dfp = parts.assign(total=tv, mean_daily=mean_views)
R["views_by_access"] = dfp.groupby("Access")["total"].sum() / tv.sum() * 100
R["views_by_agent"] = dfp.groupby("Agent")["total"].sum() / tv.sum() * 100
R["views_lang_agent"] = (dfp.groupby(["LanguageName", "Agent"])["total"].sum().unstack() .pipe(lambda d: d.div(d.sum(1), axis=0)) * 100)
R["views_lang_access"] = (dfp.groupby(["LanguageName", "Access"])["total"].sum().unstack().pipe(lambda d: d.div(d.sum(1), axis=0)) * 100)
top = dfp.assign(Page=parts["Title"] + " (" + parts["Language"] + ")").sort_values("total", ascending=False)
R["top_pages"] = top.groupby("Page")["total"].sum().sort_values(ascending=False).head(10) if False else dfp.assign(Page=parts["Title"] + " (" + parts["Language"] + ")").groupby("Page")["total"].sum().sort_values(ascending=False).head(10)
R["top10_share"] = float(R["top_pages"].sum() / tv.sum() * 100)
srt = np.sort(tv)[::-1]; R["top1pct_share"] = float(srt[: len(srt) // 100].sum() / tv.sum() * 100); R["median_page_mean"] = float(np.nanmedian(mean_views)); R["mean_page_mean"] = float(np.nanmean(mean_views))

# weekday pattern (ratio to weekly mean) and spikes per language
dow = tot.groupby(tot.index.dayofweek).mean()
R["dow_index"] = (dow / dow.mean()).round(3)
R["dow_names"] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
R["lang_peaks"] = {l: tot[l].nlargest(3) for l in order}
z = (tot - tot.rolling(28, center=True, min_periods=7).median()) / tot.rolling(28, center=True, min_periods=7).median()
R["lang_peak_dev"] = {l: z[l].nlargest(2) for l in order}
R["month_mean"] = tot.groupby(tot.index.to_period("M")).mean()
# English with and without campaign days
en = tot["English"]; R["en_campaign_mean"] = float(en[exog["Exog"] == 1].mean()); R["en_noncampaign_mean"] = float(en[exog["Exog"] == 0].mean())
R["en_campaign_ratio_local"] = float((en[exog["Exog"] == 1] / en.rolling(15, center=True, min_periods=5).median()[exog["Exog"] == 1]).mean())
R["en_campaign_ratio_local_non"] = float((en[exog["Exog"] == 0] / en.rolling(15, center=True, min_periods=5).median()[exog["Exog"] == 0]).mean())
R["exog_by_month"] = exog["Exog"].groupby(exog.index.to_period("M")).sum()
R["exog_dow"] = exog["Exog"].groupby(exog.index.dayofweek).sum()
R["lang_names"] = order
R["pages_by_lang_n"] = parts["LanguageName"].value_counts().reindex(order)
pickle.dump(parts[["Title", "Language", "LanguageName", "Access", "Agent"]], open("parts.pkl", "wb"))

# ------------------------------------------------------------------ figures
PAL = dict(zip(order, [BLUE, RED, GREEN, ORANGE, PURPLE, TEAL, PINK, GREY]))
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.3))
pl = R["pages_by_lang_n"]; ax[0].barh(pl.index[::-1], pl.values[::-1] / 1e3, color=[PAL[i] for i in pl.index[::-1]]); ax[0].set_title("Pages per language (thousands)")
ls_ = R["lang_share"]; ax[1].barh(ls_.index[::-1], ls_.values[::-1], color=[PAL[i] for i in ls_.index[::-1]]); ax[1].set_title("Share of all page views (%)"); ax[1].set_yticklabels([])
ap = R["lang_avg_page_mean"]; ax[2].barh(ap.index[::-1], ap.values[::-1], color=[PAL[i] for i in ap.index[::-1]]); ax[2].set_title("Average daily views per page"); ax[2].set_yticklabels([])
plt.tight_layout(); plt.savefig("figs/lang_overview.png", dpi=170); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.2))
pa = R["pages_by_access"]; ax[0].bar(pa.index, pa.values / 1e3, color=BLUE); ax[0].set_title("Pages by access type (thousands)"); ax[0].tick_params(axis="x", labelsize=8)
pg = R["pages_by_agent"]; ax[1].bar(pg.index, pg.values / 1e3, color=ORANGE); ax[1].set_title("Pages by access origin (thousands)")
nl = R["null_pattern"].drop("No missing"); ax[2].barh(nl.index[::-1], nl.values[::-1] / 1e3, color=RED); ax[2].set_title("Pages with missing values, by pattern (thousands)"); ax[2].tick_params(axis="y", labelsize=7.5)
plt.tight_layout(); plt.savefig("figs/page_parts.png", dpi=170); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
R["null_share_by_day"].plot(ax=ax[0], color=RED); ax[0].set_title("Share of pages with no value, by day (%)"); ax[0].set_xlabel("")
nb = R["null_by_lang"]["pct"]; ax[1].bar(nb.index, nb.values, color=[PAL[i] for i in nb.index]); ax[1].set_title("Pages with any missing value, by language (%)"); ax[1].tick_params(axis="x", labelrotation=35, labelsize=8)
plt.tight_layout(); plt.savefig("figs/nulls.png", dpi=170); plt.close()

fig, ax = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True)
for l in order[:7]: ax[0].plot(tot.index, tot[l] / 1e6, color=PAL[l], lw=1, label=l)
ax[0].set_ylabel("views per day (millions)"); ax[0].set_title("Daily page views by language (sum over pages)"); ax[0].legend(ncol=4, fontsize=7.5, loc="upper left")
idx = tot / tot.iloc[:30].mean()
for l in order[:7]: ax[1].plot(idx.index, idx[l].rolling(7, min_periods=1).mean(), color=PAL[l], lw=1.1)
ax[1].set_ylabel("index (first 30 days = 1)"); ax[1].set_title("Growth relative to the start (7-day average)")
plt.tight_layout(); plt.savefig("figs/lang_series.png", dpi=170); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.3))
di = R["dow_index"]
for l in order[:7]: ax[0].plot(R["dow_names"], di[l].values, marker="o", ms=3, color=PAL[l], label=l)
ax[0].set_title("Weekday pattern (1 = weekly average)"); ax[0].legend(fontsize=6.5, ncol=2)
la = R["views_lang_agent"]; ax[1].bar(la.index, la["spider"], color=RED); ax[1].set_title("Share of views from spiders (%)"); ax[1].tick_params(axis="x", labelrotation=40, labelsize=7.5)
lm = R["views_lang_access"]; bot = np.zeros(len(lm))
for c, col in zip(lm.columns, [BLUE, ORANGE, GREEN]):
    ax[2].bar(lm.index, lm[c], bottom=bot, color=col, label=c); bot += lm[c].values
ax[2].set_title("Views by access type (%)"); ax[2].tick_params(axis="x", labelrotation=40, labelsize=7.5); ax[2].legend(fontsize=6.5)
plt.tight_layout(); plt.savefig("figs/patterns.png", dpi=170); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
ax[0].plot(en.index, en / 1e6, color=BLUE, lw=1); ax[0].scatter(en.index[exog["Exog"] == 1], en[exog["Exog"] == 1] / 1e6, color=RED, s=14, zorder=5, label="campaign / event day")
ax[0].set_title("English: daily views (millions) and campaign days"); ax[0].legend(fontsize=7.5)
ax[1].hist(np.log10(np.clip(mean_views[~np.isnan(mean_views)], 0.1, None)), bins=50, color=BLUE); ax[1].set_title("Average daily views per page (log10)"); ax[1].set_xlabel("log10(average daily views)")
plt.tight_layout(); plt.savefig("figs/english_exog.png", dpi=170); plt.close()

pickle.dump(R, open("prep_results.pkl", "wb"))
print(R["shape"], R["date_range"], R["null_cells"], round(R["null_pct"], 2), R["pages_with_null"], R["pages_all_null"])
print(R["null_pattern"]); print(R["pages_by_lang"]); print(R["lang_share"].round(1)); print(R["non_wikipedia_domains"], R["exog_days"], R["exog_dates"][:10])
print(R["dow_index"].round(2)); print(R["views_lang_agent"].round(1)); print(R["top_pages"]); print(R["top10_share"], R["top1pct_share"])
print(R["lang_peak_dev"]["English"], R["lang_growth"].round(1)); print(R["en_campaign_ratio_local"], R["en_campaign_ratio_local_non"], R["lead_median_days"], R["mean_views_missing"], R["mean_views_complete"])
