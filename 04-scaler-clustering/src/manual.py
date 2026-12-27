"""Part 2: manual clustering - group statistics, Designation / Class / Tier flags, Top-N questions."""
import pickle, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", font_scale=0.9)
BLUE, RED, GREY, GREEN, ORANGE = "#2f5d8c", "#c0392b", "#8a99a8", "#2e8b57", "#e08e2b"
MIN_N = 3
M = {}

df = pd.read_pickle("clean.pkl")
n0 = len(df)
M["n_rows"] = n0

def summary(keys, data):
    g = data.groupby(keys)["ctc"]
    t = g.agg(count="size", mean="mean", std="std", min="min", median="median", max="max")
    t["q1"] = g.quantile(.25); t["q3"] = g.quantile(.75)
    return t[["count", "mean", "std", "min", "q1", "median", "q3", "max"]].reset_index()

LEVELS = {
    "Tier": (["company"], "Company", False),
    "Class": (["company", "job"], "Company + Job position", True),
    "Designation": (["company", "job", "yoe"], "Company + Job position + Experience", True),
}
M["levels"] = {}
for flag, (keys, label, need_job) in LEVELS.items():
    data = df[df["job_known"]] if need_job else df
    st = summary(keys, data)
    M["levels"][flag] = {"label": label, "groups": len(st), "groups_ok": int((st["count"] >= MIN_N).sum()),
                         "median_group_size": float(st["count"].median())}
    st = st.rename(columns={c: f"{flag}_{c}" for c in ["count", "mean", "std", "min", "q1", "median", "q3", "max"]})
    before = len(df)
    df = df.merge(st[keys + [f"{flag}_count", f"{flag}_mean", f"{flag}_q1", f"{flag}_median", f"{flag}_q3"]], on=keys, how="left")
    assert len(df) == before, "merge changed the number of rows"
    ok = df[f"{flag}_count"] >= MIN_N
    f = np.where(df["ctc"] > df[f"{flag}_q3"], 1, np.where(df["ctc"] > df[f"{flag}_median"], 2, 3)).astype(float)
    f[~ok.fillna(False).values] = np.nan
    df[flag] = f
    df[f"{flag}_above_mean"] = np.where(ok, (df["ctc"] > df[f"{flag}_mean"]).astype(float), np.nan)
    M["levels"][flag]["flagged_rows"] = int(ok.sum())
    M["levels"][flag]["coverage"] = float(ok.mean())
    M["levels"][flag]["counts"] = df[flag].value_counts().sort_index().to_dict()
    M["levels"][flag]["above_mean_share"] = float(df.loc[ok, f"{flag}_above_mean"].mean())
    M["levels"][flag]["summary_rows"] = len(st)
M["merge_rows_ok"] = len(df) == n0

# 5-point style summary tables (shown for the largest groups)
top_co = df.groupby("company").size().sort_values(ascending=False).head(5).index
co_tab = summary(["company"], df).set_index("company").loc[top_co].reset_index()
M["co_tab"] = co_tab
c1 = top_co[0]
cj = summary(["company", "job"], df[df["job_known"]])
M["cj_tab"] = cj[cj["company"] == c1].sort_values("count", ascending=False).head(6)
cjy = summary(["company", "job", "yoe"], df[df["job_known"]])
M["cjy_tab"] = cjy[(cjy["company"] == c1) & (cjy["job"] == "backend engineer")].sort_values("yoe").head(6)
M["c1"] = c1
M["overall_stats"] = df["ctc"].describe(percentiles=[.25, .5, .75]).to_dict()

# ---------------------------------------------------------------- flag distributions
fig, ax = plt.subplots(1, 3, figsize=(10.5, 2.9), sharey=True)
for a, flag in zip(ax, ["Designation", "Class", "Tier"]):
    c = df[flag].value_counts(normalize=True).sort_index() * 100
    a.bar(c.index.astype(int).astype(str), c.values, color=[GREEN, BLUE, RED])
    a.set_title(f"{flag}  (coverage {M['levels'][flag]['coverage']*100:.0f}% of rows)")
    for i, v in enumerate(c.values): a.text(i, v + 1, f"{v:.0f}%", ha="center", fontsize=8)
    a.set_xlabel("flag value")
ax[0].set_ylabel("% of flagged rows")
plt.tight_layout(); plt.savefig("figs/flags.png", dpi=170); plt.close()

# Tier by family and by experience band
df["yoe_band"] = pd.cut(df["yoe"], [-1, 1, 3, 5, 8, 12, 60], labels=["0-1", "2-3", "4-5", "6-8", "9-12", "13+"])
t = df[df["Tier"].notna()]
ct_f = pd.crosstab(t["family"], t["Tier"], normalize="index") * 100
ct_y = pd.crosstab(t["yoe_band"], t["Tier"], normalize="index") * 100
M["tier_by_family"] = ct_f.round(1)
M["tier_by_yoe"] = ct_y.round(1)
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.2))
cf = ct_f.loc[ct_f[1].sort_values().index].rename(columns={1.0: "Tier 1", 2.0: "Tier 2", 3.0: "Tier 3"})
cf.plot.barh(stacked=True, color=[GREEN, BLUE, RED], ax=ax[0], width=.75, legend=False)
ax[0].set_title("Company Tier by role family (% of learners)"); ax[0].set_ylabel(""); ax[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(.5, -0.12), ncol=3, frameon=False)
ct_y.plot.bar(stacked=True, color=[GREEN, BLUE, RED], ax=ax[1], width=.8, legend=False)
ax[1].set_title("Company Tier by years of experience (%)"); ax[1].set_xlabel("years of experience"); ax[1].tick_params(axis="x", rotation=0)
plt.tight_layout(); plt.savefig("figs/tier_mix.png", dpi=170); plt.close()

# ---------------------------------------------------------------- Top-N questions
def lk(x): return f"{x / 1e5:.1f}"
def ranked(d, peer, asc=False, n=10):
    d = d.assign(_r=d["ctc"] / d[peer])
    return d.sort_values(["ctc", "_r"], ascending=[asc, asc]).drop_duplicates("email_hash").head(n)

def person_table(d, n=10, asc=False):
    d = ranked(d, "Tier_median", asc, n)
    return pd.DataFrame({"Company": d["company"].str[:22], "Job position": d["job"], "Exp (yrs)": d["yoe"],
                         "CTC (lakh)": d["ctc"].map(lk), "Peer median (lakh)": d["Tier_median"].map(lk)})

M["q_tier1_top"] = person_table(df[df["Tier"] == 1])
M["q_tier3_bottom"] = person_table(df[df["Tier"] == 3], asc=True)

ds = df[(df["job"] == "data scientist") & df["Class"].notna()]
ds_cos = ds.groupby("company").size().sort_values(ascending=False).head(3).index.tolist()
M["ds_cos"] = ds_cos
M["ds_counts"] = ds.groupby("company").size().loc[ds_cos].to_dict()
M["q_ds_top"], M["q_ds_bottom"] = {}, {}
for c in ds_cos:
    d = ds[ds["company"] == c]
    top = ranked(d[d["Class"] == 1], "Class_median")
    bot = ranked(d[d["Class"] == 3], "Class_median", asc=True)
    f = lambda x: pd.DataFrame({"Exp (yrs)": x["yoe"].values, "CTC (lakh)": x["ctc"].map(lk).values,
                                "Class median (lakh)": x["Class_median"].map(lk).values})
    M["q_ds_top"][c] = f(top); M["q_ds_bottom"][c] = f(bot)
M["ds_class_counts"] = ds["Class"].value_counts().sort_index().to_dict()

# 5/6/7 years, backend engineers, Tier 1, in the 3 largest companies
q5 = df[(df["job"] == "backend engineer") & (df["yoe"].between(5, 7)) & (df["Tier"] == 1)]
M["q5"] = {}
for c in top_co[:3]:
    d = ranked(q5[q5["company"] == c], "Tier_median")
    M["q5"][c] = pd.DataFrame({"Exp (yrs)": d["yoe"].values, "CTC (lakh)": d["ctc"].map(lk).values,
                               "Company median (lakh)": d["Tier_median"].map(lk).values,
                               "Designation flag": d["Designation"].map(lambda v: "-" if pd.isna(v) else int(v)).values})
M["q5_total"] = int(len(q5)); M["q5_companies"] = int(q5["company"].nunique())

# top 10 companies by median CTC (at least 30 learner records) and by size-agnostic mean
cs = summary(["company"], df)
big = cs[cs["count"] >= 30].copy()
M["n_big_companies"] = len(big)
t10 = big.sort_values("median", ascending=False).head(10)
M["top_companies"] = pd.DataFrame({"Company": t10["company"].str[:24], "Records": t10["count"], "Median (lakh)": t10["median"].map(lk),
                                   "Mean (lakh)": t10["mean"].map(lk), "75th pct (lakh)": t10["q3"].map(lk), "Max (lakh)": t10["max"].map(lk)})
t10m = big.sort_values("mean", ascending=False).head(10)
M["overlap_mean_median"] = len(set(t10["company"]) & set(t10m["company"]))
small = cs[(cs["count"] >= 3)]
M["top_small_median"] = small.sort_values("median", ascending=False).head(3)[["company", "count", "median"]]
M["top_company_overall_stats"] = {"median_of_medians": float(big["median"].median())}

# top 2 positions per company (known positions, >= 3 records for the position)
cj3 = summary(["company", "job"], df[df["job_known"]])
cj3 = cj3[cj3["count"] >= MIN_N]
cj3["rank"] = cj3.groupby("company")["median"].rank(method="first", ascending=False)
two = cj3[cj3["rank"] <= 2]
n_comp_two = int((cj3.groupby("company").size() >= 2).sum())
M["n_comp_two_positions"] = n_comp_two
rows = []
for c in top_co:
    d = two[two["company"] == c].sort_values("rank")
    for _, r in d.iterrows():
        rows.append([c[:22], int(r["rank"]), r["job"], int(r["count"]), lk(r["median"])])
M["top2_positions"] = pd.DataFrame(rows, columns=["Company", "Rank", "Job position", "Records", "Median (lakh)"])
rank1 = cj3[(cj3["rank"] == 1) & cj3["company"].isin(cj3.groupby("company").size()[lambda s: s >= 2].index)]
M["rank1_job_share"] = (rank1["job"].value_counts(normalize=True).head(6) * 100).round(1)
M["rank1_n"] = len(rank1)
# top positions across all companies (median of company-level medians for positions with >= 30 records, >= 5 companies)
pj = df[df["job_known"]].groupby("job").agg(records=("ctc", "size"), companies=("company", "nunique"), median=("ctc", "median"), mean=("ctc", "mean"))
pj = pj[pj["records"] >= 100].sort_values("median", ascending=False)
M["top_positions"] = pj.head(8)
M["bottom_positions"] = pj.tail(5)

# share of above-average learners per level
M["above_mean"] = {k: M["levels"][k]["above_mean_share"] for k in M["levels"]}

# flag agreement: Tier vs Class
both = df[df["Tier"].notna() & df["Class"].notna()]
M["tier_class_agree"] = float((both["Tier"] == both["Class"]).mean())
M["tier_class_n"] = len(both)
# average CTC of Tier 1 vs 3
M["median_by_tier"] = df.groupby("Tier")["ctc"].median().to_dict()

df.to_pickle("flagged.pkl")
pickle.dump(M, open("manual_results.pkl", "wb"))
for k in ("levels", "merge_rows_ok", "overlap_mean_median", "n_big_companies", "n_comp_two_positions", "tier_class_agree", "tier_class_n", "median_by_tier", "ds_cos", "ds_counts", "ds_class_counts", "q5_total", "q5_companies", "rank1_n"):
    print(k, M[k])
print(M["co_tab"]); print(M["q_tier1_top"]); print(M["q_tier3_bottom"]); print(M["top_companies"]); print(M["top2_positions"]); print(M["rank1_job_share"]); print(M["tier_by_family"]); print(M["tier_by_yoe"])
print(M["top_positions"]); print(M["bottom_positions"]); print(M["above_mean"]); print(M["top_small_median"])
for c in ds_cos: print(c, M["q_ds_top"][c].head(3), M["q_ds_bottom"][c].head(3))
for c in M["q5"]: print(c, M["q5"][c].head(3))
