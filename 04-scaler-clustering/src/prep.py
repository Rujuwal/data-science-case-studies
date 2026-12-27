"""Part 1: cleaning, imputation, feature engineering, EDA figures."""
import re, pickle, warnings, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", font_scale=0.9)
BLUE, RED, GREY, GREEN = "#2f5d8c", "#c0392b", "#8a99a8", "#2e8b57"
SEED = 42
REF_YEAR = 2021          # snapshot year: latest CTC update in the data
os.makedirs("figs", exist_ok=True)
R = {}

raw = pd.read_csv("data.csv")
R["raw_shape"] = raw.shape
raw = raw.drop(columns="Unnamed: 0")
R["dtypes"] = raw.dtypes.astype(str).to_dict()
R["missing_raw"] = raw.isna().sum().to_dict()
R["nunique_raw"] = raw.nunique().to_dict()
R["describe_raw"] = raw[["orgyear", "ctc", "ctc_updated_year"]].describe(percentiles=[.01, .25, .5, .75, .99]).T

# ------------------------------------------------------------------ emails
vc = raw["email_hash"].value_counts()
R["n_unique_email"] = int(vc.size)
R["email_freq"] = vc.value_counts().sort_index()
R["email_max"] = int(vc.max())

# ------------------------------------------------------------------ duplicates
df = raw.copy()
R["dups_exact"] = int(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)

# ------------------------------------------------------------------ regex cleaning
def rx(s):
    if pd.isna(s):
        return np.nan
    s = re.sub("[^A-Za-z0-9 ]+", "", str(s))
    return re.sub(" +", " ", s).strip().lower()

before_c = df["company_hash"].copy()
df["company"] = df["company_hash"].map(rx)
R["company_changed_by_regex"] = int(((before_c.fillna("") != df["company"].fillna("")) & before_c.notna()).sum())
R["company_unique_before_rx"] = int(df["company_hash"].nunique()); R["company_unique_after_rx"] = int(df["company"].nunique())
R["job_raw_unique"] = int(df["job_position"].nunique())
df["job_rx"] = df["job_position"].map(rx)
R["job_rx_unique"] = int(df["job_rx"].nunique())
R["job_changed_by_regex"] = int((df["job_position"].notna() & (df["job_position"].str.lower() != df["job_rx"])).sum())
R["job_regex_examples"] = (df.loc[df["job_position"].notna() & (df["job_position"].str.lower() != df["job_rx"]), ["job_position", "job_rx"]]
                           .drop_duplicates().head(6).values.tolist())
mp = pd.read_csv("mapping.csv")
mp["Original"] = mp["Original"].astype(str)
mpd = dict(zip(mp["Original"], mp["New"]))
df["job"] = df["job_rx"].map(lambda x: mpd.get(x, x) if isinstance(x, str) else np.nan)
R["job_mapped_unique"] = int(df["job"].nunique())
R["job_mapping_cover"] = float(df["job_rx"].dropna().isin(mpd).mean())

# near-duplicates: same learner record, one copy has the job blank
key = ["email_hash", "company", "orgyear", "ctc", "ctc_updated_year"]
has_twin = df.duplicated(subset=key, keep=False)
filled_twin = df.assign(f=df["job"].notna()).groupby(key, dropna=False)["f"].transform("max")
near = df["job"].isna() & has_twin & filled_twin
R["near_dups"] = int(near.sum())
df = df[~near].reset_index(drop=True)
R["rows_after_dedup"] = len(df)

# ------------------------------------------------------------------ missing / invalid
R["missing_after_dedup"] = df[["company", "orgyear", "job"]].isna().sum().to_dict()
R["company_missing_dropped"] = int(df["company"].isna().sum())
df = df[df["company"].notna()].reset_index(drop=True)

bad_org = df["orgyear"].notna() & ((df["orgyear"] < 1970) | (df["orgyear"] > REF_YEAR))
R["orgyear_invalid"] = int(bad_org.sum())
R["orgyear_invalid_examples"] = sorted(df.loc[bad_org, "orgyear"].unique())[:8] + sorted(df.loc[bad_org, "orgyear"].unique())[-4:]
R["orgyear_gt_update"] = int((df["orgyear"] > df["ctc_updated_year"]).sum())
df.loc[bad_org, "orgyear"] = np.nan
R["orgyear_missing_total"] = int(df["orgyear"].isna().sum())

# CTC outliers on the log scale (2 x IQR fences)
df["log_ctc"] = np.log10(df["ctc"])
q1, q3 = df["log_ctc"].quantile([.25, .75])
lo, hi = q1 - 2 * (q3 - q1), q3 + 2 * (q3 - q1)
out = (df["log_ctc"] < lo) | (df["log_ctc"] > hi)
R["ctc_fences"] = (10 ** lo, 10 ** hi)
R["ctc_out_low"] = int((df["log_ctc"] < lo).sum())
R["ctc_out_high"] = int((df["log_ctc"] > hi).sum())
R["ctc_before_clean"] = df["ctc"].describe(percentiles=[.5, .99]).to_dict()
df = df[~out].reset_index(drop=True)
R["rows_final"] = len(df)

# ------------------------------------------------------------------ job fill and role family
df["job_known"] = df["job"].notna()
R["job_missing_final"] = int((~df["job_known"]).sum())
df["job"] = df["job"].str.replace("devloper", "developer").fillna("unknown")

def family(j):
    if j == "unknown": return "Unknown"
    if any(k in j for k in ("data scientist", "data analyst", "data engineer", "machine learning", "ml engineer", "research engineer", "ai engineer")): return "Data / ML"
    if any(k in j for k in ("leadership", "manager", "architect", "cofounder", "cto", "director", "head")): return "Leadership / Mgmt"
    if any(k in j for k in ("qa", "sdet", "test")): return "QA / Test"
    if any(k in j for k in ("devops", "support", "database", "release", "security", "system")): return "DevOps / Support"
    if any(k in j for k in ("backend", "fullstack", "frontend", "android", "ios", "software", "developer", "engineer", "mobile", "web")): return "Software Dev"
    return "Other"
df["family"] = df["job"].map(family)
R["family_counts"] = df["family"].value_counts().to_dict()

# ------------------------------------------------------------------ KNN imputation of orgyear
FAM = pd.get_dummies(df["family"]).astype(float)
num = pd.concat([df[["orgyear", "log_ctc", "ctc_updated_year"]], FAM], axis=1)
sc = StandardScaler().fit(num)
Z = pd.DataFrame(sc.transform(num), columns=num.columns)
rng = np.random.default_rng(SEED)
known = np.where(df["orgyear"].notna())[0]
hide = rng.choice(known, 3000, replace=False)
Zt = Z.copy(); Zt.loc[hide, "orgyear"] = np.nan
K = 25
pred = KNNImputer(n_neighbors=K, weights="uniform").fit_transform(Zt)[:, 0] * sc.scale_[0] + sc.mean_[0]
true = df.loc[hide, "orgyear"].values
R["knn_mae"] = float(np.abs(pred[hide] - true).mean())
R["median_mae"] = float(np.abs(df["orgyear"].median() - true).mean())
R["knn_k"] = K
full = KNNImputer(n_neighbors=K, weights="uniform").fit_transform(Z)[:, 0] * sc.scale_[0] + sc.mean_[0]
miss = df["orgyear"].isna()
df.loc[miss, "orgyear"] = np.round(full[miss.values])
R["orgyear_imputed"] = int(miss.sum())

# ------------------------------------------------------------------ features
df["yoe"] = (REF_YEAR - df["orgyear"]).clip(lower=0).astype(int)
df["ctc_age"] = REF_YEAR - df["ctc_updated_year"].astype(int)

df["lctc"] = df["ctc"] / 1e5   # lakhs per annum for reporting
df.to_pickle("clean.pkl")

# ------------------------------------------------------------------ EDA
R["describe_clean"] = df[["ctc", "yoe", "ctc_updated_year"]].describe(percentiles=[.25, .5, .75]).T
R["n_companies"] = int(df["company"].nunique())
R["n_learners"] = int(df["email_hash"].nunique())
csize = df.groupby("company").size()
R["company_size_desc"] = csize.describe(percentiles=[.5, .9, .99]).to_dict()
R["company_ge3"] = int((csize >= 3).sum()); R["company_ge30"] = int((csize >= 30).sum())
R["top_companies_n"] = csize.sort_values(ascending=False).head(10)
R["job_counts"] = df["job"].value_counts()
R["skew_ctc"] = float(df["ctc"].skew()); R["skew_logctc"] = float(df["log_ctc"].skew())
R["corr"] = df[["log_ctc", "yoe", "ctc_age", "ctc_updated_year"]].corr()

# F1 univariate numeric
fig, ax = plt.subplots(1, 3, figsize=(11, 3.1))
ax[0].hist(df["ctc"] / 1e5, bins=80, range=(0, 100), color=BLUE); ax[0].set_title("CTC (lakh INR, clipped at 100)"); ax[0].set_xlabel("CTC")
ax[1].hist(df["log_ctc"], bins=60, color=BLUE); ax[1].set_title("log10(CTC)"); ax[1].set_xlabel("log10 CTC")
ax[2].hist(df["yoe"], bins=np.arange(0, 42, 1), color=BLUE); ax[2].set_title("Years of experience"); ax[2].set_xlabel("years")
for a in ax: a.set_ylabel("learners")
plt.tight_layout(); plt.savefig("figs/uni_num.png", dpi=170); plt.close()

# F2 univariate categorical
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.6))
jc = df.loc[df["job_known"], "job"].value_counts().head(12)[::-1]
ax[0].barh(jc.index, jc.values, color=BLUE); ax[0].set_title("Top 12 job positions (known)")
fc = df["family"].value_counts()[::-1]
ax[1].barh(fc.index, fc.values, color=BLUE); ax[1].set_title("Role family")
yc = df["ctc_updated_year"].astype(int).value_counts().sort_index()
ax[2].bar(yc.index.astype(str), yc.values, color=BLUE); ax[2].set_title("Year the CTC was last updated")
for a in ax: a.tick_params(axis="y", labelsize=7.5)
ax[2].tick_params(axis="x", labelrotation=45)
plt.tight_layout(); plt.savefig("figs/uni_cat.png", dpi=170); plt.close()

# F3 company concentration
fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
tc = csize.sort_values(ascending=False).head(12)[::-1]
ax[0].barh([c[:22] for c in tc.index], tc.values, color=BLUE); ax[0].set_title("12 largest companies (learners)")
ax[1].hist(np.log10(csize.values), bins=40, color=BLUE); ax[1].set_title("Company size (log10 learners)"); ax[1].set_xlabel("log10 learners per company")
plt.tight_layout(); plt.savefig("figs/uni_company.png", dpi=170); plt.close()

# F4 bivariate: median CTC by YoE, by role family, by update year
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.4))
g = df[df["yoe"] <= 25].groupby("yoe")["lctc"].agg(["median", lambda x: x.quantile(.25), lambda x: x.quantile(.75)])
g.columns = ["med", "q1", "q3"]
ax[0].plot(g.index, g["med"], color=BLUE, lw=2); ax[0].fill_between(g.index, g["q1"], g["q3"], color=BLUE, alpha=.2)
ax[0].set_title("CTC by experience (median, IQR band)"); ax[0].set_xlabel("years of experience"); ax[0].set_ylabel("CTC (lakh)")
fm = df.groupby("family")["lctc"].median().sort_values()
ax[1].barh(fm.index, fm.values, color=BLUE); ax[1].set_title("Median CTC by role family (lakh)")
um = df.groupby(df["ctc_updated_year"].astype(int))["lctc"].median()
ax[2].bar(um.index.astype(str), um.values, color=BLUE); ax[2].set_title("Median CTC by update year (lakh)")
ax[2].tick_params(axis="x", labelrotation=45)
plt.tight_layout(); plt.savefig("figs/bi_ctc.png", dpi=170); plt.close()
R["med_by_yoe"] = df.groupby("yoe")["lctc"].median().loc[[0, 2, 5, 10, 15, 20]].round(1).to_dict()
R["med_by_family"] = fm.round(1).to_dict()
R["med_by_year"] = um.round(1).to_dict()

# F5 box by top job (log scale)
top_jobs = df.loc[df["job_known"], "job"].value_counts().head(10).index
sub = df[df["job"].isin(top_jobs)]
order = sub.groupby("job")["lctc"].median().sort_values(ascending=False).index
fig, ax = plt.subplots(figsize=(10.5, 3.6))
sns.boxplot(data=sub, x="job", y="lctc", order=order, color=BLUE, fliersize=1, ax=ax, linewidth=.8)
ax.set_yscale("log"); ax.set_xlabel(""); ax.set_ylabel("CTC (lakh, log scale)"); ax.tick_params(axis="x", labelrotation=30, labelsize=8)
ax.set_title("CTC distribution for the 10 most common job positions")
plt.tight_layout(); plt.savefig("figs/bi_box.png", dpi=170); plt.close()
R["med_top_jobs"] = sub.groupby("job")["lctc"].median().sort_values(ascending=False).round(1).to_dict()

# F6 hexbin CTC vs YoE + correlation heatmap
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
s = df[df["yoe"] <= 30]
hb = ax[0].hexbin(s["yoe"], s["log_ctc"], gridsize=40, cmap="Blues", mincnt=1, bins="log")
ax[0].set_xlabel("years of experience"); ax[0].set_ylabel("log10 CTC"); ax[0].set_title("CTC vs experience (log density)")
plt.colorbar(hb, ax=ax[0], fraction=.04)
sns.heatmap(R["corr"].rename(index={"log_ctc": "log CTC", "yoe": "experience", "ctc_age": "years since update", "ctc_updated_year": "update year"},
            columns={"log_ctc": "log CTC", "yoe": "experience", "ctc_age": "years since update", "ctc_updated_year": "update year"}),
            annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax[1], cbar=False, annot_kws={"size": 8})
ax[1].set_title("Correlation"); ax[1].tick_params(labelsize=7.5)
plt.tight_layout(); plt.savefig("figs/bi_hex.png", dpi=170); plt.close()

# F7 missing-value bar (before cleaning)
mv = pd.Series(R["missing_raw"]); mv = mv[mv > 0]
R["missing_pct"] = (mv / R["raw_shape"][0] * 100).round(2).to_dict()

# F8 outlier picture
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3))
raw_l = np.log10(raw["ctc"].clip(lower=1))
ax[0].hist(raw_l, bins=80, color=GREY); ax[0].axvline(lo, color=RED, ls="--"); ax[0].axvline(hi, color=RED, ls="--")
ax[0].set_title("log10(CTC) before cleaning, with outlier fences"); ax[0].set_xlabel("log10 CTC")
oy = raw["orgyear"].dropna()
ax[1].hist(oy[(oy >= 1970) & (oy <= 2030)], bins=np.arange(1970, 2031), color=GREY)
ax[1].axvline(REF_YEAR + .5, color=RED, ls="--"); ax[1].set_title("orgyear (1970-2030 shown); beyond 2021 = invalid"); ax[1].set_xlabel("orgyear")
plt.tight_layout(); plt.savefig("figs/outliers.png", dpi=170); plt.close()

pickle.dump(R, open("prep_results.pkl", "wb"))
print("rows", R["raw_shape"][0], "->", R["rows_final"])
for k in ("dups_exact", "near_dups", "company_missing_dropped", "orgyear_invalid", "orgyear_imputed", "ctc_out_low", "ctc_out_high", "knn_mae", "median_mae", "job_missing_final", "n_companies", "n_learners", "company_ge3", "company_ge30"):
    print(k, R[k])
print(R["ctc_fences"], R["orgyear_invalid_examples"], R["job_regex_examples"], R["company_changed_by_regex"], R["job_changed_by_regex"])
print(R["family_counts"]); print(R["med_by_family"]); print(R["med_by_yoe"]); print(R["med_by_year"]); print(R["corr"].round(2))
