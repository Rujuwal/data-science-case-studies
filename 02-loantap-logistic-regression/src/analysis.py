import pickle, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score, roc_curve,
                             precision_recall_curve, average_precision_score, precision_score,
                             recall_score, f1_score)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", font_scale=0.9)
BLUE, RED, GREY = "#2f5d8c", "#c0392b", "#8a99a8"
R = {}  # everything the report needs

raw = pd.read_csv("data.csv")
df = raw.copy()
R["raw_shape"] = raw.shape
R["dtypes"] = raw.dtypes.astype(str).to_dict()
R["missing"] = raw.isna().sum()[raw.isna().sum() > 0].to_dict()
R["missing_pct"] = (raw.isna().mean() * 100)[raw.isna().sum() > 0].round(2).to_dict()
R["dups"] = int(raw.duplicated().sum())
R["describe"] = raw.describe().T

# ---------- cleaning ----------
df["default"] = (df["loan_status"] == "Charged Off").astype(int)
df["term_m"] = df["term"].str.extract(r"(\d+)").astype(int)
el = df["emp_length"].str.replace("< 1 year", "0").str.replace("10+ years", "10")
df["emp_len"] = pd.to_numeric(el.str.extract(r"(\d+)")[0], errors="coerce")
df["state"] = df["address"].str.extract(r",\s*([A-Z]{2})\s+\d{5}\s*$")[0]
df["zip"] = df["address"].str.extract(r"(\d{5})\s*$")[0]
df["cr_year"] = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y").dt.year
df["issue_year"] = pd.to_datetime(df["issue_d"], format="%b-%Y").dt.year
df["hist_years"] = df["issue_year"] - df["cr_year"]
df["home"] = df["home_ownership"].replace({"NONE": "OTHER", "ANY": "OTHER"})
df["emp_title_c"] = df["emp_title"].str.strip().str.lower()

R["target_pct"] = (df["loan_status"].value_counts(normalize=True) * 100).round(2).to_dict()
R["target_n"] = df["loan_status"].value_counts().to_dict()
R["n_zip"] = int(df["zip"].nunique()); R["n_state"] = int(df["state"].nunique())
R["state_null"] = int(df["state"].isna().sum())

# ---------- questionnaire facts ----------
R["pct_paid"] = float((df["default"] == 0).mean() * 100)
R["corr_loan_inst"] = float(df["loan_amnt"].corr(df["installment"]))
R["home_counts"] = (df["home_ownership"].value_counts(normalize=True) * 100).round(2).to_dict()
grade_def = df.groupby("grade")["default"].mean() * 100
R["grade_def"] = grade_def.round(2).to_dict()
R["subgrade_def"] = (df.groupby("sub_grade")["default"].mean() * 100).round(1).to_dict()
top_titles = df["emp_title_c"].value_counts().head(10)
R["top_titles"] = top_titles.to_dict()
R["top_titles_amt"] = df.groupby("emp_title_c")["loan_amnt"].sum().sort_values(ascending=False).head(5).round(0).to_dict()
R["top_titles_mean"] = (df.groupby("emp_title_c")["loan_amnt"].agg(["mean", "count"])
                        .query("count >= 100").sort_values("mean", ascending=False).head(5).round(0).to_dict("index"))
R["title_def"] = {t: float(df.loc[df.emp_title_c == t, "default"].mean() * 100) for t in top_titles.index[:2]}

# geography
st = df.groupby("state")["default"].agg(["mean", "count"]); st["mean"] *= 100
zp = df.groupby("zip")["default"].agg(["mean", "count"]); zp["mean"] *= 100
R["state_rate_min"] = st["mean"].min(); R["state_rate_max"] = st["mean"].max()
R["state_min_name"] = st["mean"].idxmin(); R["state_max_name"] = st["mean"].idxmax()
R["state_table"] = st.sort_values("mean")
chi_s = stats.chi2_contingency(pd.crosstab(df["state"], df["default"]))
chi_z = stats.chi2_contingency(pd.crosstab(df["zip"], df["default"]))
R["chi_state"] = (float(chi_s[0]), float(chi_s[1])); R["chi_zip"] = (float(chi_z[0]), float(chi_z[1]))
R["zip_rate_min"] = zp["mean"].min(); R["zip_rate_max"] = zp["mean"].max()
R["zip_table"] = zp.sort_values("mean")

# ---------- EDA figures ----------
# target
fig, ax = plt.subplots(figsize=(4.4, 3))
vc = df["loan_status"].value_counts()
bars = ax.bar(vc.index, vc.values, color=[BLUE, RED])
for b, v in zip(bars, vc.values):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n({v / len(df) * 100:.1f}%)", ha="center", va="bottom", fontsize=8)
ax.set_ylim(0, vc.max() * 1.2); ax.set_ylabel("Loans"); ax.set_title("Loan status (target)")
fig.tight_layout(); fig.savefig("figs/target.png", dpi=170); plt.close(fig)

# univariate continuous
cont = ["loan_amnt", "int_rate", "installment", "annual_inc", "dti", "open_acc", "revol_bal", "revol_util", "total_acc"]
fig, axes = plt.subplots(3, 3, figsize=(9, 6.4))
for ax, c in zip(axes.ravel(), cont):
    x = df[c].dropna()
    if c in ("annual_inc", "revol_bal"):
        sns.histplot(np.log10(x[x > 0]), bins=60, color=BLUE, ax=ax); ax.set_xlabel(f"log10({c})")
    else:
        sns.histplot(x[x <= x.quantile(0.999)], bins=60, color=BLUE, ax=ax); ax.set_xlabel(c)
    ax.set_ylabel("")
fig.tight_layout(); fig.savefig("figs/uni_cont.png", dpi=170); plt.close(fig)
R["skew"] = {c: float(df[c].skew()) for c in cont}

# univariate categorical
catcols = ["term", "grade", "home", "verification_status", "purpose", "emp_len", "application_type", "initial_list_status"]
fig, axes = plt.subplots(4, 2, figsize=(9, 10.2))
for ax, c in zip(axes.ravel(), catcols):
    vc = df[c].value_counts()
    if c in ("grade", "emp_len"): vc = vc.sort_index()
    if c == "purpose":
        ax.barh(vc.index[::-1], vc.values[::-1], color=BLUE)
    else:
        ax.bar([str(int(i)) if c == 'emp_len' else str(i) for i in vc.index], vc.values, color=BLUE)
    ax.set_title(c, fontsize=9)
    if c in ("home", "verification_status"): ax.tick_params(axis="x", labelsize=7)
fig.tight_layout(); fig.savefig("figs/uni_cat.png", dpi=170); plt.close(fig)

# default rate by category
rate_cols = ["grade", "term", "home", "verification_status", "purpose", "emp_len"]
fig, axes = plt.subplots(3, 2, figsize=(9, 8.8))
base = df["default"].mean() * 100
for ax, c in zip(axes.ravel(), rate_cols):
    r = df.groupby(c)["default"].mean() * 100
    if c in ("grade", "emp_len", "term"): r = r.sort_index()
    if c == "purpose":
        r = r.sort_values(); ax.barh(r.index, r.values, color=BLUE); ax.axvline(base, color=RED, ls="--", lw=1)
    else:
        ax.bar([str(int(i)) if c == 'emp_len' else str(i) for i in r.index], r.values, color=BLUE); ax.axhline(base, color=RED, ls="--", lw=1)
    ax.set_title(f"Default rate (%) by {c}", fontsize=9)
    if c in ("home", "verification_status"): ax.tick_params(axis="x", labelsize=7)
fig.tight_layout(); fig.savefig("figs/bi_cat.png", dpi=170); plt.close(fig)
R["rate_term"] = (df.groupby("term_m")["default"].mean() * 100).round(2).to_dict()
R["rate_home"] = (df.groupby("home")["default"].mean() * 100).round(2).to_dict()
R["rate_verif"] = (df.groupby("verification_status")["default"].mean() * 100).round(2).to_dict()
R["rate_purpose"] = (df.groupby("purpose")["default"].mean() * 100).round(2).sort_values().to_dict()
R["rate_emp"] = (df.groupby("emp_len")["default"].mean() * 100).round(2).to_dict()
R["rate_app"] = (df.groupby("application_type")["default"].mean() * 100).round(2).to_dict()
R["rate_year"] = (df.groupby("issue_year")["default"].mean() * 100).round(2).to_dict()

# box plots by status
bcols = ["loan_amnt", "int_rate", "annual_inc", "dti", "revol_util", "open_acc"]
fig, axes = plt.subplots(2, 3, figsize=(9, 5.8))
order = ["Fully Paid", "Charged Off"]
for ax, c in zip(axes.ravel(), bcols):
    d = df[["loan_status", c]].copy()
    if c == "annual_inc":
        d[c] = np.log10(d[c].clip(lower=1)); ax.set_ylabel("log10")
    sns.boxplot(data=d, x="loan_status", y=c, order=order, palette=[BLUE, RED], fliersize=1, ax=ax)
    if c in ("dti", "revol_util", "open_acc"):
        ax.set_ylim(0, df[c].quantile(0.995)); ax.set_title(c + " (axis cut at 99.5th pct)", fontsize=9)
    else:
        ax.set_title(c + (" (log10)" if c == "annual_inc" else ""), fontsize=9)
    ax.set_xlabel("")
    ax.tick_params(axis="x", labelsize=8)
fig.tight_layout(); fig.savefig("figs/bi_box.png", dpi=170); plt.close(fig)
med = df.groupby("loan_status")[["loan_amnt", "int_rate", "annual_inc", "dti", "revol_util", "open_acc", "mort_acc", "total_acc"]].median()
R["medians_by_status"] = med
R["means_by_status"] = df.groupby("loan_status")[["int_rate", "dti", "revol_util", "annual_inc", "loan_amnt"]].mean()

# correlation
num_for_corr = ["loan_amnt", "int_rate", "installment", "annual_inc", "dti", "open_acc", "pub_rec", "revol_bal",
                "revol_util", "total_acc", "mort_acc", "pub_rec_bankruptcies", "term_m", "emp_len", "hist_years", "default"]
cm = df[num_for_corr].corr()
R["corr"] = cm
fig, ax = plt.subplots(figsize=(8.2, 6.6))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot_kws={"size": 6.5},
            cbar_kws={"shrink": 0.8}, ax=ax)
ax.tick_params(labelsize=7.5)
fig.tight_layout(); fig.savefig("figs/corr.png", dpi=170); plt.close(fig)
R["corr_target"] = cm["default"].drop("default").sort_values(key=abs, ascending=False).round(3).to_dict()
pairs = cm.abs().where(np.triu(np.ones(cm.shape, bool), 1)).stack().sort_values(ascending=False)
R["top_pairs"] = [(a, b, float(cm.loc[a, b])) for (a, b), _ in pairs.head(6).items()]

# loan vs installment
s = df.sample(20000, random_state=1)
fig, ax = plt.subplots(figsize=(4.6, 3.3))
ax.scatter(s["loan_amnt"], s["installment"], s=3, alpha=0.25, color=BLUE)
ax.set_xlabel("loan_amnt"); ax.set_ylabel("installment"); ax.set_title("Loan amount vs instalment (20,000-row sample)", fontsize=9)
fig.tight_layout(); fig.savefig("figs/loan_inst.png", dpi=170); plt.close(fig)

# outliers (IQR)
out = {}
for c in cont + ["pub_rec", "mort_acc", "pub_rec_bankruptcies"]:
    x = df[c].dropna(); q1, q3 = x.quantile([0.25, 0.75]); i = q3 - q1
    out[c] = (float(q1 - 1.5 * i), float(q3 + 1.5 * i), int(((x < q1 - 1.5 * i) | (x > q3 + 1.5 * i)).sum()),
              float(x.quantile(0.99)), float(x.max()))
R["outliers"] = out
R["pubrec_counts"] = df["pub_rec"].value_counts().sort_index().head(6).to_dict()
R["mort_counts"] = df["mort_acc"].value_counts().sort_index().head(6).to_dict()
R["bank_counts"] = df["pub_rec_bankruptcies"].value_counts().sort_index().head(5).to_dict()

# geography figure
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"width_ratios": [3, 1.4]})
ss = st.sort_values("mean")
axes[0].bar(ss.index, ss["mean"], color=BLUE); axes[0].axhline(base, color=RED, ls="--", lw=1)
axes[0].tick_params(axis="x", labelsize=5.5, rotation=90); axes[0].set_title("Default rate (%) by state (from address)", fontsize=9)
axes[0].set_ylim(0, max(30, ss["mean"].max() * 1.1))
zz = zp.sort_values("mean")
axes[1].bar(zz.index, zz["mean"], color=BLUE); axes[1].axhline(base, color=RED, ls="--", lw=1)
axes[1].tick_params(axis="x", labelsize=6.5, rotation=90); axes[1].set_title("Default rate (%) by zip code", fontsize=9)
axes[1].set_ylim(0, max(30, zz["mean"].max() * 1.1))
fig.tight_layout(); fig.savefig("figs/geo.png", dpi=170); plt.close(fig)

# ---------- preprocessing ----------
m = df.copy()
for f in ["pub_rec", "mort_acc", "pub_rec_bankruptcies"]:
    pass
# missing values
miss_before = m[["emp_len", "revol_util", "mort_acc", "pub_rec_bankruptcies"]].isna().sum().to_dict()
m["mort_acc"] = m["mort_acc"].fillna(m.groupby("total_acc")["mort_acc"].transform("median"))
m["mort_acc"] = m["mort_acc"].fillna(m["mort_acc"].median())
m["revol_util"] = m["revol_util"].fillna(m["revol_util"].median())
m["pub_rec_bankruptcies"] = m["pub_rec_bankruptcies"].fillna(0)
m["emp_len"] = m["emp_len"].fillna(m["emp_len"].median())
R["miss_before"] = miss_before
R["miss_after_model_cols"] = int(m[["emp_len", "revol_util", "mort_acc", "pub_rec_bankruptcies"]].isna().sum().sum())

# flags (brief: value > 1 -> 1 else 0)
m["pub_rec_flag"] = (m["pub_rec"] > 1).astype(int)
m["mort_acc_flag"] = (m["mort_acc"] > 1).astype(int)
m["bankr_flag"] = (m["pub_rec_bankruptcies"] > 1).astype(int)
R["flag_rates"] = {f: (float(m[f].mean() * 100), float(m.loc[m[f] == 1, "default"].mean() * 100) if m[f].sum() else np.nan,
                       float(m.loc[m[f] == 0, "default"].mean() * 100)) for f in ["pub_rec_flag", "mort_acc_flag", "bankr_flag"]}
R["flag_counts"] = {f: int(m[f].sum()) for f in ["pub_rec_flag", "mort_acc_flag", "bankr_flag"]}

# outlier treatment: winsorise at 1st/99th percentile, then log for heavy right-skew
wins = ["annual_inc", "dti", "open_acc", "revol_bal", "revol_util", "total_acc", "hist_years"]
caps = {}
for c in wins:
    lo, hi = m[c].quantile([0.01, 0.99]); caps[c] = (float(lo), float(hi)); m[c] = m[c].clip(lo, hi)
R["caps"] = caps
m["log_income"] = np.log1p(m["annual_inc"]); m["log_revol_bal"] = np.log1p(m["revol_bal"])

# candidate numeric set
num_feats = ["loan_amnt", "term_m", "int_rate", "log_income", "dti", "open_acc", "log_revol_bal", "revol_util",
             "total_acc", "emp_len", "hist_years"]
flag_feats = ["pub_rec_flag", "mort_acc_flag", "bankr_flag"]
dummies = pd.get_dummies(m[["home", "verification_status", "purpose", "application_type", "initial_list_status"]],
                         drop_first=True, dtype=int)
dummies.columns = [c.replace(" ", "_") for c in dummies.columns]
X = pd.concat([m[num_feats], m[flag_feats], dummies], axis=1)
y = m["default"]

# VIF on the numeric block
from statsmodels.stats.outliers_influence import variance_inflation_factor
def vif_table(Z):
    Zc = sm.add_constant(Z)
    return pd.Series([variance_inflation_factor(Zc.values, i) for i in range(1, Zc.shape[1])], index=Z.columns)
vs = m.sample(60000, random_state=3)
vif_all = vif_table(pd.concat([vs[["loan_amnt", "installment", "term_m", "int_rate", "log_income", "dti", "open_acc", "log_revol_bal",
                                  "revol_util", "total_acc", "emp_len", "hist_years"]]], axis=1))
R["vif_with_installment"] = vif_all.round(2).to_dict()
vif_final = vif_table(vs[num_feats])
R["vif_final"] = vif_final.round(2).to_dict()
R["corr_rate_grade_num"] = float(m["int_rate"].corr(m["sub_grade"].rank(method="dense").astype(float) if False else
                                                   m["sub_grade"].map({s: i for i, s in enumerate(sorted(m["sub_grade"].unique()))})))

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
R["split"] = (len(Xtr), len(Xte), float(ytr.mean() * 100), float(yte.mean() * 100))
sc = StandardScaler().fit(Xtr[num_feats])
Ztr, Zte = Xtr.copy(), Xte.copy()
Ztr[num_feats] = sc.transform(Xtr[num_feats]); Zte[num_feats] = sc.transform(Xte[num_feats])
R["n_features"] = Xtr.shape[1]; R["feature_names"] = list(Xtr.columns)

# ---------- model ----------
Ztr_c = sm.add_constant(Ztr.astype(float)); Zte_c = sm.add_constant(Zte.astype(float), has_constant="add")
logit = sm.Logit(ytr, Ztr_c).fit(disp=0, maxiter=200)
R["sm_summary"] = str(logit.summary2())
R["prsq"] = float(logit.prsquared); R["llr_p"] = float(logit.llr_pvalue); R["llf"] = float(logit.llf)
R["llnull"] = float(logit.llnull); R["aic"] = float(logit.aic); R["nobs"] = int(logit.nobs)
ci = logit.conf_int()
coef = pd.DataFrame({"coef": logit.params, "std_err": logit.bse, "z": logit.tvalues, "p": logit.pvalues,
                     "odds_ratio": np.exp(logit.params), "or_lo": np.exp(ci[0]), "or_hi": np.exp(ci[1])})
R["coef"] = coef
R["n_insig"] = int((coef.drop("const")["p"] > 0.05).sum())

p_te = logit.predict(Zte_c).values
p_tr = logit.predict(Ztr_c).values
R["auc"] = float(roc_auc_score(yte, p_te)); R["auc_train"] = float(roc_auc_score(ytr, p_tr))
R["ap"] = float(average_precision_score(yte, p_te)); R["base_rate"] = float(yte.mean())

# balanced sklearn model for comparison
skl = LogisticRegression(class_weight="balanced", max_iter=500, C=1e6).fit(Ztr, ytr)
p_bal = skl.predict_proba(Zte)[:, 1]
R["auc_bal"] = float(roc_auc_score(yte, p_bal))
R["skl_coef_corr"] = float(np.corrcoef(skl.coef_[0], logit.params.drop("const").values)[0, 1])

def report_at(p, t):
    yh = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(yte, yh).ravel()
    return dict(t=t, tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), precision=tp / max(tp + fp, 1), recall=tp / (tp + fn),
                f1=f1_score(yte, yh), acc=(tp + tn) / len(yte), flagged=(tp + fp) / len(yte),
                fpr=fp / (fp + tn), npv=tn / max(tn + fn, 1))
R["rep_05"] = report_at(p_te, 0.5)
R["cr_05"] = classification_report(yte, (p_te >= 0.5).astype(int), target_names=["Fully Paid", "Charged Off"], output_dict=True)
R["rep_bal"] = report_at(p_bal, 0.5)
R["cr_bal"] = classification_report(yte, (p_bal >= 0.5).astype(int), target_names=["Fully Paid", "Charged Off"], output_dict=True)

# threshold analysis
ts = np.round(np.arange(0.05, 0.96, 0.01), 2)
sweep = pd.DataFrame([report_at(p_te, t) for t in ts])
R["sweep"] = sweep
t_f1 = float(sweep.loc[sweep["f1"].idxmax(), "t"])
f2 = (5 * sweep["precision"] * sweep["recall"]) / (4 * sweep["precision"] + sweep["recall"])
t_f2 = float(sweep.loc[f2.idxmax(), "t"])
R["t_f1"], R["t_f2"] = t_f1, t_f2
R["rep_f1"] = report_at(p_te, t_f1); R["rep_f2"] = report_at(p_te, t_f2)
rt = []
for target in (0.6, 0.7, 0.8, 0.9):
    row = sweep[sweep["recall"] >= target].iloc[-1]  # highest threshold still reaching the target recall
    rt.append(row.to_dict())
R["recall_targets"] = rt
# cost-ratio thresholds (illustrative): approve if p < G/(G+L); flag if p > G/(G+L)
ratios = [1, 2, 3, 5]
cost_rows = []
for L in ratios:
    t = 1 / (1 + L); t = round(t, 2); r = report_at(p_te, t); r["L"] = L; r["t_exact"] = 1 / (1 + L); cost_rows.append(r)
R["cost_rows"] = cost_rows
# reject-all baseline
R["reject_all"] = dict(precision=float(yte.mean()), recall=1.0, flagged=1.0)

# calibration by decile
dec = pd.qcut(p_te, 10, labels=False, duplicates="drop")
cal = pd.DataFrame({"p": p_te, "y": yte.values, "d": dec}).groupby("d").agg(pred=("p", "mean"), actual=("y", "mean"), n=("y", "size"))
R["cal"] = cal
R["top_decile_rate"] = float(cal["actual"].iloc[-1] * 100); R["bottom_decile_rate"] = float(cal["actual"].iloc[0] * 100)
R["top3_dec_capture"] = float(cal["actual"].iloc[-3:].mul(cal["n"].iloc[-3:]).sum() / (cal["actual"] * cal["n"]).sum() * 100)

# ---------- evaluation figures ----------
fpr, tpr, _ = roc_curve(yte, p_te)
fig, ax = plt.subplots(figsize=(4.4, 3.8))
ax.plot(fpr, tpr, color=BLUE, lw=2, label=f"Logistic regression (AUC = {R['auc']:.3f})")
ax.plot([0, 1], [0, 1], color=GREY, ls="--", label="Random (AUC = 0.5)")
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate (recall)"); ax.set_title("ROC curve (test set)")
ax.legend(loc="lower right", fontsize=7.5)
fig.tight_layout(); fig.savefig("figs/roc.png", dpi=170); plt.close(fig)

pr, rc, th = precision_recall_curve(yte, p_te)
fig, ax = plt.subplots(figsize=(4.4, 3.8))
ax.plot(rc, pr, color=BLUE, lw=2, label=f"Logistic regression (AP = {R['ap']:.3f})")
ax.axhline(yte.mean(), color=GREY, ls="--", label=f"No-skill baseline ({yte.mean():.3f})")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision-recall curve (test set)")
ax.legend(fontsize=7.5)
fig.tight_layout(); fig.savefig("figs/pr.png", dpi=170); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.6, 3.5))
sw = sweep[(sweep["tp"] + sweep["fp"]) >= 200]  # hide thresholds where almost nobody is flagged
ax.plot(sw["t"], sw["precision"], color=BLUE, label="Precision")
ax.plot(sw["t"], sw["recall"], color=RED, label="Recall")
ax.plot(sw["t"], sw["f1"], color="#2e8b57", label="F1")
ax.axvline(t_f1, color=GREY, ls=":", lw=1); ax.text(t_f1 + 0.005, 0.02, f"F1-best {t_f1:.2f}", fontsize=7)
ax.axvline(0.5, color=GREY, ls=":", lw=1); ax.text(0.505, 0.9, "default 0.50", fontsize=7)
ax.set_xlabel("Decision threshold on P(default)"); ax.set_ylim(0, 1); ax.set_xlim(0.05, sw["t"].max()); ax.set_title("Precision, recall and F1 as the threshold moves")
ax.legend(fontsize=7.5)
fig.tight_layout(); fig.savefig("figs/threshold.png", dpi=170); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.0))
for ax, (name, rep) in zip(axes, [("threshold 0.50", R["rep_05"]), (f"threshold {t_f2:.2f} (F2-best)", R["rep_f2"]),
                                   (f"threshold {R['recall_targets'][2]['t']:.2f} (recall ≥ 0.80)", R["recall_targets"][2])]):
    cmx = np.array([[rep["tn"], rep["fp"]], [rep["fn"], rep["tp"]]]).astype(int)
    sns.heatmap(cmx, annot=True, fmt=",", cmap="Blues", cbar=False, ax=ax, xticklabels=["Pred paid", "Pred default"],
                yticklabels=["Actual paid", "Actual default"], annot_kws={"size": 8})
    ax.set_title(name, fontsize=8.5); ax.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig("figs/confusion.png", dpi=170); plt.close(fig)

# coefficient plot (standardised numerics are comparable; dummies are 0/1 effects)
c2 = coef.drop("const").sort_values("coef")
big = c2[(c2["p"] < 0.05)]
big = pd.concat([big.head(8), big.tail(8)]).drop_duplicates()
fig, ax = plt.subplots(figsize=(6.6, 4.6))
cols = [RED if v > 0 else BLUE for v in big["coef"]]
ax.barh(big.index, big["coef"], color=cols, xerr=[big["coef"] - np.log(big["or_lo"]), np.log(big["or_hi"]) - big["coef"]],
        error_kw=dict(lw=0.8, ecolor="#555"))
ax.axvline(0, color="k", lw=0.8); ax.set_xlabel("Log-odds coefficient (positive = more likely to default)")
ax.set_title("Largest significant coefficients (95% CI)", fontsize=9); ax.tick_params(axis="y", labelsize=7.5)
fig.tight_layout(); fig.savefig("figs/coef.png", dpi=170); plt.close(fig)

fig, ax = plt.subplots(figsize=(4.6, 3.4))
ax.bar(cal.index + 1, cal["actual"] * 100, color=BLUE, label="Actual default rate")
ax.plot(cal.index + 1, cal["pred"] * 100, color=RED, marker="o", ms=3, label="Mean predicted")
ax.set_xlabel("Risk decile (1 = lowest predicted risk)"); ax.set_ylabel("%"); ax.set_title("Calibration by decile (test set)", fontsize=9)
ax.legend(fontsize=7.5)
fig.tight_layout(); fig.savefig("figs/calib.png", dpi=170); plt.close(fig)

# standardised-feature ranking for the "which features matter" answer
imp = coef.drop("const").assign(absz=lambda d: d["z"].abs()).sort_values("absz", ascending=False)
R["top_features"] = imp.head(12)[["coef", "odds_ratio", "z", "p"]]
R["n_train_test"] = (len(Xtr), len(Xte))


# ---------- geography variant (zip code) ----------
zdum = pd.get_dummies(m["zip"], prefix="zip", drop_first=True, dtype=int)
Xz = pd.concat([Xtr, zdum.loc[Xtr.index]], axis=1)
Xzt = pd.concat([Xte, zdum.loc[Xte.index]], axis=1)
Zz, Zzt = Xz.copy(), Xzt.copy()
Zz[num_feats] = sc.transform(Xtr[num_feats]); Zzt[num_feats] = sc.transform(Xte[num_feats])
lz = LogisticRegression(max_iter=1000, C=1e6).fit(Zz, ytr)
pz = lz.predict_proba(Zzt)[:, 1]
R["auc_with_zip"] = float(roc_auc_score(yte, pz))
rz = report_at(pz, 0.5); R["rep_zip_05"] = rz
zd_only = pd.get_dummies(m["zip"], dtype=int)
lz2 = LogisticRegression(max_iter=500, C=1e6).fit(zd_only.loc[Xtr.index], ytr)
R["auc_zip_only"] = float(roc_auc_score(yte, lz2.predict_proba(zd_only.loc[Xte.index])[:, 1]))
R["zip_states"] = m.groupby("zip")["state"].nunique().to_dict()
R["zip_def_split"] = {"always_default_zips": [z for z, r in zp["mean"].items() if r == 100.0],
                      "never_default_zips": [z for z, r in zp["mean"].items() if r == 0.0]}
# share of all charged-off loans sitting in the three 100% zips
bad = m["zip"].isin(R["zip_def_split"]["always_default_zips"])
R["share_defaults_in_bad_zips"] = float(m.loc[bad, "default"].sum() / m["default"].sum() * 100)
R["share_loans_bad_zips"] = float(bad.mean() * 100)
R["default_rate_other_zips"] = float(m.loc[~bad & ~m["zip"].isin(R["zip_def_split"]["never_default_zips"]), "default"].mean() * 100)
print("zip", R["auc_with_zip"], R["auc_zip_only"], R["share_defaults_in_bad_zips"], R["share_loans_bad_zips"], R["default_rate_other_zips"], R["zip_def_split"])
print(R["zip_states"])
print(rz)

pickle.dump(R, open("results.pkl", "wb"))
print("done")
for k in ["pct_paid", "corr_loan_inst", "home_counts", "grade_def", "top_titles", "top_titles_amt", "chi_state", "chi_zip",
          "state_rate_min", "state_rate_max", "zip_rate_min", "zip_rate_max", "auc", "auc_train", "ap", "t_f1", "t_f2",
          "rep_05", "rep_bal", "rep_f1", "rep_f2", "vif_with_installment", "vif_final", "prsq", "n_insig", "flag_rates",
          "flag_counts", "corr_target", "top_pairs", "corr_rate_grade_num", "auc_bal", "skl_coef_corr"]:
    print(k, R[k])
print(R["top_features"]); print(R["recall_targets"]); print(R["cost_rows"])
print(R["zip_table"]); print(R["state_table"].head(3)); print(R["state_table"].tail(3))
