import pickle, time, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score, roc_curve, f1_score,
                             precision_score, recall_score, accuracy_score)
from sklearn.inspection import permutation_importance
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTENC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", font_scale=0.9)
BLUE, RED, GREY, GREEN = "#2f5d8c", "#c0392b", "#8a99a8", "#2e8b57"
SEED = 42
R = {}

raw = pd.read_csv("data.csv").drop(columns="Unnamed: 0")
R["raw_shape"] = raw.shape
R["dtypes"] = raw.dtypes.astype(str).to_dict()
R["missing"] = raw.isna().sum()[raw.isna().sum() > 0].to_dict()
R["dups"] = int(raw.duplicated().sum())
R["n_drivers"] = int(raw["Driver_ID"].nunique())
R["describe_raw"] = raw.describe().T

# ---------------- dates ----------------
df = raw.copy()
df["rep"] = pd.to_datetime(df["MMM-YY"], format="%m/%d/%y")
df["doj"] = pd.to_datetime(df["Dateofjoining"], format="%d/%m/%y")
df["lwd"] = pd.to_datetime(df["LastWorkingDate"], format="%d/%m/%y")
R["rep_range"] = (df["rep"].min(), df["rep"].max())
R["doj_range"] = (df["doj"].min(), df["doj"].max())
R["lwd_range"] = (df["lwd"].min(), df["lwd"].max())
df = df.sort_values(["Driver_ID", "rep"]).reset_index(drop=True)
R["rows_per_driver"] = df.groupby("Driver_ID").size().describe().to_dict()
R["tbv_neg_rows"] = int((df["Total Business Value"] < 0).sum()); R["tbv_zero_rows"] = int((df["Total Business Value"] == 0).sum())
R["rating_counts"] = df["Quarterly Rating"].value_counts().sort_index().to_dict()
R["rows_before_join"] = int((df["rep"] < df["doj"].dt.to_period("M").dt.to_timestamp()).sum())

# ---------------- KNN imputation (row level, numeric features only) ----------------
num_cols = ["Age", "Gender", "Education_Level", "Income", "Joining Designation", "Grade", "Total Business Value", "Quarterly Rating"]
sc0 = StandardScaler()
Z = pd.DataFrame(sc0.fit_transform(df[num_cols]), columns=num_cols, index=df.index)  # NaN-aware scaling
imp = KNNImputer(n_neighbors=5, weights="distance")
Zi = pd.DataFrame(imp.fit_transform(Z), columns=num_cols, index=df.index)
Xi = pd.DataFrame(sc0.inverse_transform(Zi), columns=num_cols, index=df.index)
df_imp = df.copy()
df_imp["Age_raw"] = df["Age"]; df_imp["Gender_raw"] = df["Gender"]
df_imp["Age"] = Xi["Age"].round(); df_imp["Gender"] = Xi["Gender"].round().clip(0, 1)

# validation: hide known values, impute, compare with truth (and with a median fill)
rng = np.random.RandomState(0)
known_age = df.index[df["Age"].notna()]; known_gen = df.index[df["Gender"].notna()]
va = rng.choice(known_age, 600, replace=False); vg = rng.choice(known_gen, 600, replace=False)
Zv = Z.copy(); Zv.loc[va, "Age"] = np.nan; Zv.loc[vg, "Gender"] = np.nan
Zvi = pd.DataFrame(KNNImputer(n_neighbors=5, weights="distance").fit_transform(Zv), columns=num_cols, index=df.index)
Xv = pd.DataFrame(sc0.inverse_transform(Zvi), columns=num_cols, index=df.index)
R["knn_val_age_mae"] = float((Xv.loc[va, "Age"].round() - df.loc[va, "Age"]).abs().mean())
R["knn_val_age_median_mae"] = float((df["Age"].median() - df.loc[va, "Age"]).abs().mean())
R["knn_val_gender_acc"] = float((Xv.loc[vg, "Gender"].round().clip(0, 1) == df.loc[vg, "Gender"]).mean())
R["knn_val_gender_mode_acc"] = float((df["Gender"].mode()[0] == df.loc[vg, "Gender"]).mean())
# agreement with the driver's own other rows
own_age = df.groupby("Driver_ID")["Age"].transform("median")
miss_a = df["Age"].isna()
R["knn_age_vs_own_mae"] = float((df_imp.loc[miss_a, "Age"] - own_age[miss_a]).abs().mean())
R["age_missing_with_other_rows"] = float((own_age[miss_a].notna()).mean())
own_gen = df.groupby("Driver_ID")["Gender"].transform(lambda s: s.dropna().mean() if s.notna().any() else np.nan)
miss_g = df["Gender"].isna()
R["knn_gender_vs_own_acc"] = float((df_imp.loc[miss_g, "Gender"] == own_gen[miss_g].round()).mean())
R["miss_counts_after"] = int(df_imp[["Age", "Gender"]].isna().sum().sum())

# ---------------- aggregation to one row per driver ----------------
g = df_imp.groupby("Driver_ID")
first = g.first(); last = g.last()
d = pd.DataFrame(index=first.index)
d["Age"] = g["Age"].median().round()
d["Gender"] = g["Gender"].mean().round()
d["City"] = first["City"]
d["Education_Level"] = first["Education_Level"]
d["Joining_Designation"] = first["Joining Designation"]
d["Grade"] = last["Grade"]
d["Income"] = last["Income"]
d["Income_first"] = first["Income"]
d["TBV_sum"] = g["Total Business Value"].sum()
d["months_reported"] = g.size()
d["TBV_mean"] = d["TBV_sum"] / d["months_reported"]
d["zero_biz_share"] = g["Total Business Value"].apply(lambda s: (s <= 0).mean())
d["Rating_first"] = first["Quarterly Rating"]
d["Rating"] = last["Quarterly Rating"]
d["Rating_mean"] = g["Quarterly Rating"].mean()
d["Grade_first"] = first["Grade"]
d["join_year"] = first["doj"].dt.year
d["join_month"] = first["doj"].dt.month
d["LastWorkingDate"] = g["lwd"].max()
d["target"] = d["LastWorkingDate"].notna().astype(int)
d["rating_up"] = (d["Rating"] > d["Rating_first"]).astype(int)
d["income_up"] = (d["Income"] > d["Income_first"]).astype(int)
d["grade_up"] = (d["Grade"] > d["Grade_first"]).astype(int)
R["agg_shape"] = d.shape
R["target_counts"] = d["target"].value_counts().to_dict()
R["target_pct"] = (d["target"].value_counts(normalize=True) * 100).round(2).to_dict()
R["flag_counts"] = {c: int(d[c].sum()) for c in ["rating_up", "income_up", "grade_up"]}
R["flag_attr"] = {c: (float(d.loc[d[c] == 1, "target"].mean() * 100), float(d.loc[d[c] == 0, "target"].mean() * 100)) for c in ["rating_up", "income_up", "grade_up"]}
R["income_changers"] = int((d["Income"] != d["Income_first"]).sum()); R["income_down"] = int((d["Income"] < d["Income_first"]).sum())
R["rating_changers"] = int((d["Rating"] != d["Rating_first"]).sum())
R["stayers_last_report"] = float((g["rep"].max()[d["target"] == 0] == pd.Timestamp("2020-12-01")).mean())
R["leavers_last_report_dist"] = g["rep"].max()[d["target"] == 1].dt.year.value_counts().to_dict()
R["describe_agg"] = d[["Age", "Income", "TBV_sum", "TBV_mean", "months_reported", "zero_biz_share", "Rating", "Grade", "join_year"]].describe().T
R["city_n"] = int(d["City"].nunique())

# attrition rates
def rate(col): return (d.groupby(col)["target"].mean() * 100).round(1)
R["rate_gender"] = rate("Gender").to_dict(); R["rate_edu"] = rate("Education_Level").to_dict()
R["rate_desig"] = rate("Joining_Designation").to_dict(); R["rate_grade"] = rate("Grade").to_dict()
R["rate_rating"] = rate("Rating").to_dict(); R["rate_year"] = rate("join_year").to_dict()
cr = d.groupby("City")["target"].agg(["mean", "count"]); cr["mean"] *= 100
R["city_rate"] = cr.sort_values("mean")
R["rating_counts_driver"] = d["Rating"].value_counts().sort_index().to_dict()
R["gender_counts"] = d["Gender"].value_counts().to_dict(); R["edu_counts"] = d["Education_Level"].value_counts().sort_index().to_dict()
R["desig_counts"] = d["Joining_Designation"].value_counts().sort_index().to_dict(); R["grade_counts"] = d["Grade"].value_counts().sort_index().to_dict()
R["med_by_target"] = d.groupby("target")[["Age", "Income", "TBV_mean", "months_reported", "zero_biz_share", "Rating_mean"]].median()
R["mean_by_target"] = d.groupby("target")[["Age", "Income", "TBV_mean", "months_reported", "zero_biz_share", "Rating_mean"]].mean()
out = {}
for c in ["Age", "Income", "TBV_mean", "months_reported"]:
    x = d[c]; q1, q3 = x.quantile([.25, .75]); i = q3 - q1
    out[c] = (float(q1 - 1.5 * i), float(q3 + 1.5 * i), int(((x < q1 - 1.5 * i) | (x > q3 + 1.5 * i)).sum()), float(x.max()))
R["outliers"] = out
R["tbv_neg_drivers"] = int((g["Total Business Value"].min() < 0).sum())
R["skew"] = {c: float(d[c].skew()) for c in ["Age", "Income", "TBV_sum", "TBV_mean", "months_reported"]}

# ---------------- EDA figures ----------------
fig, ax = plt.subplots(figsize=(4.4, 3))
vc = d["target"].value_counts().sort_index()
bars = ax.bar(["Stayed (0)", "Left (1)"], vc.values, color=[BLUE, RED])
for b_, v in zip(bars, vc.values): ax.text(b_.get_x() + b_.get_width() / 2, v, f"{v:,}\n({v / len(d) * 100:.1f}%)", ha="center", va="bottom", fontsize=8)
ax.set_ylim(0, vc.max() * 1.22); ax.set_ylabel("Drivers"); ax.set_title("Target: driver left the company")
fig.tight_layout(); fig.savefig("figs/target.png", dpi=170); plt.close(fig)

fig, axes = plt.subplots(2, 3, figsize=(9, 5.4))
for ax, (c, lab) in zip(axes.ravel(), [("Age", "Age (years)"), ("Income", "Monthly income (latest)"), ("TBV_mean", "Avg monthly business (trimmed)"),
                                        ("months_reported", "Months reported"), ("zero_biz_share", "Share of months with no business"), ("join_year", "Joining year")]):
    x = d[c]
    if c == "TBV_mean": x = x[x <= x.quantile(0.99)]
    sns.histplot(x, bins=min(40, max(8, x.nunique())), color=BLUE, ax=ax); ax.set_xlabel(lab); ax.set_ylabel("")
fig.tight_layout(); fig.savefig("figs/uni_num.png", dpi=170); plt.close(fig)

fig, axes = plt.subplots(2, 4, figsize=(9.4, 5))
for ax, (c, t) in zip(axes.ravel(), [("Gender", "Gender (0 male, 1 female)"), ("Education_Level", "Education level"), ("Joining_Designation", "Joining designation"),
                                      ("Grade", "Grade (latest)"), ("Rating", "Quarterly rating (latest)"), ("rating_up", "Rating increased"),
                                      ("income_up", "Income increased"), ("grade_up", "Grade increased")]):
    vc2 = d[c].value_counts().sort_index(); ax.bar([str(int(i)) for i in vc2.index], vc2.values, color=BLUE); ax.set_title(t, fontsize=8.5)
fig.tight_layout(); fig.savefig("figs/uni_cat.png", dpi=170); plt.close(fig)

fig, ax = plt.subplots(figsize=(8.6, 3.1))
cs = R["city_rate"].sort_index(key=lambda s: s.str[1:].astype(int))
ax.bar(cs.index, cs["count"], color=BLUE); ax.set_title("Drivers per city code", fontsize=9); ax.tick_params(axis="x", labelsize=6.5, rotation=90)
fig.tight_layout(); fig.savefig("figs/city_count.png", dpi=170); plt.close(fig)

# attrition rates by category
base = d["target"].mean() * 100
fig, axes = plt.subplots(2, 4, figsize=(9.6, 5))
for ax, (c, t) in zip(axes.ravel(), [("Gender", "Gender"), ("Education_Level", "Education"), ("Joining_Designation", "Joining designation"), ("Grade", "Grade"),
                                      ("Rating", "Latest quarterly rating"), ("rating_up", "Rating increased"), ("income_up", "Income increased"), ("join_year", "Joining year")]):
    r = d.groupby(c)["target"].mean() * 100
    labs = [("'" + str(int(i))[-2:]) if c == "join_year" else str(int(i)) for i in r.index]
    ax.bar(labs, r.values, color=BLUE); ax.axhline(base, color=RED, ls="--", lw=1); ax.set_title(f"Left (%) by {t}", fontsize=8); ax.set_ylim(0, 100)
fig.tight_layout(); fig.savefig("figs/bi_cat.png", dpi=170); plt.close(fig)

fig, ax = plt.subplots(figsize=(8.6, 3.1))
ax.bar(cs.index, cs["mean"], color=BLUE); ax.axhline(base, color=RED, ls="--", lw=1); ax.tick_params(axis="x", labelsize=6.5, rotation=90)
ax.set_title("Share of drivers who left, by city code (dashed = overall)", fontsize=9)
fig.tight_layout(); fig.savefig("figs/bi_city.png", dpi=170); plt.close(fig)
R["city_rate_min"] = (cs["mean"].idxmin(), float(cs["mean"].min())); R["city_rate_max"] = (cs["mean"].idxmax(), float(cs["mean"].max()))
big = cs[cs["count"] >= 50]; R["city_big_range"] = (float(big["mean"].min()), float(big["mean"].max()), len(big))

fig, axes = plt.subplots(1, 5, figsize=(9.6, 3.0))
for ax, c in zip(axes, ["Age", "Income", "TBV_mean", "months_reported", "zero_biz_share"]):
    dd = d[["target", c]].copy(); dd["status"] = dd["target"].map({0: "Stayed", 1: "Left"})
    if c == "TBV_mean": ax.set_ylim(dd[c].quantile(0.01), dd[c].quantile(0.99))
    sns.boxplot(data=dd, x="status", y=c, order=["Stayed", "Left"], palette=[BLUE, RED], fliersize=1.5, ax=ax); ax.set_xlabel(""); ax.set_title(c, fontsize=8.5)
fig.tight_layout(); fig.savefig("figs/bi_box.png", dpi=170); plt.close(fig)

# time trends
mm = df.groupby("rep")["Driver_ID"].nunique()
ld = d["LastWorkingDate"].dropna().dt.to_period("M").dt.to_timestamp().value_counts().sort_index()
jd = d.assign(j=pd.to_datetime(dict(year=d.join_year, month=d.join_month, day=1)))["j"]
jd = jd[jd >= "2018-01-01"].value_counts().sort_index()
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3))
axes[0].plot(mm.index, mm.values, color=BLUE, marker="o", ms=3); axes[0].set_title("Drivers reporting each month", fontsize=9)
axes[1].plot(ld.index, ld.values, color=RED, marker="o", ms=3, label="Last working month"); axes[1].plot(jd.index, jd.values, color=GREEN, marker="o", ms=3, label="Joining month (2018 on)")
axes[1].legend(fontsize=7); axes[1].set_title("Leavers and joiners per month", fontsize=9)
for ax in axes: ax.tick_params(axis="x", labelsize=7, rotation=30)
fig.tight_layout(); fig.savefig("figs/trend.png", dpi=170); plt.close(fig)
R["monthly_reporting"] = mm.to_dict(); R["lwd_by_year"] = d["LastWorkingDate"].dropna().dt.year.value_counts().to_dict()

# correlation
cnum = ["Age", "Gender", "Education_Level", "Joining_Designation", "Grade", "Income", "TBV_mean", "TBV_sum", "months_reported", "zero_biz_share",
        "Rating", "rating_up", "income_up", "grade_up", "join_year", "target"]
cm = d[cnum].corr(); R["corr"] = cm
fig, ax = plt.subplots(figsize=(8.2, 6.6))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot_kws={"size": 6.3}, cbar_kws={"shrink": 0.8}, ax=ax)
ax.tick_params(labelsize=7.5); fig.tight_layout(); fig.savefig("figs/corr.png", dpi=170); plt.close(fig)
pairs = cm.abs().where(np.triu(np.ones(cm.shape, bool), 1)).stack().sort_values(ascending=False)
R["top_pairs"] = [(a, b_, float(cm.loc[a, b_])) for (a, b_), _ in pairs.head(8).items()]
R["corr_target"] = cm["target"].drop("target").sort_values(key=abs, ascending=False).round(3).to_dict()

# ---------------- modelling data ----------------
cat_cols = ["City", "Education_Level", "Joining_Designation"]
base_num = ["Age", "Income", "TBV_mean", "zero_biz_share", "Rating", "Grade", "join_year"]
bin_cols = ["Gender", "rating_up", "income_up", "grade_up"]
leak_num = ["months_reported", "TBV_sum"]
def make_X(extra_num=()):
    X = pd.concat([d[base_num + list(extra_num)], d[bin_cols],
                   pd.get_dummies(d[cat_cols].astype(str), prefix=["City", "Edu", "Desig"], drop_first=True, dtype=int)], axis=1)
    return X.astype(float)
X = make_X(); y = d["target"]
num_idx = list(range(len(base_num)))
bin_mask = np.array([False] * len(base_num) + [True] * (X.shape[1] - len(base_num)))
R["n_feats"] = X.shape[1]; R["feat_names"] = list(X.columns)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
R["split"] = (len(Xtr), len(Xte), float(ytr.mean() * 100), float(yte.mean() * 100))
R["train_counts"] = ytr.value_counts().to_dict()

def pipe(clf, smote=True, n_num=len(base_num), mask=bin_mask):
    pre = ColumnTransformer([("num", StandardScaler(), list(range(n_num)))], remainder="passthrough")
    steps = [("pre", pre)]
    if smote:
        m2 = np.array([False] * n_num + [True] * (len(mask) - n_num))
        steps.append(("smote", SMOTENC(categorical_features=[int(i) for i in np.where(m2)[0]], random_state=SEED, k_neighbors=5)))
    steps.append(("clf", clf)); return ImbPipeline(steps)

cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
spaces = {
    "Random Forest": (RandomForestClassifier(random_state=SEED, n_jobs=1),
        {"clf__n_estimators": [150, 250, 400], "clf__max_depth": [4, 6, 8, 12, None], "clf__min_samples_leaf": [1, 2, 5, 10],
         "clf__max_features": ["sqrt", 0.3, 0.5]}),
    "Gradient Boosting": (GradientBoostingClassifier(random_state=SEED),
        {"clf__n_estimators": [100, 200, 300], "clf__learning_rate": [0.03, 0.05, 0.1], "clf__max_depth": [2, 3, 4],
         "clf__subsample": [0.7, 0.85, 1.0], "clf__min_samples_leaf": [1, 5, 10]}),
    "XGBoost": (XGBClassifier(random_state=SEED, n_jobs=1, eval_metric="logloss", tree_method="hist"),
        {"clf__n_estimators": [100, 200, 300], "clf__learning_rate": [0.03, 0.05, 0.1], "clf__max_depth": [2, 3, 4, 6],
         "clf__subsample": [0.7, 0.85, 1.0], "clf__colsample_bytree": [0.5, 0.7, 1.0], "clf__min_child_weight": [1, 3, 5],
         "clf__reg_lambda": [1, 5, 10]}),
}
# reference model
lr = pipe(LogisticRegression(max_iter=2000)); t = time.time(); lr.fit(Xtr, ytr)
R["lr_cv_auc"] = cross_val_score(pipe(LogisticRegression(max_iter=2000)), Xtr, ytr, cv=cv, scoring="roc_auc", n_jobs=2)
# default (untuned) versions for before/after
default_models = {"Random Forest": RandomForestClassifier(random_state=SEED), "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
                  "XGBoost": XGBClassifier(random_state=SEED, eval_metric="logloss")}

def evaluate(name, model, Xa, ya):
    p = model.predict_proba(Xa)[:, 1]; yh = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(ya, yh).ravel()
    return dict(auc=float(roc_auc_score(ya, p)), acc=float(accuracy_score(ya, yh)), f1=float(f1_score(ya, yh)), precision=float(precision_score(ya, yh)),
                recall=float(recall_score(ya, yh)), spec=float(tn / (tn + fp)), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                f1_stay=float(f1_score(ya, yh, pos_label=0)), prec_stay=float(precision_score(ya, yh, pos_label=0)), rec_stay=float(recall_score(ya, yh, pos_label=0)), p=p)

R["tuning"] = {}; R["fitted"] = {}; R["test"] = {}; R["default"] = {}; R["nosmote"] = {}; R["cr"] = {}
best_models = {}
for name, (clf, space) in spaces.items():
    t = time.time()
    rs = RandomizedSearchCV(pipe(clf), space, n_iter=25, cv=cv, scoring="roc_auc", random_state=SEED, n_jobs=2, refit=True)
    rs.fit(Xtr, ytr)
    R["tuning"][name] = dict(best_params={k.replace("clf__", ""): v for k, v in rs.best_params_.items()}, cv_auc=float(rs.best_score_),
                            cv_std=float(rs.cv_results_["std_test_score"][rs.best_index_]), secs=time.time() - t, n_iter=25)
    best_models[name] = rs.best_estimator_
    ev = evaluate(name, rs.best_estimator_, Xte, yte); R["test"][name] = ev
    R["cr"][name] = classification_report(yte, (ev["p"] >= 0.5).astype(int), target_names=["Stayed", "Left"], output_dict=True)
    # untuned, no SMOTE default
    dm = pipe(default_models[name], smote=False); dm.fit(Xtr, ytr); R["default"][name] = evaluate(name, dm, Xte, yte)
    # tuned params but without SMOTE
    bp = {k.replace("clf__", ""): v for k, v in rs.best_params_.items()}
    from sklearn.base import clone
    c2 = clone(clf).set_params(**bp); ns = pipe(c2, smote=False); ns.fit(Xtr, ytr); R["nosmote"][name] = evaluate(name, ns, Xte, yte)
    print(name, R["tuning"][name]["cv_auc"], ev["auc"], ev["f1"], time.time() - t, flush=True)
ev = evaluate("LR", lr, Xte, yte); R["test"]["Logistic Regression"] = ev
R["cr"]["Logistic Regression"] = classification_report(yte, (ev["p"] >= 0.5).astype(int), target_names=["Stayed", "Left"], output_dict=True)
R["tuning"]["Logistic Regression"] = dict(best_params={}, cv_auc=float(R["lr_cv_auc"].mean()), cv_std=float(R["lr_cv_auc"].std()), secs=0, n_iter=0)

# pick best boosting and bagging for headline
R["best_name"] = max(["Random Forest", "Gradient Boosting", "XGBoost"], key=lambda n: R["tuning"][n]["cv_auc"])
R["best_boost"] = max(["Gradient Boosting", "XGBoost"], key=lambda n: R["tuning"][n]["cv_auc"])

# bootstrap CI on test AUC for each
brng = np.random.RandomState(1); yt = yte.values
for n in ["Random Forest", "Gradient Boosting", "XGBoost", "Logistic Regression"]:
    p = R["test"][n]["p"]; aucs = []
    for _ in range(1000):
        i = brng.randint(0, len(yt), len(yt))
        if len(np.unique(yt[i])) > 1: aucs.append(roc_auc_score(yt[i], p[i]))
    R["test"][n]["auc_ci"] = (float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5)))

# ---------------- figures: ROC, confusion, importances ----------------
fig, ax = plt.subplots(figsize=(5.2, 4.3))
cols = {"Random Forest": BLUE, "Gradient Boosting": GREEN, "XGBoost": RED, "Logistic Regression": GREY}
for n, c in cols.items():
    f_, t_, _ = roc_curve(yte, R["test"][n]["p"]); ax.plot(f_, t_, color=c, lw=2 if n != "Logistic Regression" else 1.3, ls="-" if n != "Logistic Regression" else "--",
                                                          label=f"{n} (AUC {R['test'][n]['auc']:.3f})")
ax.plot([0, 1], [0, 1], color="#bbb", ls=":", label="Random"); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_title("ROC curves (test set)")
ax.legend(fontsize=7.5, loc="lower right"); fig.tight_layout(); fig.savefig("figs/roc.png", dpi=170); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.0))
for ax, n in zip(axes, ["Random Forest", "Gradient Boosting", "XGBoost"]):
    e = R["test"][n]; cmx = np.array([[e["tn"], e["fp"]], [e["fn"], e["tp"]]])
    sns.heatmap(cmx, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax, xticklabels=["Pred stayed", "Pred left"], yticklabels=["Actual stayed", "Actual left"], annot_kws={"size": 9})
    ax.set_title(n, fontsize=8.5); ax.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig("figs/confusion.png", dpi=170); plt.close(fig)

bm = best_models[R["best_name"]]
pi = permutation_importance(bm, Xte, yte, scoring="roc_auc", n_repeats=15, random_state=SEED, n_jobs=1)
imp = pd.DataFrame({"mean": pi.importances_mean, "std": pi.importances_std}, index=Xte.columns).sort_values("mean", ascending=False)
R["perm_imp"] = imp.head(12)
fi = pd.Series(best_models["Random Forest"].named_steps["clf"].feature_importances_, index=Xte.columns).sort_values(ascending=False)
R["rf_imp"] = fi.head(10)
xi = pd.Series(best_models["XGBoost"].named_steps["clf"].feature_importances_, index=Xte.columns).sort_values(ascending=False)
R["xgb_imp"] = xi.head(10)
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))
top = fi.head(10)[::-1]; axes[0].barh(top.index, top.values, color=BLUE); axes[0].set_title("Random Forest importance", fontsize=9)
top = xi.head(10)[::-1]; axes[1].barh(top.index, top.values, color=RED); axes[1].set_title("XGBoost importance", fontsize=9)
for ax in axes: ax.tick_params(labelsize=7.5)
fig.tight_layout(); fig.savefig("figs/importance.png", dpi=170); plt.close(fig)
fig, ax = plt.subplots(figsize=(5.4, 3.8))
t2 = imp.head(10)[::-1]; ax.barh(t2.index, t2["mean"], xerr=t2["std"], color=GREEN, error_kw=dict(lw=0.8)); ax.set_xlabel("Drop in test AUC when the feature is shuffled")
ax.set_title(f"Permutation importance ({R['best_name']})", fontsize=9); ax.tick_params(labelsize=7.5)
fig.tight_layout(); fig.savefig("figs/perm.png", dpi=170); plt.close(fig)

# ---------------- sensitivity: tenure / duration features ----------------
Xl = make_X(leak_num)
Xltr, Xlte = Xl.loc[Xtr.index], Xl.loc[Xte.index]
from sklearn.base import clone
bp = R["tuning"][R["best_boost"]]["best_params"]
cl = {"Random Forest": RandomForestClassifier(random_state=SEED), "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
      "XGBoost": XGBClassifier(random_state=SEED, eval_metric="logloss", n_jobs=1)}[R["best_boost"]].set_params(**bp)
nn = len(base_num) + len(leak_num)
mk = np.array([False] * nn + [True] * (Xl.shape[1] - nn))
pl = pipe(cl, n_num=nn, mask=mk); pl.fit(Xltr, ytr); R["leak_eval"] = evaluate("leak", pl, Xlte, yte)
R["leak_importance"] = pd.Series(pl.named_steps["clf"].feature_importances_, index=Xl.columns).sort_values(ascending=False).head(5)
# no-engineered-flags sensitivity (are the three flags driving results?)
dropf = [c for c in X.columns if c not in ["rating_up", "income_up", "grade_up"]]
Xf = X[dropf]; bin2 = np.array([False] * len(base_num) + [True] * (len(dropf) - len(base_num)))
pf = pipe(clone(cl) if False else cl, mask=bin2); pf.fit(Xf.loc[Xtr.index], ytr); R["noflag_eval"] = evaluate("noflag", pf, Xf.loc[Xte.index], yte)
# permutation/ablation of the strongest single feature
print("sens", R["leak_eval"]["auc"], R["noflag_eval"]["auc"])

# partial look: attrition by quarterly-rating & income-up combination
R["combo"] = (d.groupby(["rating_up", "income_up"])["target"].agg(["mean", "count"]).assign(mean=lambda x: x["mean"] * 100)).round(1)
R["income_bands"] = (d.assign(b=pd.qcut(d["Income"], 4)).groupby("b")["target"].mean() * 100).round(1)
R["income_band_edges"] = [str(i) for i in pd.qcut(d["Income"], 4).cat.categories]
R["tbvmean_bands"] = (d.assign(b=pd.qcut(d["TBV_mean"], 4)).groupby("b")["target"].mean() * 100).round(1)
R["tbvmean_edges"] = [str(i) for i in pd.qcut(d["TBV_mean"], 4).cat.categories]

d.to_csv("driver_level.csv")
pickle.dump(R, open("results.pkl", "wb"))
print("done")
