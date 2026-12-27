import pickle, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan, linear_rainbow, het_goldfeldquandt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV, LassoCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 130, "axes.titlesize": 10,
                     "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8})
import os
os.makedirs("figs", exist_ok=True)
R = {}  # results container

# ---------------------------------------------------------------- load / clean
raw = pd.read_csv("Jamboree_Admission.csv")
R["raw_columns"] = list(raw.columns)
df = raw.copy()
df.columns = df.columns.str.strip()
df = df.rename(columns={"GRE Score": "GRE", "TOEFL Score": "TOEFL", "University Rating": "UnivRating",
                        "Chance of Admit": "Chance"})
R["head"] = df.head()
R["shape"] = df.shape
R["dtypes"] = df.dtypes.astype(str)
R["n_missing"] = int(df.isna().sum().sum())
R["n_dupes"] = int(df.drop(columns="Serial No.").duplicated().sum())
df = df.drop(columns="Serial No.")
R["describe"] = df.describe().T
R["nunique"] = df.nunique()

cont = ["GRE", "TOEFL", "CGPA", "Chance"]
cats = ["UnivRating", "SOP", "LOR", "Research"]
allc = ["GRE", "TOEFL", "UnivRating", "SOP", "LOR", "CGPA", "Research", "Chance"]
feats = ["GRE", "TOEFL", "UnivRating", "SOP", "LOR", "CGPA", "Research"]

# ---------------------------------------------------------------- univariate
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5))
for ax, c in zip(axs.ravel(), cont):
    sns.histplot(df[c], kde=True, ax=ax, color="#3b6ea5")
    ax.set_title(f"Distribution of {c}")
plt.tight_layout(); plt.savefig("figs/uni_cont.png"); plt.close()

fig, axs = plt.subplots(2, 2, figsize=(7.2, 5))
for ax, c in zip(axs.ravel(), cats):
    sns.countplot(x=df[c], ax=ax, color="#3b6ea5")
    ax.set_title(f"Count of {c}")
plt.tight_layout(); plt.savefig("figs/uni_cat.png"); plt.close()

fig, axs = plt.subplots(2, 4, figsize=(7.4, 4.4))
for ax, c in zip(axs.ravel(), allc):
    sns.boxplot(y=df[c], ax=ax, color="#9bbbd9")
    ax.set_title(c)
axs.ravel()[-1].set_visible(True)
plt.tight_layout(); plt.savefig("figs/box.png"); plt.close()

# outliers (IQR rule)
rows = []
for c in allc:
    q1, q3 = df[c].quantile([.25, .75]); iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    rows.append([c, round(lo, 3), round(hi, 3), int(((df[c] < lo) | (df[c] > hi)).sum())])
R["outliers"] = pd.DataFrame(rows, columns=["Variable", "Lower fence", "Upper fence", "# outliers"])

# ---------------------------------------------------------------- bivariate
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7))
for ax, c in zip(axs, ["GRE", "TOEFL", "CGPA"]):
    sns.regplot(x=df[c], y=df["Chance"], ax=ax, scatter_kws={"s": 8, "alpha": .5}, line_kws={"color": "crimson"})
    ax.set_title(f"{c} vs Chance of Admit")
plt.tight_layout(); plt.savefig("figs/bi_scatter.png"); plt.close()

fig, axs = plt.subplots(2, 2, figsize=(7.2, 5))
for ax, c in zip(axs.ravel(), cats):
    sns.boxplot(x=df[c], y=df["Chance"], ax=ax, color="#9bbbd9")
    ax.set_title(f"Chance of Admit by {c}")
plt.tight_layout(); plt.savefig("figs/bi_cat.png"); plt.close()

corr = df[allc].corr()
R["corr"] = corr
fig, ax = plt.subplots(figsize=(6.2, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax, annot_kws={"size": 8})
ax.set_title("Correlation matrix")
plt.tight_layout(); plt.savefig("figs/corr.png"); plt.close()

# ---------------------------------------------------------------- split
X = df[feats]; y = df["Chance"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
R["split"] = (len(Xtr), len(Xte))

# ---------------------------------------------------------------- VIF (iterative)
def vif_table(Xd):
    Xc = sm.add_constant(Xd)
    return pd.Series([variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])],
                     index=Xd.columns)

vif_steps = []
cols = list(feats)
while True:
    v = vif_table(Xtr[cols])
    vif_steps.append(v.round(2))
    if v.max() > 5:
        drop = v.idxmax(); cols.remove(drop)
        vif_steps[-1].name = f"drop {drop}"
    else:
        break
R["vif_first"] = vif_steps[0]
R["vif_kept"] = cols

# ---------------------------------------------------------------- helper
def metrics(model, Xa, ya, p):
    pred = model.predict(sm.add_constant(Xa, has_constant="add"))
    n = len(ya)
    r2 = r2_score(ya, pred)
    adj = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    return dict(MAE=mean_absolute_error(ya, pred), RMSE=np.sqrt(mean_squared_error(ya, pred)),
                R2=r2, AdjR2=adj)

# ---------------------------------------------------------------- Model A: full OLS
XA = sm.add_constant(Xtr[cols])
ols_full = sm.OLS(ytr, XA).fit()
R["ols_full_summary"] = ols_full.summary().as_text()
ci = ols_full.conf_int()
coef_full = pd.DataFrame({"coef": ols_full.params, "std err": ols_full.bse, "t": ols_full.tvalues,
                          "P>|t|": ols_full.pvalues, "CI low": ci[0], "CI high": ci[1]})
R["coef_full"] = coef_full
R["ols_full_stats"] = dict(R2=ols_full.rsquared, AdjR2=ols_full.rsquared_adj, F=ols_full.fvalue,
                           Fp=ols_full.f_pvalue, aic=ols_full.aic, bic=ols_full.bic, n=int(ols_full.nobs))
insig = [c for c in cols if ols_full.pvalues[c] > 0.05]
R["insignificant"] = insig

# standardized effects (change in Chance for +1 SD of feature)
sd = Xtr[cols].std()
std_eff = ols_full.params[cols] * sd
R["std_eff"] = std_eff.sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(6.2, 3.2))
s = std_eff.sort_values()
err = (ci.loc[s.index, 1] - ci.loc[s.index, 0]).values / 2 * sd[s.index].values
ax.barh(s.index, s.values, xerr=err, color="#3b6ea5", capsize=3)
ax.set_xlabel("Change in Chance of Admit for +1 SD of the feature (95% CI)")
ax.set_title("Relative importance of predictors (full OLS model)")
plt.tight_layout(); plt.savefig("figs/coef.png"); plt.close()

# ---------------------------------------------------------------- Model B: reduced OLS
cols_red = [c for c in cols if c not in insig]
XB = sm.add_constant(Xtr[cols_red])
ols_red = sm.OLS(ytr, XB).fit()
R["ols_red_summary"] = ols_red.summary().as_text()
ci_r = ols_red.conf_int()
R["coef_red"] = pd.DataFrame({"coef": ols_red.params, "std err": ols_red.bse, "t": ols_red.tvalues,
                              "P>|t|": ols_red.pvalues, "CI low": ci_r[0], "CI high": ci_r[1]})
R["cols_red"] = cols_red

# ---------------------------------------------------------------- Ridge / Lasso (standardised)
sc = StandardScaler().fit(Xtr[cols])
Ztr, Zte = sc.transform(Xtr[cols]), sc.transform(Xte[cols])
ridge = RidgeCV(alphas=np.logspace(-3, 3, 60), cv=5).fit(Ztr, ytr)
lasso = LassoCV(alphas=np.logspace(-5, -1, 60), cv=5, random_state=0, max_iter=50000).fit(Ztr, ytr)
ols_z = sm.OLS(ytr, sm.add_constant(pd.DataFrame(Ztr, columns=cols, index=Xtr.index))).fit()
R["reg_compare"] = pd.DataFrame({"OLS": ols_z.params[cols].values, "Ridge": ridge.coef_, "Lasso": lasso.coef_}, index=cols)
R["alphas"] = dict(ridge=float(ridge.alpha_), lasso=float(lasso.alpha_))


def skl_metrics(m, Za, ya, p):
    pred = m.predict(Za); n = len(ya); r2 = r2_score(ya, pred)
    return dict(MAE=mean_absolute_error(ya, pred), RMSE=np.sqrt(mean_squared_error(ya, pred)),
                R2=r2, AdjR2=1 - (1 - r2) * (n - 1) / (n - p - 1))

rows = {}
rows[("OLS full", "Train")] = metrics(ols_full, Xtr[cols], ytr, len(cols))
rows[("OLS full", "Test")] = metrics(ols_full, Xte[cols], yte, len(cols))
rows[("OLS reduced", "Train")] = metrics(ols_red, Xtr[cols_red], ytr, len(cols_red))
rows[("OLS reduced", "Test")] = metrics(ols_red, Xte[cols_red], yte, len(cols_red))
rows[("Ridge", "Train")] = skl_metrics(ridge, Ztr, ytr, len(cols))
rows[("Ridge", "Test")] = skl_metrics(ridge, Zte, yte, len(cols))
nz = int((lasso.coef_ != 0).sum())
rows[("Lasso", "Train")] = skl_metrics(lasso, Ztr, ytr, nz)
rows[("Lasso", "Test")] = skl_metrics(lasso, Zte, yte, nz)
R["metrics"] = pd.DataFrame(rows).T
R["lasso_nz"] = nz

# ---------------------------------------------------------------- choose final model
m_full, m_red = R["metrics"].loc[("OLS full", "Test")], R["metrics"].loc[("OLS reduced", "Test")]
FINAL = "reduced" if (m_red["AdjR2"] >= m_full["AdjR2"] - 0.002) else "full"
R["final"] = FINAL
fm, fcols = (ols_red, cols_red) if FINAL == "reduced" else (ols_full, cols)
R["final_cols"] = fcols

# ---------------------------------------------------------------- assumption tests (final model, train)
res = fm.resid; fit = fm.fittedvalues
Xfin = sm.add_constant(Xtr[fcols])
vif_final = vif_table(Xtr[fcols])
R["vif_final"] = vif_final.round(2)
A = {}
A["resid_mean_train"] = float(res.mean())
A["resid_mean_test"] = float((yte - fm.predict(sm.add_constant(Xte[fcols], has_constant="add"))).mean())
A["resid_std"] = float(res.std())
A["rainbow_stat"], A["rainbow_p"] = [float(v) for v in linear_rainbow(fm)]
bp = het_breuschpagan(res, Xfin)
A["bp_lm"], A["bp_p"] = float(bp[0]), float(bp[1])
order = np.argsort(fit.values)
gq = het_goldfeldquandt(ytr.values[order], Xfin.values[order], drop=0.2, alternative="two-sided")
A["gq_f"], A["gq_p"] = float(gq[0]), float(gq[1])
sw = stats.shapiro(res); A["sw_stat"], A["sw_p"] = float(sw[0]), float(sw[1])
jb = stats.jarque_bera(res); A["jb_stat"], A["jb_p"] = float(jb[0]), float(jb[1])
A["skew"], A["kurt"] = float(stats.skew(res)), float(stats.kurtosis(res))
A["dw"] = float(sm.stats.durbin_watson(res))
infl = fm.get_influence()
cook = infl.cooks_distance[0]
A["cook_max"] = float(cook.max()); A["cook_gt1"] = int((cook > 1).sum())
A["cook_gt4n"] = int((cook > 4 / len(res)).sum())
R["assump"] = A

fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.2))
axs[0].scatter(fit, res, s=10, alpha=.55, color="#3b6ea5")
axs[0].axhline(0, color="crimson")
lw = sm.nonparametric.lowess(res, fit, frac=.4)
axs[0].plot(lw[:, 0], lw[:, 1], color="orange", lw=2, label="LOWESS")
axs[0].set_xlabel("Fitted values"); axs[0].set_ylabel("Residuals"); axs[0].set_title("Residuals vs fitted"); axs[0].legend()
axs[1].scatter(fit, np.sqrt(np.abs(res / res.std())), s=10, alpha=.55, color="#3b6ea5")
lw2 = sm.nonparametric.lowess(np.sqrt(np.abs(res / res.std())), fit, frac=.4)
axs[1].plot(lw2[:, 0], lw2[:, 1], color="orange", lw=2)
axs[1].set_xlabel("Fitted values"); axs[1].set_ylabel(r"$\sqrt{|standardised\ residual|}$"); axs[1].set_title("Scale-location")
plt.tight_layout(); plt.savefig("figs/resid_fit.png"); plt.close()

fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.2))
sns.histplot(res, kde=True, ax=axs[0], color="#3b6ea5"); axs[0].set_title("Distribution of residuals")
sm.qqplot(res, line="s", ax=axs[1], markersize=3); axs[1].set_title("Normal Q-Q plot of residuals")
plt.tight_layout(); plt.savefig("figs/resid_norm.png"); plt.close()

pred_te = fm.predict(sm.add_constant(Xte[fcols], has_constant="add"))
fig, ax = plt.subplots(figsize=(4.4, 4))
ax.scatter(yte, pred_te, s=14, alpha=.65, color="#3b6ea5")
lim = [min(yte.min(), pred_te.min()) - .02, max(yte.max(), pred_te.max()) + .02]
ax.plot(lim, lim, color="crimson"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Actual Chance of Admit"); ax.set_ylabel("Predicted"); ax.set_title("Test set: predicted vs actual")
plt.tight_layout(); plt.savefig("figs/pred_actual.png"); plt.close()

R["coef_final"] = pd.DataFrame({"coef": fm.params, "std err": fm.bse, "t": fm.tvalues, "P>|t|": fm.pvalues,
                                "CI low": fm.conf_int()[0], "CI high": fm.conf_int()[1]})
R["n_pred_test_gt1"] = int((pred_te > 1).sum())
R["max_pred_test"] = float(pred_te.max())
# ---- extra checks: robust SEs, spread of residuals by fitted tercile, logit-target variant
hc3 = sm.OLS(ytr, Xfin).fit(cov_type="HC3")
R["hc3"] = pd.DataFrame({"coef": hc3.params, "HC3 std err": hc3.bse, "P>|z|": hc3.pvalues})
terc = pd.qcut(fit, 3, labels=["Low fitted", "Mid fitted", "High fitted"])
R["resid_by_tercile"] = res.groupby(terc).std()
R["std_eff_final"] = (fm.params[fcols] * Xtr[fcols].std()).sort_values(ascending=False)
lt = np.log(ytr / (1 - ytr))
ml = sm.OLS(lt, Xfin).fit()
inv = lambda z: 1 / (1 + np.exp(-z))
ptr_l, pte_l = inv(ml.fittedvalues), inv(ml.predict(sm.add_constant(Xte[fcols], has_constant="add")))
def _m(yv, pv, k):
    n = len(yv); r2 = r2_score(yv, pv)
    return dict(MAE=mean_absolute_error(yv, pv), RMSE=np.sqrt(mean_squared_error(yv, pv)), R2=r2,
                AdjR2=1 - (1 - r2) * (n - 1) / (n - k - 1))
R["logit_metrics"] = pd.DataFrame({"Train": _m(ytr, ptr_l, len(fcols)), "Test": _m(yte, pte_l, len(fcols))}).T
R["logit_diag"] = dict(bp_p=float(het_breuschpagan(ml.resid, Xfin)[1]), sw_p=float(stats.shapiro(ml.resid)[1]),
                       skew=float(stats.skew(ml.resid)), kurt=float(stats.kurtosis(ml.resid)))
R["sd_feats"] = Xtr[fcols].std()
pickle.dump(R, open("results.pkl", "wb"))

# ---------------------------------------------------------------- console summary
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
print("shape", R["shape"], "missing", R["n_missing"], "dupes", R["n_dupes"], "split", R["split"])
print(R["describe"].round(3))
print(R["outliers"])
print(corr["Chance"].round(3))
print("VIF first:\n", R["vif_first"], "\nkept", cols)
print(ols_full.summary())
print("insignificant:", insig)
print("std effects:\n", R["std_eff"].round(4))
print(ols_red.summary().tables[0]); print(R["coef_red"].round(4))
print(R["reg_compare"].round(4), R["alphas"], "lasso nonzero", nz)
print(R["metrics"].round(4))
print("FINAL", FINAL, fcols)
for k, v in A.items(): print(k, round(v, 5))
print("pred >1 test:", R["n_pred_test_gt1"], R["max_pred_test"])
