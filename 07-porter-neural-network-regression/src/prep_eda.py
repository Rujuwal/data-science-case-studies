"""Porter delivery time: import, structure, cleaning, feature engineering, EDA, outlier removal.
Input: data_2.csv in the current folder. Writes clean.pkl, eda_results.pkl and figures in figs/."""
import os, pickle
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns

os.makedirs("figs", exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=0.9)
BLUE, RED, GREY, GREEN, ORANGE = "#2f5d8c", "#c0392b", "#8a99a8", "#2e8b57", "#e08e2b"
R = {}

# ----------------------------------------------------------------------------- 1 import and structure
raw = pd.read_csv("data_2.csv")
R["shape"] = raw.shape; R["dtypes"] = raw.dtypes.astype(str).to_dict(); R["nulls"] = raw.isna().sum().to_dict(); R["dups"] = int(raw.duplicated().sum())
R["describe_raw"] = raw.describe().T
df = raw.copy()
df["created_at"] = pd.to_datetime(df["created_at"]); df["actual_delivery_time"] = pd.to_datetime(df["actual_delivery_time"])
R["date_range"] = (df.created_at.min(), df.created_at.max())

# ----------------------------------------------------------------------------- 2 target and datetime features
delta = df["actual_delivery_time"] - df["created_at"]                      # a pandas Timedelta series
R["delta_type"] = str(type(delta.iloc[0]).__name__)
df["delivery_minutes"] = delta.dt.total_seconds() / 60
df["hour"] = df["created_at"].dt.hour; df["dayofweek"] = df["created_at"].dt.dayofweek; df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
df["day_of_month"] = df["created_at"].dt.day
R["target_desc"] = df["delivery_minutes"].describe(); R["target_q"] = df["delivery_minutes"].quantile([.001, .01, .05, .25, .5, .75, .95, .99, .999])

# ----------------------------------------------------------------------------- 3 data quality rules (impossible values)
n0 = len(df)
rules = {
    "negative onshift partners": df.total_onshift_dashers < 0,
    "negative busy partners": df.total_busy_dashers < 0,
    "negative outstanding orders": df.total_outstanding_orders < 0,
    "negative min item price": df.min_item_price < 0,
    "max item price below min item price": df.max_item_price < df.min_item_price,
    "zero subtotal": df.subtotal == 0,
    "zero driving duration": df.estimated_store_to_consumer_driving_duration == 0,
    "delivery time not positive": df.delivery_minutes <= 0,
}
R["rule_counts"] = {k: int(v.sum()) for k, v in rules.items()}
bad = np.zeros(n0, bool)
for v in rules.values(): bad |= v.values
R["rows_bad"] = int(bad.sum()); R["busy_gt_onshift"] = int((df.total_busy_dashers > df.total_onshift_dashers).sum())
R["subtotal_lt_maxprice_x_items"] = int((df.max_item_price * df.total_items < df.subtotal).sum())
df = df[~bad].reset_index(drop=True)

# missing values (this copy of the file has none; the imputation below is what would run if there were)
R["null_total"] = int(raw.isna().sum().sum())
for c in ["market_id", "order_protocol", "total_onshift_dashers", "total_busy_dashers", "total_outstanding_orders", "estimated_store_to_consumer_driving_duration"]:
    if df[c].isna().any(): df[c] = df[c].fillna(df[c].median())
for c in ["market_id", "order_protocol", "store_primary_category"]:
    df[c] = df[c].astype(int)

# ----------------------------------------------------------------------------- 4 engineered features
df["free_partners"] = df.total_onshift_dashers - df.total_busy_dashers
df["busy_ratio"] = (df.total_busy_dashers / df.total_onshift_dashers.clip(lower=1)).clip(upper=3)
df["orders_per_partner"] = (df.total_outstanding_orders / df.total_onshift_dashers.clip(lower=1)).clip(upper=20)
df["avg_item_price"] = df.subtotal / df.total_items
R["engineered"] = ["free_partners", "busy_ratio", "orders_per_partner", "avg_item_price"]
R["n_after_rules"] = len(df)

# ----------------------------------------------------------------------------- 5 EDA figures (before outlier removal)
num_cols = ["total_items", "subtotal", "num_distinct_items", "min_item_price", "max_item_price", "total_onshift_dashers",
            "total_busy_dashers", "total_outstanding_orders", "estimated_store_to_consumer_driving_duration"]
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.1))
sns.histplot(df.delivery_minutes, bins=70, color=BLUE, ax=ax[0]); ax[0].set_title("Delivery time (minutes)")
sns.boxplot(x=df.delivery_minutes, color=BLUE, ax=ax[1]); ax[1].set_title("Delivery time, boxplot")
sns.histplot(np.log(df.total_items), bins=40, color=ORANGE, ax=ax[2]); ax[2].set_title("log(total items)")
plt.tight_layout(); plt.savefig("figs/target.png", dpi=170); plt.close()

fig, ax = plt.subplots(2, 3, figsize=(11.5, 5.6))
sns.countplot(x="market_id", data=df, color=BLUE, ax=ax[0, 0]); ax[0, 0].set_title("Orders by market")
sns.countplot(x="order_protocol", data=df, color=BLUE, ax=ax[0, 1]); ax[0, 1].set_title("Orders by order protocol")
top = df.store_primary_category.value_counts().head(15); sns.barplot(x=top.index.astype(str), y=top.values, color=BLUE, ax=ax[0, 2]); ax[0, 2].set_title("15 most common store categories"); ax[0, 2].tick_params(axis="x", labelsize=7)
hc = df.hour.value_counts().sort_index(); ax[1, 0].bar(hc.index, hc.values, color=ORANGE); ax[1, 0].set_title("Orders by hour of day (as recorded)"); ax[1, 0].set_xlabel("hour")
dn = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]; dc = df.dayofweek.value_counts().sort_index(); ax[1, 1].bar(dn, dc.values, color=ORANGE); ax[1, 1].set_title("Orders by day of week")
sns.countplot(x="num_distinct_items", data=df[df.num_distinct_items <= 10], color=GREEN, ax=ax[1, 2]); ax[1, 2].set_title("Distinct items (up to 10)")
plt.tight_layout(); plt.savefig("figs/counts.png", dpi=170); plt.close()

R["by_hour"] = df.groupby("hour").delivery_minutes.agg(["mean", "count"]); R["by_dow"] = df.groupby("dayofweek").delivery_minutes.agg(["mean", "count"])
R["by_market"] = df.groupby("market_id").delivery_minutes.agg(["mean", "count"]); R["by_protocol"] = df.groupby("order_protocol").delivery_minutes.agg(["mean", "count"])
fig, ax = plt.subplots(1, 4, figsize=(12, 3.0))
R["by_hour"]["mean"].plot(marker="o", color=BLUE, ax=ax[0]); ax[0].set_title("Mean minutes by hour")
ax[1].bar(dn, R["by_dow"]["mean"].values, color=BLUE); ax[1].set_ylim(40, 52); ax[1].set_title("Mean minutes by weekday")
ax[2].bar(R["by_market"].index.astype(str), R["by_market"]["mean"].values, color=BLUE); ax[2].set_ylim(40, 52); ax[2].set_title("Mean minutes by market")
ax[3].bar(R["by_protocol"].index.astype(str), R["by_protocol"]["mean"].values, color=BLUE); ax[3].set_ylim(40, 52); ax[3].set_title("Mean minutes by protocol")
plt.tight_layout(); plt.savefig("figs/by_group.png", dpi=170); plt.close()

samp = df.sample(8000, random_state=1)
fig, ax = plt.subplots(2, 3, figsize=(11.5, 5.8))
for a, c, t in zip(ax.ravel(), ["estimated_store_to_consumer_driving_duration", "subtotal", "total_items", "total_onshift_dashers", "total_outstanding_orders", "busy_ratio"],
                   ["Estimated driving time (s)", "Subtotal", "Total items", "Partners on shift", "Outstanding orders", "Busy ratio (busy / on shift)"]):
    a.scatter(samp[c], samp.delivery_minutes, s=3, alpha=0.35, color=BLUE); a.set_xlabel(t); a.set_ylabel("delivery minutes" if c.endswith("duration") or c == "total_onshift_dashers" else "")
plt.tight_layout(); plt.savefig("figs/scatter_before.png", dpi=170); plt.close()

corr_cols = num_cols + ["hour", "dayofweek", "free_partners", "busy_ratio", "orders_per_partner", "avg_item_price", "delivery_minutes"]
C = df[corr_cols].corr(); R["corr_target"] = C["delivery_minutes"].drop("delivery_minutes").sort_values(ascending=False)
plt.figure(figsize=(8.6, 6.4)); sns.heatmap(C, cmap="RdBu_r", center=0, annot=True, fmt=".2f", annot_kws={"size": 5.5}, cbar_kws={"shrink": .7})
plt.xticks(fontsize=6.5, rotation=60, ha="right"); plt.yticks(fontsize=6.5); plt.title("Correlation matrix (before outlier removal)"); plt.tight_layout(); plt.savefig("figs/corr.png", dpi=170); plt.close()

# ----------------------------------------------------------------------------- 6 outliers: IQR rule
chk = ["delivery_minutes", "total_items", "subtotal", "num_distinct_items", "min_item_price", "max_item_price", "total_onshift_dashers", "total_busy_dashers", "total_outstanding_orders",
       "estimated_store_to_consumer_driving_duration"]
K = 3.0
fence = {}; flag = pd.DataFrame(index=df.index)
for c in chk:
    q1, q3 = df[c].quantile([.25, .75]); i = q3 - q1; lo, hi = q1 - K * i, q3 + K * i; fence[c] = (lo, hi)
    flag[c] = (df[c] < lo) | (df[c] > hi)
R["fence"] = fence; R["flag_counts"] = flag.sum().to_dict(); R["flag_counts_15"] = {}
for c in chk:
    q1, q3 = df[c].quantile([.25, .75]); i = q3 - q1; R["flag_counts_15"][c] = int(((df[c] < q1 - 1.5 * i) | (df[c] > q3 + 1.5 * i)).sum())
# z-score and percentile methods for comparison
R["z3_counts"] = {c: int((np.abs((df[c] - df[c].mean()) / df[c].std()) > 3).sum()) for c in chk}
R["p999_counts"] = {c: int(((df[c] > df[c].quantile(.999)) | (df[c] < df[c].quantile(.001))).sum()) for c in chk}
out_any = flag.any(axis=1); R["n_outlier_rows"] = int(out_any.sum()); R["pct_outlier_rows"] = float(out_any.mean() * 100)
df["is_outlier"] = out_any.values
clean = df[~df.is_outlier].reset_index(drop=True)
R["n_clean"] = len(clean); R["describe_before"] = df[chk].describe().T; R["describe_after"] = clean[chk].describe().T

fig, ax = plt.subplots(2, 5, figsize=(12.5, 4.8))
for k, c in enumerate(chk):
    a = ax.ravel()[k]; sns.boxplot(y=df[c], color=RED, width=.5, ax=a, fliersize=1.5); a.set_title(c.replace("estimated_store_to_consumer_driving_duration", "est. driving duration").replace("total_", ""), fontsize=7.5); a.set_ylabel("")
plt.tight_layout(); plt.savefig("figs/outliers_before.png", dpi=170); plt.close()
fig, ax = plt.subplots(2, 5, figsize=(12.5, 4.8))
for k, c in enumerate(chk):
    a = ax.ravel()[k]; sns.boxplot(y=clean[c], color=GREEN, width=.5, ax=a, fliersize=1.5); a.set_title(c.replace("estimated_store_to_consumer_driving_duration", "est. driving duration").replace("total_", ""), fontsize=7.5); a.set_ylabel("")
plt.tight_layout(); plt.savefig("figs/outliers_after.png", dpi=170); plt.close()

fig, ax = plt.subplots(2, 3, figsize=(11.5, 5.4))
for a, c, t in zip(ax.ravel(), ["delivery_minutes", "total_items", "subtotal", "max_item_price", "total_outstanding_orders", "estimated_store_to_consumer_driving_duration"],
                   ["Delivery minutes", "Total items", "Subtotal", "Max item price", "Outstanding orders", "Est. driving duration (s)"]):
    sns.kdeplot(df[c], color=RED, fill=True, alpha=.25, label="before", ax=a, warn_singular=False); sns.kdeplot(clean[c], color=GREEN, fill=True, alpha=.25, label="after", ax=a, warn_singular=False)
    a.set_xlim(df[c].min(), df[c].quantile(.995)); a.set_title(t + " (axis cut at the 99.5th percentile)", fontsize=7.5); a.set_xlabel(""); a.set_ylabel("")
ax[0, 0].legend(fontsize=7); plt.tight_layout(); plt.savefig("figs/dist_compare.png", dpi=170); plt.close()
R["corr_after"] = clean[corr_cols].corr()["delivery_minutes"].drop("delivery_minutes").sort_values(ascending=False)
R["target_after"] = clean["delivery_minutes"].describe()
R["skew_before"] = df[chk].skew().to_dict(); R["skew_after"] = clean[chk].skew().to_dict()

df.to_pickle("full_clean.pkl"); clean.to_pickle("clean.pkl"); pickle.dump(R, open("eda_results.pkl", "wb"))
print(R["shape"], R["null_total"], R["rule_counts"], R["rows_bad"], R["n_after_rules"], R["n_outlier_rows"], round(R["pct_outlier_rows"], 2), R["n_clean"])
print(R["flag_counts"]); print(R["corr_target"].round(3).to_dict()); print(R["corr_after"].round(3).to_dict())
