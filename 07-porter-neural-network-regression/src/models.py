"""Porter delivery time: split, scale, baselines, random forest, neural network configurations, outlier comparison.
Needs full_clean.pkl from prep_eda.py. Writes model_results.pkl."""
import os, time, pickle, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf, keras
from keras import layers

SEED = 42
tf.keras.utils.set_random_seed(SEED)
tf.config.threading.set_intra_op_parallelism_threads(2); tf.config.threading.set_inter_op_parallelism_threads(2)
df = pd.read_pickle("full_clean.pkl")

# ----------------------------------------------------------------------------- features
NUM = ["total_items", "subtotal", "num_distinct_items", "min_item_price", "max_item_price", "total_onshift_dashers", "total_busy_dashers", "total_outstanding_orders",
       "estimated_store_to_consumer_driving_duration", "free_partners", "busy_ratio", "orders_per_partner", "avg_item_price", "is_weekend"]
CAT = ["market_id", "order_protocol", "store_primary_category", "hour", "dayofweek"]
X_cat = pd.get_dummies(df[CAT].astype(str), prefix=CAT, dtype=float)               # one-hot encoding (hour and weekday too, since time of day is circular)
X = pd.concat([df[NUM].astype(float), X_cat], axis=1); y = df["delivery_minutes"].values
group_of = {c: ("store_primary_category" if c.startswith("store_primary_category") else "order_protocol" if c.startswith("order_protocol") else "market_id" if c.startswith("market_id") else "hour" if c.startswith("hour_") else "dayofweek" if c.startswith("dayofweek") else c) for c in X.columns}
out = df["is_outlier"].values

# ----------------------------------------------------------------------------- split 70 / 10 / 20 on the full set, then drop outliers from the training side
idx = np.arange(len(df))
tr_all, te_all = train_test_split(idx, test_size=0.20, random_state=SEED)
tr_all, va_all = train_test_split(tr_all, test_size=0.125, random_state=SEED)       # 0.125 of 80% = 10%
tr_c, va_c, te_c = tr_all[~out[tr_all]], va_all[~out[va_all]], te_all[~out[te_all]]
sizes = {"train_all": len(tr_all), "val_all": len(va_all), "test_all": len(te_all), "train_clean": len(tr_c), "val_clean": len(va_c), "test_clean": len(te_c)}
print(sizes, flush=True)

def scaled(train_idx):
    sc = StandardScaler().fit(X.iloc[train_idx][NUM])
    def tf_(ix):
        A = X.iloc[ix].copy(); A[NUM] = sc.transform(A[NUM]); return A.values.astype("float32")
    return sc, tf_
sc_c, T_c = scaled(tr_c)                                                           # scaler fitted on the clean training rows only
Xtr, Xva, Xte, Xte_all = T_c(tr_c), T_c(va_c), T_c(te_c), T_c(te_all)
ymu, ysd = y[tr_c].mean(), y[tr_c].std()
ytr_s, yva_s = ((y[tr_c] - ymu) / ysd).astype("float32"), ((y[va_c] - ymu) / ysd).astype("float32")

def metrics(yt, yp):
    mse = mean_squared_error(yt, yp)
    return {"MSE": float(mse), "RMSE": float(np.sqrt(mse)), "MAE": float(mean_absolute_error(yt, yp)), "R2": float(r2_score(yt, yp)), "MAPE": float(np.mean(np.abs(yt - yp) / yt) * 100)}

M = {"sizes": sizes, "features": list(X.columns), "n_features": X.shape[1], "num_cols": NUM, "y_mean": float(ymu), "y_sd": float(ysd), "group_of": group_of}
res = {}

# ----------------------------------------------------------------------------- baselines and classical models
res["Mean baseline"] = {"val": metrics(y[va_c], np.full(len(va_c), ymu)), "test": metrics(y[te_c], np.full(len(te_c), ymu))}
t = time.time(); lr = LinearRegression().fit(Xtr, y[tr_c]); res["Linear regression"] = {"val": metrics(y[va_c], lr.predict(Xva)), "test": metrics(y[te_c], lr.predict(Xte)), "seconds": time.time() - t}
print("linear", res["Linear regression"]["test"], flush=True)
t = time.time()
rf = RandomForestRegressor(n_estimators=150, min_samples_leaf=10, max_features=0.4, n_jobs=2, random_state=SEED).fit(Xtr, y[tr_c])
p_rf_va, p_rf = rf.predict(Xva), rf.predict(Xte)
res["Random forest"] = {"val": metrics(y[va_c], p_rf_va), "test": metrics(y[te_c], p_rf), "seconds": time.time() - t}
print("rf", res["Random forest"]["test"], res["Random forest"]["seconds"], flush=True)
imp = pd.Series(rf.feature_importances_, index=X.columns).groupby(group_of).sum().sort_values(ascending=False)
M["rf_importance"] = imp
t = time.time(); hgb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=SEED).fit(Xtr, y[tr_c])
res["Gradient boosting"] = {"val": metrics(y[va_c], hgb.predict(Xva)), "test": metrics(y[te_c], hgb.predict(Xte)), "seconds": time.time() - t}
print("hgb", res["Gradient boosting"]["test"], flush=True)

# ----------------------------------------------------------------------------- neural networks
def build(cfg, d):
    m = keras.Sequential([layers.Input((d,))])
    for k, u in enumerate(cfg["units"]):
        m.add(layers.Dense(u, activation=cfg.get("act", "relu"), kernel_initializer="he_normal" if cfg.get("act", "relu") == "relu" else "glorot_uniform"))
        if cfg.get("bn"): m.add(layers.BatchNormalization())
        if cfg.get("drop"): m.add(layers.Dropout(cfg["drop"]))
    m.add(layers.Dense(1))
    opt = {"adam": keras.optimizers.Adam, "sgd": lambda learning_rate: keras.optimizers.SGD(learning_rate, momentum=0.9), "rmsprop": keras.optimizers.RMSprop}[cfg.get("opt", "adam")](learning_rate=cfg.get("lr", 1e-3))
    m.compile(optimizer=opt, loss=cfg.get("loss", "mse"), metrics=["mae"]); return m

CFGS = {
    "A: 1 hidden (32), ReLU, Adam": {"units": [32]},
    "B: 2 hidden (64, 32), ReLU, Adam": {"units": [64, 32]},
    "C: 3 hidden (128, 64, 32), ReLU, Adam": {"units": [128, 64, 32]},
    "D: C + dropout 0.2": {"units": [128, 64, 32], "drop": 0.2},
    "E: C with tanh": {"units": [128, 64, 32], "act": "tanh"},
    "F: C with SGD momentum (lr 0.01)": {"units": [128, 64, 32], "opt": "sgd", "lr": 1e-2},
    "G: C with RMSprop": {"units": [128, 64, 32], "opt": "rmsprop"},
    "H: C with Adam lr 0.01": {"units": [128, 64, 32], "lr": 1e-2},
    "I: wide and deep (256, 128, 64, 32) + batch norm": {"units": [256, 128, 64, 32], "bn": True},
    "J: C with Huber loss": {"units": [128, 64, 32], "loss": "huber"},
}
EPOCHS, BATCH = 60, 512
def fit_nn(cfg, Xa, ya, Xv, yv, seed=SEED, epochs=EPOCHS, patience=6):
    tf.keras.utils.set_random_seed(seed)
    m = build(cfg, Xa.shape[1])
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True), keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(2, patience // 2), min_lr=1e-6)]
    t = time.time(); h = m.fit(Xa, ya, validation_data=(Xv, yv), epochs=epochs, batch_size=BATCH, callbacks=cb, verbose=0)
    return m, h.history, time.time() - t
nn = {}
for name, cfg in CFGS.items():
    m, hist, sec = fit_nn(cfg, Xtr, ytr_s, Xva, yva_s)
    pv, pt = m.predict(Xva, verbose=0).ravel() * ysd + ymu, m.predict(Xte, verbose=0).ravel() * ysd + ymu
    nn[name] = {"cfg": cfg, "val": metrics(y[va_c], pv), "test": metrics(y[te_c], pt), "epochs": len(hist["loss"]), "best_epoch": int(np.argmin(hist["val_loss"])) + 1, "seconds": sec,
                "hist": {k: [float(v) for v in vs] for k, vs in hist.items()}, "params": int(m.count_params())}
    print(name, nn[name]["val"]["RMSE"], nn[name]["test"]["RMSE"], nn[name]["epochs"], round(sec), flush=True)
    nn[name]["_pred"] = pt
best = min(nn, key=lambda k: nn[k]["val"]["RMSE"]); M["best_nn"] = best
print("best", best, flush=True)
M["pred_test"] = {"y": y[te_c], "nn": nn[best]["_pred"], "rf": p_rf}
for k in nn: nn[k].pop("_pred")
M["nn"] = nn; M["classical"] = res

# ----------------------------------------------------------------------------- outlier removal comparison: train on all rows vs clean rows, test on the same rows
def run_both(Xa, ya_raw, Xv, yv_raw, tag):
    mu, sd = ya_raw.mean(), ya_raw.std()
    rf_ = RandomForestRegressor(n_estimators=150, min_samples_leaf=10, max_features=0.4, n_jobs=2, random_state=SEED).fit(Xa, ya_raw)
    m, _, _ = fit_nn(CFGS[best], Xa, ((ya_raw - mu) / sd).astype("float32"), Xv, ((yv_raw - mu) / sd).astype("float32"))
    return rf_, m, mu, sd
cmp = {}
sc_a, T_a = scaled(tr_all)
Xtr_a, Xva_a, Xte_a, Xte_c_a = T_a(tr_all), T_a(va_all), T_a(te_all), T_a(te_c)
rf_a, m_a, mu_a, sd_a = run_both(Xtr_a, y[tr_all], Xva_a, y[va_all], "raw")
cmp["trained on all rows (no outlier removal)"] = {
    "RF on cleaned test": metrics(y[te_c], rf_a.predict(Xte_c_a)), "RF on all test": metrics(y[te_all], rf_a.predict(Xte_a)),
    "NN on cleaned test": metrics(y[te_c], m_a.predict(Xte_c_a, verbose=0).ravel() * sd_a + mu_a), "NN on all test": metrics(y[te_all], m_a.predict(Xte_a, verbose=0).ravel() * sd_a + mu_a)}
cmp["trained on cleaned rows"] = {
    "RF on cleaned test": metrics(y[te_c], p_rf), "RF on all test": metrics(y[te_all], rf.predict(Xte_all)),
    "NN on cleaned test": metrics(y[te_c], M["pred_test"]["nn"]), "NN on all test": None}
mbest, _, _ = fit_nn(CFGS[best], Xtr, ytr_s, Xva, yva_s)
cmp["trained on cleaned rows"]["NN on all test"] = metrics(y[te_all], mbest.predict(Xte_all, verbose=0).ravel() * ysd + ymu)
M["outlier_cmp"] = cmp
print(cmp, flush=True)

# ----------------------------------------------------------------------------- time-based check: train on the first three weeks, test on the last week
ts = df["created_at"].values; cut = np.datetime64("2015-02-11")
tr_t = np.where((ts < cut) & ~out)[0]; te_t = np.where((ts >= cut) & ~out)[0]
tr_t, va_t = train_test_split(tr_t, test_size=0.12, random_state=SEED)
sc_t, T_t = scaled(tr_t); Xa, Xv_, Xt_ = T_t(tr_t), T_t(va_t), T_t(te_t)
mu_t, sd_t = y[tr_t].mean(), y[tr_t].std()
rf_t = RandomForestRegressor(n_estimators=150, min_samples_leaf=10, max_features=0.4, n_jobs=2, random_state=SEED).fit(Xa, y[tr_t])
m_t, _, _ = fit_nn(CFGS[best], Xa, ((y[tr_t] - mu_t) / sd_t).astype("float32"), Xv_, ((y[va_t] - mu_t) / sd_t).astype("float32"))
M["time_split"] = {"n_train": len(tr_t), "n_test": len(te_t), "Mean baseline": metrics(y[te_t], np.full(len(te_t), mu_t)), "Random forest": metrics(y[te_t], rf_t.predict(Xt_)),
                   "Best NN": metrics(y[te_t], m_t.predict(Xt_, verbose=0).ravel() * sd_t + mu_t)}
print(M["time_split"], flush=True)

# ----------------------------------------------------------------------------- final model: the best configuration trained longer (up to 300 epochs, patience 15)
mf, hf, sec = fit_nn(CFGS[best], Xtr, ytr_s, Xva, yva_s, epochs=300, patience=15)
pf = mf.predict(Xte, verbose=0).ravel() * ysd + ymu
M["final_nn"] = {"cfg": CFGS[best], "test": metrics(y[te_c], pf), "val": metrics(y[va_c], mf.predict(Xva, verbose=0).ravel() * ysd + ymu), "epochs": len(hf["loss"]), "best_epoch": int(np.argmin(hf["val_loss"])) + 1,
                 "seconds": sec, "hist": {k: [float(v) for v in vs] for k, vs in hf.items()}, "pred": pf, "y": y[te_c], "params": int(mf.count_params())}
print("final", M["final_nn"]["test"], M["final_nn"]["epochs"], flush=True)
# permutation importance on the test rows (shuffle one feature group, measure the rise in RMSE)
rng = np.random.default_rng(SEED); base = M["final_nn"]["test"]["RMSE"]; cols = list(X.columns); perm = {}
for g in sorted(set(group_of.values())):
    ix = [cols.index(c) for c in cols if group_of[c] == g]; Xp = Xte.copy(); order = rng.permutation(len(Xp)); Xp[:, ix] = Xp[order][:, ix]
    perm[g] = float(np.sqrt(mean_squared_error(y[te_c], mf.predict(Xp, verbose=0).ravel() * ysd + ymu)) - base)
M["nn_perm_importance"] = pd.Series(perm).sort_values(ascending=False)
print(M["nn_perm_importance"].round(2).to_dict(), flush=True)
mf.save("porter_nn_final.keras")
pickle.dump(M, open("model_results.pkl", "wb")); print("done")
