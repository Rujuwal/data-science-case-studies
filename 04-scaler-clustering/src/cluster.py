"""Part 3: unsupervised clustering - encoding, standardisation, tendency, elbow, K-means, hierarchical."""
import pickle, warnings, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.neighbors import NearestNeighbors
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram, cophenet
from scipy.spatial.distance import pdist

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", font_scale=0.9)
BLUE, RED, GREY, GREEN, ORANGE = "#2f5d8c", "#c0392b", "#8a99a8", "#2e8b57", "#e08e2b"
PAL = [BLUE, RED, GREEN, ORANGE, "#7d5ba6", "#17a2b8", "#8c564b", "#bcbd22"]
SEED = 42
C = {}
MODE = sys.argv[2] if len(sys.argv) > 2 else "label"

df = pd.read_pickle("flagged.pkl").reset_index(drop=True)
N = len(df)

# --------------------------------------------------------------- encoding
g = df.groupby("company")["log_ctc"]
s, n = g.transform("sum"), g.transform("size")
df["peer_pay"] = ((s - df["log_ctc"]) / (n - 1)).where(n > 1)           # leave-one-out company pay level
C["peer_pay_missing"] = int(df["peer_pay"].isna().sum())
df["peer_pay"] = df["peer_pay"].fillna(df["log_ctc"].mean())
df["company_size"] = np.log10(n)
df["co_n"] = n

fam_order = df.groupby("family")["log_ctc"].mean().sort_values().index.tolist()
C["family_label_encoding"] = {f: i for i, f in enumerate(fam_order)}
fam_map = C["family_label_encoding"]
df["role_label"] = df["family"].map(fam_map)
jm = df.groupby("job")["log_ctc"].agg(["mean", "size"])
fm = df.groupby("family")["log_ctc"].mean()
df["role_pay"] = [jm.loc[j, "mean"] if jm.loc[j, "size"] >= 100 else fm[f] for j, f in zip(df["job"], df["family"])]
df.loc[df["family"] == "Unknown", "role_pay"] = df["log_ctc"].mean()
X = df[["log_ctc", "yoe", "ctc_age", "peer_pay", "company_size"]].copy()
if MODE == "label":
    X["role_label"] = df["role_label"]
elif MODE == "pay":
    X["role_pay"] = df["role_pay"]
fam_d = pd.get_dummies(df["family"], prefix="role").astype(float)
C["features"] = list(X.columns)
sc = StandardScaler().fit(X)
Z = sc.transform(X)
C["n_features"] = Z.shape[1]
rng = np.random.default_rng(SEED)

# --------------------------------------------------------------- clustering tendency (Hopkins)
def hopkins(Zs, m=500, reps=10, ref="box"):
    out = []
    nn = NearestNeighbors(n_neighbors=2).fit(Zs)
    lo, hi = Zs.min(0), Zs.max(0)
    for r in range(reps):
        idx = rng.choice(len(Zs), m, replace=False)
        w = nn.kneighbors(Zs[idx], 2)[0][:, 1].sum()
        if ref == "box":
            u = rng.uniform(lo, hi, size=(m, Zs.shape[1]))
        else:   # independent marginals: same column distributions, no joint structure
            u = np.column_stack([rng.choice(Zs[:, j], m) for j in range(Zs.shape[1])])
        uu = nn.kneighbors(u, 1)[0][:, 0].sum()
        out.append(uu / (uu + w))
    return float(np.mean(out)), float(np.std(out))
samp = rng.choice(N, 20000, replace=False)
C["hopkins"] = hopkins(Z[samp])
C["hopkins_marg"] = hopkins(Z[samp], ref="marg")
Zr = rng.normal(size=(20000, Z.shape[1]))
C["hopkins_noise"] = hopkins(Zr)
C["hopkins_noise_marg"] = hopkins(Zr, ref="marg")

# --------------------------------------------------------------- elbow + silhouette
ks = list(range(2, 11))
inertia, sil, db, ch = [], [], [], []
ss = rng.choice(N, 15000, replace=False)
for k in ks:
    km = KMeans(n_clusters=k, n_init=4, random_state=SEED).fit(Z)
    inertia.append(km.inertia_)
    lab = km.labels_[ss]
    sil.append(silhouette_score(Z[ss], lab)); db.append(davies_bouldin_score(Z[ss], lab)); ch.append(calinski_harabasz_score(Z[ss], lab))
    print("k", k, round(km.inertia_), round(sil[-1], 3), round(db[-1], 3), flush=True)
C["elbow"] = pd.DataFrame({"k": ks, "inertia": inertia, "silhouette": sil, "davies_bouldin": db, "calinski": ch})
drops = -np.diff(inertia)
C["elbow"]["inertia_drop_pct"] = [np.nan] + list(np.round(drops / np.array(inertia[:-1]) * 100, 1))

fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.2))
ax[0].plot(ks, inertia, "o-", color=BLUE); ax[0].set_title("Elbow: within-cluster sum of squares"); ax[0].set_xlabel("k"); ax[0].set_ylabel("inertia")
ax[1].plot(ks, sil, "o-", color=RED); ax[1].set_title("Silhouette score (15,000-row sample)"); ax[1].set_xlabel("k")
plt.tight_layout(); plt.savefig("figs/elbow.png", dpi=170); plt.close()

K = int(sys.argv[1]) if len(sys.argv) > 1 else int(C["elbow"].sort_values("silhouette", ascending=False).iloc[0]["k"])
C["K"] = K

# --------------------------------------------------------------- final K-means
km = KMeans(n_clusters=K, n_init=10, random_state=SEED).fit(Z)
df["km"] = km.labels_
C["km_sil"] = float(silhouette_score(Z[ss], km.labels_[ss]))
C["km_db"] = float(davies_bouldin_score(Z[ss], km.labels_[ss]))
cen = pd.DataFrame(km.cluster_centers_, columns=X.columns)
C["mode"] = MODE

def profile(col):
    g = df.groupby(col)
    p = pd.DataFrame({"size": g.size(), "share_pct": (g.size() / N * 100).round(1),
                      "median_ctc_lakh": g["lctc"].median().round(1), "mean_exp": g["yoe"].mean().round(1),
                      "median_company_size": g["co_n"].median().round(0),
                      "peer_pay_lakh": (10 ** g["peer_pay"].mean() / 1e5).round(1),
                      "tier1_pct": (g["Tier"].apply(lambda x: (x == 1).sum() / x.notna().sum() * 100)).round(0)})
    topfam = pd.crosstab(df[col], df["family"], normalize="index") * 100
    p["top_family"] = topfam.idxmax(axis=1); p["top_family_pct"] = topfam.max(axis=1).round(0)
    return p, topfam.round(1)
C["km_profile"], C["km_family"] = profile("km")
C["centroids_std"] = cen.round(2)
print(C["km_profile"]); print(C["km_family"]); print(cen.round(2))

# PCA view
pca = PCA(2, random_state=SEED).fit(Z)
pv = pca.transform(Z[ss])
C["pca_var"] = pca.explained_variance_ratio_.round(3).tolist()
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
for c in range(K):
    m = df.loc[ss, "km"].values == c
    ax[0].scatter(pv[m, 0], pv[m, 1], s=3, alpha=.4, color=PAL[c], label=f"C{c}")
ax[0].set_title(f"K-means (k={K}) in PCA space ({pca.explained_variance_ratio_.sum()*100:.0f}% of variance)")
ax[0].set_xlabel("PC1"); ax[0].set_ylabel("PC2"); ax[0].legend(markerscale=4, fontsize=7, loc="lower right", ncol=2)
order = C["km_profile"].sort_values("median_ctc_lakh").index
bp = df[df["km"].isin(order)].copy(); bp["km"] = pd.Categorical(bp["km"], categories=order)
sns.boxplot(data=bp, x="km", y="lctc", order=order, palette=[PAL[i] for i in order], fliersize=0, ax=ax[1], linewidth=.8)
ax[1].set_yscale("log"); ax[1].set_xlabel("cluster (ordered by median CTC)"); ax[1].set_ylabel("CTC (lakh, log)"); ax[1].set_title("CTC by K-means cluster")
plt.tight_layout(); plt.savefig("figs/kmeans.png", dpi=170); plt.close()

# heatmap of centroids
fig, ax = plt.subplots(figsize=(10.5, 2.8 + .2 * K))
cc = cen.loc[order].copy(); cc.index = [f"C{i}" for i in order]
cc.columns = [{"log_ctc": "log CTC", "yoe": "experience (yrs)", "ctc_age": "years since CTC update", "peer_pay": "company pay level", "company_size": "company size"}.get(c, c) for c in cc.columns]
sns.heatmap(cc, annot=True, fmt=".1f", cmap="RdBu_r", center=0, ax=ax, cbar=False, annot_kws={"size": 7.5}, linewidths=.4)
ax.set_title("K-means centroids (standardised features; red = above average)"); ax.tick_params(axis="x", labelrotation=35, labelsize=7.5)
plt.tight_layout(); plt.savefig("figs/centroids.png", dpi=170); plt.close()

# --------------------------------------------------------------- hierarchical (Ward) on a 6,000-row sample
hs = rng.choice(N, 6000, replace=False)
Zh = Z[hs]
L = linkage(Zh, method="ward")
C["cophenetic"] = float(cophenet(L, pdist(Zh))[0])
hl = fcluster(L, K, criterion="maxclust") - 1
C["hc_sil"] = float(silhouette_score(Zh, hl))
C["hc_db"] = float(davies_bouldin_score(Zh, hl))
C["ari_hc_km"] = float(adjusted_rand_score(hl, df.loc[hs, "km"].values))
# also test other linkages quickly (silhouette at same K)
alt = {}
for meth in ("average", "complete"):
    L2 = linkage(Zh, method=meth); lab = fcluster(L2, K, criterion="maxclust")
    alt[meth] = (float(silhouette_score(Zh, lab)) if len(set(lab)) > 1 else np.nan, np.bincount(lab)[1:].tolist())
C["alt_linkage"] = alt
hdf = df.loc[hs].copy(); hdf["hc"] = hl
C["hc_profile"], C["hc_family"] = profile_h = (None, None)
g = hdf.groupby("hc")
hp = pd.DataFrame({"size": g.size(), "share_pct": (g.size() / len(hdf) * 100).round(1), "median_ctc_lakh": g["lctc"].median().round(1),
                   "mean_exp": g["yoe"].mean().round(1)})
tf = pd.crosstab(hdf["hc"], hdf["family"], normalize="index") * 100
hp["top_family"] = tf.idxmax(axis=1); hp["top_family_pct"] = tf.max(axis=1).round(0)
C["hc_profile"] = hp
C["crosstab_km_hc"] = pd.crosstab(hdf["hc"], hdf["km"])
print(hp); print(C["crosstab_km_hc"]); print({k: C[k] for k in ("hopkins", "hopkins_marg", "hopkins_noise", "hopkins_noise_marg", "cophenetic", "hc_sil", "hc_db", "ari_hc_km", "alt_linkage", "km_sil", "km_db", "K")})

fig, ax = plt.subplots(figsize=(10.5, 3.4))
dendrogram(L, truncate_mode="lastp", p=30, ax=ax, color_threshold=L[-(K - 1), 2] - 1e-6, above_threshold_color=GREY, no_labels=False, leaf_font_size=7)
ax.axhline(L[-(K - 1), 2], color=RED, ls="--", lw=1); ax.set_title(f"Ward dendrogram (6,000-row sample, last 30 merges); cut for k={K}")
ax.set_ylabel("distance"); ax.set_xlabel("cluster (number of learners in brackets)")
plt.tight_layout(); plt.savefig("figs/dendro.png", dpi=170); plt.close()

# hc vs km profile by median CTC figure
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.0))
ordh = hp.sort_values("median_ctc_lakh").index
for a, (name, tab) in zip(ax, [("K-means", C["km_profile"]), ("Hierarchical", hp)]):
    t = tab.sort_values("median_ctc_lakh")
    a.bar([f"C{i}" for i in t.index], t["median_ctc_lakh"], color=BLUE)
    for i, (v, e) in enumerate(zip(t["median_ctc_lakh"], t["mean_exp"])): a.text(i, v + .3, f"{e:.0f}y", ha="center", fontsize=7.5)
    a.set_title(f"{name}: median CTC (lakh), mean experience above bars")
plt.tight_layout(); plt.savefig("figs/km_vs_hc.png", dpi=170); plt.close()

df.to_pickle("clustered.pkl")
pickle.dump(C, open("cluster_results.pkl", "wb"))
