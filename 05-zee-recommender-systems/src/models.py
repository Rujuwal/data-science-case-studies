"""Part 2: recommenders - Pearson, cosine/KNN, matrix factorisation, embeddings, user-based."""
import pickle, time, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse import csr_matrix, coo_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", font_scale=0.9)
BLUE, RED, GREY, GREEN, ORANGE = "#2f5d8c", "#c0392b", "#8a99a8", "#2e8b57", "#e08e2b"
SEED = 42
rng = np.random.default_rng(SEED)
M = {}
t0 = time.time()
def log(*a): print(f"[{time.time() - t0:6.1f}s]", *a, flush=True)

df = pd.read_pickle("merged.pkl")
movies = pd.read_pickle("movies_clean.pkl").set_index("Title")
users = pd.read_pickle("users_clean.pkl").set_index("UserID")

# ------------------------------------------------------------------ pivot table (movie titles x users)
piv = df.pivot(index="Title", columns="UserID", values="Rating")
titles = piv.index.to_numpy(); uids = piv.columns.to_numpy()
tix = {t: i for i, t in enumerate(titles)}; uix = {u: i for i, u in enumerate(uids)}
R_ = piv.to_numpy(dtype=np.float64)                     # items x users, NaN where not rated
OBS = ~np.isnan(R_)
X0 = np.nan_to_num(R_)                                   # NaN -> 0
cnt = OBS.sum(1)
M["pivot_shape"] = piv.shape; M["pivot_filled_pct"] = float(OBS.mean() * 100)
M["pivot_head"] = piv.iloc[:5, :5]
log("pivot", piv.shape)

# ------------------------------------------------------------------ Pearson (item based)
def pearson_vs_all(i, min_common=50):
    """Pearson correlation of item i with every item, using only users who rated both (pairwise complete)."""
    u = OBS[i]
    x = R_[i, u]
    Mk = OBS[:, u].astype(np.float64); Y = X0[:, u]
    n = Mk.sum(1); Sy = Y.sum(1); Syy = (Y ** 2).sum(1)
    Sx = Mk @ x; Sxx = Mk @ (x ** 2); Sxy = Y @ x
    num = n * Sxy - Sx * Sy
    den = np.sqrt(np.maximum(n * Sxx - Sx ** 2, 0) * np.maximum(n * Syy - Sy ** 2, 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = num / den
    r[(n < min_common) | (den == 0)] = np.nan
    r[i] = np.nan
    return r, n

def recommend_pearson(title, n=5, min_common=50):
    i = tix[title]; r, nc = pearson_vs_all(i, min_common)
    s = pd.Series(r, index=titles).dropna().sort_values(ascending=False).head(n)
    return pd.DataFrame({"Movie": s.index, "Pearson r": s.values.round(3), "Common raters": nc[[tix[t] for t in s.index]].astype(int)})

Xc = X0 - X0.mean(1, keepdims=True)                      # zero-filled, item-centred
Xn = Xc / np.linalg.norm(Xc, axis=1, keepdims=True)
def recommend_pearson_zerofill(title, n=5):
    s = pd.Series(Xn @ Xn[tix[title]], index=titles).drop(title).sort_values(ascending=False).head(n)
    return pd.DataFrame({"Movie": s.index, "Pearson r": s.values.round(3)})

SEEDS = ["Liar Liar (1997)", "Toy Story (1995)", "Star Wars: Episode IV - A New Hope (1977)", "Godfather, The (1972)", "Matrix, The (1999)"]
for s_ in SEEDS: assert s_ in tix, s_
M["pearson"] = {s_: recommend_pearson(s_) for s_ in SEEDS}
M["pearson_zero"] = {s_: recommend_pearson_zerofill(s_) for s_ in SEEDS}
M["pearson_n_liar"] = int(cnt[tix["Liar Liar (1997)"]])
log("pearson", M["pearson"]["Liar Liar (1997)"].to_dict("list"))

# ------------------------------------------------------------------ cosine similarity
csr = csr_matrix(X0)                                     # CSR: items x users
M["csr_nnz"] = int(csr.nnz); M["csr_shape"] = csr.shape
M["csr_bytes"] = int(csr.data.nbytes + csr.indices.nbytes + csr.indptr.nbytes); M["dense_bytes"] = int(X0.shape[0] * X0.shape[1] * 8)
item_sim = cosine_similarity(csr)                        # items x items
user_sim = cosine_similarity(csr.T.tocsr())              # users x users
log("cosine matrices", item_sim.shape, user_sim.shape)
top8 = np.argsort(-cnt)[:8]
M["item_sim_sample"] = pd.DataFrame(item_sim[np.ix_(top8, top8)], index=[titles[i].split(" (")[0][:22] for i in top8], columns=[titles[i].split(" (")[0][:10] for i in top8]).round(2)
sample_u = [uix[u] for u in uids[:8]]
M["user_sim_sample"] = pd.DataFrame(user_sim[np.ix_(sample_u, sample_u)], index=[f"U{u}" for u in uids[:8]], columns=[f"U{u}" for u in uids[:8]]).round(2)
M["item_sim_range"] = (float(item_sim.min()), float(item_sim.max())); M["user_sim_range"] = (float(user_sim.min()), float(user_sim.max()))
M["pearson_sample_range"] = None

knn = NearestNeighbors(n_neighbors=6, metric="cosine", algorithm="brute").fit(csr)
def recommend_knn(title, n=5):
    d, ix = knn.kneighbors(csr[tix[title]], n_neighbors=n + 1)
    return pd.DataFrame({"Movie": titles[ix[0][1:]], "Cosine similarity": (1 - d[0][1:]).round(3), "Ratings": cnt[ix[0][1:]].astype(int)})
M["knn"] = {s_: recommend_knn(s_) for s_ in SEEDS}
log("knn", M["knn"]["Liar Liar (1997)"].to_dict("list"))

# adjusted cosine (subtract each user's mean rating first)
umean = np.where(OBS.sum(0) > 0, R_.sum(0, where=OBS) / np.maximum(OBS.sum(0), 1), 0) if False else np.nansum(R_, 0) / OBS.sum(0)
Xa = np.where(OBS, R_ - umean[None, :], 0.0)
adj_sim = cosine_similarity(csr_matrix(Xa))
def recommend_adj(title, n=5):
    s = pd.Series(adj_sim[tix[title]], index=titles).drop(title)
    s = s[cnt[[tix[t] for t in s.index]] >= 50].sort_values(ascending=False).head(n)
    return pd.DataFrame({"Movie": s.index, "Adj. cosine": s.values.round(3)})
M["adj"] = {s_: recommend_adj(s_) for s_ in SEEDS}

# ------------------------------------------------------------------ matrix factorisation
from surprise import SVD, Dataset, Reader, BaselineOnly
from cmfrec import CMF

def metrics(y, p):
    p = np.clip(p, 1, 5)
    return {"RMSE": float(np.sqrt(np.mean((y - p) ** 2))), "MAE": float(np.mean(np.abs(y - p))), "MAPE": float(np.mean(np.abs(y - p) / y) * 100)}

tr_all = df[["UserID", "MovieID", "Rating"]].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
n_test = int(len(tr_all) * 0.2)
test = tr_all.iloc[:n_test]; train_full = tr_all.iloc[n_test:]
seen_u, seen_i = set(train_full["UserID"]), set(train_full["MovieID"])
cold = ~(test["UserID"].isin(seen_u) & test["MovieID"].isin(seen_i))
M["split"] = {"train": len(train_full), "test": len(test), "cold_dropped": int(cold.sum())}
test = test[~cold]
val = train_full.iloc[:int(len(train_full) * 0.1)]; train_sub = train_full.iloc[int(len(train_full) * 0.1):]
log("split", M["split"])

reader = Reader(rating_scale=(1, 5))
def fit_svd(train, d=4, reg=0.05, lr=0.005, epochs=30):
    ts = Dataset.load_from_df(train[["UserID", "MovieID", "Rating"]], reader).build_full_trainset()
    a = SVD(n_factors=d, n_epochs=epochs, lr_all=lr, reg_all=reg, random_state=SEED); a.fit(ts); return a
def pred_svd(a, d_):
    return np.array([a.predict(u, i).est for u, i in zip(d_["UserID"], d_["MovieID"])])
def fit_cmf(train, d=4, lam=10.0, niter=15):
    m = CMF(method="als", k=d, lambda_=lam, niter=niter, user_bias=True, item_bias=True, verbose=False, random_state=SEED, nthreads=2, use_cg=False)
    m.fit(train.rename(columns={"UserID": "UserId", "MovieID": "ItemId"})[["UserId", "ItemId", "Rating"]].astype({"Rating": "float32"})); return m
def pred_cmf(m, d_):
    p = m.predict(user=d_["UserID"].to_numpy(), item=d_["MovieID"].to_numpy())
    return np.where(np.isnan(p), train_full["Rating"].mean(), p)

# tune regularisation on a validation split carved out of the training data
svd_grid = {}
for reg in (0.02, 0.05, 0.1):
    a = fit_svd(train_sub, reg=reg); svd_grid[reg] = metrics(val["Rating"].to_numpy(), pred_svd(a, val))["RMSE"]; log("svd reg", reg, round(svd_grid[reg], 4))
cmf_grid = {}
for lam in (5.0, 10.0, 20.0, 50.0):
    m = fit_cmf(train_sub, lam=lam); cmf_grid[lam] = metrics(val["Rating"].to_numpy(), pred_cmf(m, val))["RMSE"]; log("cmf lambda", lam, round(cmf_grid[lam], 4))
best_reg = min(svd_grid, key=svd_grid.get); best_lam = min(cmf_grid, key=cmf_grid.get)
M["svd_grid"] = svd_grid; M["cmf_grid"] = cmf_grid; M["best_reg"] = best_reg; M["best_lam"] = best_lam

y = test["Rating"].to_numpy()
res = {}
res["Global mean"] = metrics(y, np.full(len(y), train_full["Rating"].mean()))
bo = BaselineOnly(bsl_options={"method": "als", "n_epochs": 10, "reg_u": 10, "reg_i": 5}); bo.fit(Dataset.load_from_df(train_full, reader).build_full_trainset())
res["User + item bias only"] = metrics(y, pred_svd(bo, test))
svd4 = fit_svd(train_full, d=4, reg=best_reg); res["Surprise SVD, d = 4"] = metrics(y, pred_svd(svd4, test))
cmf4 = fit_cmf(train_full, d=4, lam=best_lam); res["cmfrec ALS, d = 4"] = metrics(y, pred_cmf(cmf4, test))
M["mf_results"] = pd.DataFrame(res).T
M["svd_train_rmse"] = metrics(train_full["Rating"].to_numpy()[:200000], pred_svd(svd4, train_full.iloc[:200000]))["RMSE"]
log("MF results\n", M["mf_results"])

# effect of the number of factors d (cmfrec, same lambda)
sweep = {}
for d in (1, 2, 4, 8, 16, 32):
    m = fit_cmf(train_full, d=d, lam=best_lam); sweep[d] = metrics(y, pred_cmf(m, test))
M["d_sweep"] = pd.DataFrame(sweep).T
log("d sweep\n", M["d_sweep"])

# ------------------------------------------------------------------ embeddings from the full-data MF model (d = 4)
full_cmf = fit_cmf(df[["UserID", "MovieID", "Rating"]], d=4, lam=best_lam)
mid_title = movies["MovieID"]; title_of = {v: k for k, v in mid_title.items()}
imap = np.array(full_cmf.item_mapping_); umap = np.array(full_cmf.user_mapping_)
B = full_cmf.B_.copy(); A = full_cmf.A_.copy()
etitles = np.array([title_of[i] for i in imap])
etix = {t: i for i, t in enumerate(etitles)}
ecnt = np.array([cnt[tix[t]] for t in etitles])
emb_item_sim = cosine_similarity(B); emb_user_sim = cosine_similarity(A)
M["emb_shape"] = (B.shape, A.shape)
def recommend_emb(title, n=5, min_ratings=50):
    s = pd.Series(emb_item_sim[etix[title]], index=etitles).drop(title)
    s = s[ecnt[[etix[t] for t in s.index]] >= min_ratings].sort_values(ascending=False).head(n)
    return pd.DataFrame({"Movie": s.index, "Embedding cosine": s.values.round(3)})
M["emb"] = {s_: recommend_emb(s_) for s_ in SEEDS}
def similar_users_emb(uid, n=5):
    s = pd.Series(emb_user_sim[list(umap).index(uid)], index=umap).drop(uid).sort_values(ascending=False).head(n)
    o = pd.DataFrame({"User": s.index, "Cosine": s.values.round(3)})
    o["Gender"] = users.loc[o["User"], "Gender"].values; o["Age group"] = users.loc[o["User"], "AgeGroup"].values; o["Occupation"] = users.loc[o["User"], "OccupationName"].values
    return o
M["emb_users_example"] = {"uid": 1, "profile": users.loc[1, ["Gender", "AgeGroup", "OccupationName"]].tolist(), "similar": similar_users_emb(1)}
M["emb_users_example2"] = {"uid": 4, "profile": users.loc[4, ["Gender", "AgeGroup", "OccupationName"]].tolist(), "similar": similar_users_emb(4)}
M["emb_item_sim_sample"] = pd.DataFrame(emb_item_sim[np.ix_([etix[titles[i]] for i in top8], [etix[titles[i]] for i in top8])], index=M["item_sim_sample"].index, columns=M["item_sim_sample"].columns).round(2)
M["emb_user_sim_sample"] = pd.DataFrame(emb_user_sim[np.ix_([list(umap).index(u) for u in uids[:8]], [list(umap).index(u) for u in uids[:8]])], index=M["user_sim_sample"].index, columns=M["user_sim_sample"].columns).round(2)
M["emb_item_sim_range"] = (float(emb_item_sim.min()), float(emb_item_sim.max())); M["emb_user_sim_range"] = (float(emb_user_sim.min()), float(emb_user_sim.max()))
M["emb_item_sim_median"] = float(np.median(emb_item_sim)); M["cos_item_sim_median"] = float(np.median(item_sim))
log("emb liar", M["emb"]["Liar Liar (1997)"].to_dict("list"))

# ------------------------------------------------------------------ neighbour benchmark (genre agreement)
cand = np.where(cnt >= 50)[0]                              # candidates for all methods
M["n_cand"] = int(len(cand))
gl = {t: set(movies.loc[t, "GenreList"]) for t in titles}
def jac(a, b): return len(a & b) / len(a | b)
targets = rng.choice(np.where(cnt >= 200)[0], 400, replace=False)
M["n_targets"] = len(targets)
def bench(fn):
    j, anyshare, pop, dec = [], [], [], []
    for i in targets:
        nb = fn(i)
        gj = [jac(gl[titles[i]], gl[titles[k]]) for k in nb]
        j.append(np.mean(gj)); anyshare.append(np.mean([g > 0 for g in gj])); pop.append(np.mean(np.log10(cnt[nb])))
        dec.append(np.mean([abs(movies.loc[titles[i], "ReleaseYear"] - movies.loc[titles[k], "ReleaseYear"]) for k in nb]))
    return {"Genre overlap (Jaccard)": np.mean(j), "Neighbours sharing a genre": np.mean(anyshare), "Popularity of neighbours (log10 ratings)": np.mean(pop), "Mean gap in release year": np.mean(dec)}
cand_mask = np.zeros(len(titles), bool); cand_mask[cand] = True
def top_from_sim(row, i):
    s = row.copy(); s[~cand_mask] = -np.inf; s[i] = -np.inf; return np.argsort(-s)[:5]
def f_pearson(i):
    r, _ = pearson_vs_all(i, 50); r = np.nan_to_num(r, nan=-np.inf); return top_from_sim(r, i)
bres = {}
bres["Random (baseline)"] = bench(lambda i: rng.choice(cand[cand != i], 5, replace=False))
bres["Pearson, pairwise (min 50 common)"] = bench(f_pearson)
bres["Pearson, zero-filled"] = bench(lambda i: top_from_sim(Xn @ Xn[i], i))
bres["Cosine, zero-filled (KNN)"] = bench(lambda i: top_from_sim(item_sim[i], i))
bres["Adjusted cosine (user-centred)"] = bench(lambda i: top_from_sim(adj_sim[i], i))
t2e = np.array([etix.get(t, -1) for t in titles])
def f_emb(i):
    row = np.full(len(titles), -np.inf); ok = t2e >= 0; row[ok] = emb_item_sim[t2e[i]][t2e[ok]]; return top_from_sim(row, i)
bres["MF embeddings d = 4 (cosine)"] = bench(f_emb)
M["bench"] = pd.DataFrame(bres).T
log("bench\n", M["bench"])

# ------------------------------------------------------------------ d = 2 embeddings and comparison of visualisations
cmf2 = fit_cmf(df[["UserID", "MovieID", "Rating"]], d=2, lam=best_lam)
B2 = cmf2.B_.copy(); A2 = cmf2.A_.copy()
assert (np.array(cmf2.item_mapping_) == imap).all() and (np.array(cmf2.user_mapping_) == umap).all()
gen_first = np.array([movies.loc[t, "GenreList"][0] for t in etitles])
main_g = ["Comedy", "Drama", "Action", "Horror", "Children's", "Sci-Fi", "Thriller", "Romance"]
PAL = {"Comedy": ORANGE, "Drama": BLUE, "Action": RED, "Horror": "#222222", "Children's": GREEN, "Sci-Fi": "#7d5ba6", "Thriller": "#17a2b8", "Romance": "#e377c2"}
sel = ecnt >= 200
pca4 = PCA(2, random_state=SEED).fit(B); P4 = pca4.transform(B)
tsne = TSNE(2, perplexity=30, random_state=SEED, init="pca").fit_transform(B)
def gen_knn_score(Z, mask, k=5):
    Zs = Z[mask]; nn = NearestNeighbors(n_neighbors=k + 1).fit(Zs); ix = nn.kneighbors(Zs)[1][:, 1:]
    ts = etitles[mask]; return float(np.mean([[jac(gl[ts[a]], gl[ts[b]]) for b in row] for a, row in enumerate(ix)]))
M["viz_scores"] = pd.DataFrame({"Space": ["MF d = 2 (the embeddings themselves)", "PCA of MF d = 4", "t-SNE of MF d = 4", "MF d = 4, all four dimensions"],
                                "Genre overlap of 5 nearest neighbours": [gen_knn_score(B2, sel), gen_knn_score(P4, sel), gen_knn_score(tsne, sel), gen_knn_score(B, sel)]})
M["viz_n_items"] = int(sel.sum())
# relation of the two factors with popularity and mean rating
mmean = np.array([df.loc[df["Title"] == t, "Rating"].mean() for t in etitles[sel]]) if False else None
ms = piv.mean(1).to_numpy()[[tix[t] for t in etitles]]
M["d2_corr"] = {"f1_pop": float(np.corrcoef(B2[:, 0], np.log10(ecnt))[0, 1]), "f2_pop": float(np.corrcoef(B2[:, 1], np.log10(ecnt))[0, 1]),
                "f1_mean": float(np.corrcoef(B2[:, 0], ms)[0, 1]), "f2_mean": float(np.corrcoef(B2[:, 1], ms)[0, 1])}
# genre centroids in d = 2 space (movies of that first genre)
gc = pd.DataFrame(B2[sel], columns=["f1", "f2"]); gc["g"] = gen_first[sel]
M["d2_genre_centroids"] = gc.groupby("g")[["f1", "f2"]].mean().loc[main_g].round(2)
M["d2_genre_std"] = gc[["f1", "f2"]].std().round(2).to_dict()

fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.9))
for a, Z, ttl in [(ax[0], B2, "MF embeddings, d = 2"), (ax[1], P4, "PCA of the d = 4 embeddings"), (ax[2], tsne, "t-SNE of the d = 4 embeddings")]:
    a.scatter(Z[sel, 0], Z[sel, 1], s=5, color="#d0d5dc")
    for g_ in main_g:
        mk = sel & (gen_first == g_); a.scatter(Z[mk, 0], Z[mk, 1], s=7, color=PAL[g_], label=g_)
    a.set_title(ttl); a.set_xticks([]); a.set_yticks([])
ax[0].legend(fontsize=6.5, markerscale=1.6, loc="best")
plt.tight_layout(); plt.savefig("figs/emb_items.png", dpi=170); plt.close()

# labelled view of d = 2 for famous movies
lab = ["Toy Story (1995)", "Liar Liar (1997)", "Matrix, The (1999)", "Star Wars: Episode IV - A New Hope (1977)", "Godfather, The (1972)", "Pulp Fiction (1994)",
       "Silence of the Lambs, The (1991)", "Fargo (1996)", "Titanic (1997)", "Aliens (1986)", "Schindler's List (1993)", "Lion King, The (1994)", "Dumb & Dumber (1994)",
       "Terminator 2: Judgment Day (1991)", "Casablanca (1942)", "American Beauty (1999)", "Jurassic Park (1993)"]
lab = [t for t in lab if t in etix]
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
ax[0].scatter(B2[sel, 0], B2[sel, 1], s=5, color="#d0d5dc")
for t in lab:
    p_ = B2[etix[t]]; ax[0].scatter(*p_, s=18, color=NAVY if False else BLUE); nm = {"Star Wars: Episode IV - A New Hope": "Star Wars IV", "Terminator 2: Judgment Day": "Terminator 2", "Silence of the Lambs, The": "Silence of Lambs", "Matrix, The": "Matrix", "Godfather, The": "Godfather", "Lion King, The": "Lion King"}.get(t.split(" (")[0], t.split(" (")[0])
    off = {"Matrix": (4, 5), "Toy Story": (4, -9), "Terminator 2": (-8, 6), "Star Wars IV": (-4, -10), "Silence of Lambs": (4, -9)}.get(nm, (3, 3))
    ax[0].annotate(nm, p_, fontsize=6.8, xytext=off, textcoords="offset points")
ax[0].set_title("Famous movies in the d = 2 item space"); ax[0].set_xlabel("factor 1"); ax[0].set_ylabel("factor 2")
ug = users.loc[umap, "Gender"].to_numpy(); ua = users.loc[umap, "AgeGroup"].to_numpy()
ax[1].scatter(A2[ug == "M", 0], A2[ug == "M", 1], s=3, alpha=.35, color=BLUE, label="Male"); ax[1].scatter(A2[ug == "F", 0], A2[ug == "F", 1], s=3, alpha=.5, color=RED, label="Female")
ax[1].set_title("Users in the d = 2 user space"); ax[1].set_xlabel("factor 1"); ax[1].set_ylabel("factor 2"); ax[1].legend(fontsize=7, markerscale=3)
plt.tight_layout(); plt.savefig("figs/emb_labelled.png", dpi=170); plt.close()
M["d2_user_gender_centroids"] = pd.DataFrame(A2, columns=["f1", "f2"]).assign(g=ug).groupby("g").mean().round(3)
M["d2_user_age_centroids"] = pd.DataFrame(A2, columns=["f1", "f2"]).assign(g=ua).groupby("g").mean().round(3)
M["d2_user_std"] = pd.DataFrame(A2, columns=["f1", "f2"]).std().round(3).to_dict()
M["d2_labelled_positions"] = pd.DataFrame({t.split(" (")[0]: B2[etix[t]] for t in lab}, index=["f1", "f2"]).T.round(2)
log("viz", M["viz_scores"].to_dict("list"), M["d2_corr"])

# ------------------------------------------------------------------ user-based approach for a new user (demonstration profile)
new_user = {"Matrix, The (1999)": 5, "Star Wars: Episode IV - A New Hope (1977)": 5, "Terminator 2: Judgment Day (1991)": 4, "Aliens (1986)": 5,
            "Blade Runner (1982)": 4, "Back to the Future (1985)": 4, "Toy Story (1995)": 3, "Fargo (1996)": 2, "Titanic (1997)": 2, "Jurassic Park (1993)": 4}
for t in new_user: assert t in tix, t
nu = pd.Series(new_user)
nix = [tix[t] for t in nu.index]
Rm_u = R_.T                                              # users x items
common = OBS[nix].sum(0)                                  # users x (# of the new user's movies they rated)
order = np.argsort(-common, kind="stable")
M["ub_common_dist"] = {"max": int(common.max()), "users_with_all": int((common == len(nix)).sum()), "users_ge5": int((common >= 5).sum())}
top100 = order[:100]
def pearson_new(u):
    m = OBS[nix, u]
    if m.sum() < 3: return np.nan
    a = nu.values[m].astype(float); b = R_[np.array(nix)[m], u]
    if a.std() == 0 or b.std() == 0: return np.nan
    return float(np.corrcoef(a, b)[0, 1])
sims = pd.Series({uids[u]: pearson_new(u) for u in top100}).dropna()
M["ub_n_sim"] = int(len(sims)); M["ub_sim_desc"] = sims.describe().round(3).to_dict()
top10 = sims.sort_values(ascending=False).head(10)
M["ub_top10"] = pd.DataFrame({"User": top10.index, "Similarity": top10.values.round(3), "Common movies": [int(common[uix[u]]) for u in top10.index],
                              "Gender": users.loc[top10.index, "Gender"].values, "Age group": users.loc[top10.index, "AgeGroup"].values})
sub = df[df["UserID"].isin(top10.index) & ~df["Title"].isin(nu.index)].copy()
sub["sim"] = sub["UserID"].map(top10)
sub["w"] = sub["Rating"] * sub["sim"]
g = sub.groupby("Title").agg(weighted=("w", "sum"), sim_sum=("sim", "sum"), raters=("UserID", "size"))
g["score"] = g["weighted"] / g["sim_sum"]
M["ub_candidates"] = int(len(g))
rec = g[g["raters"] >= 3].sort_values(["score", "raters"], ascending=False).head(10)
M["ub_rec"] = pd.DataFrame({"Movie": rec.index, "Score": rec["score"].round(2).values, "Neighbours who rated": rec["raters"].values, "Genres": movies.loc[rec.index, "Genres"].values})
M["ub_rec_min_raters"] = 3
M["new_user"] = nu
M["ub_rec_all"] = g.sort_values("score", ascending=False).head(5)
log("user-based\n", M["ub_rec"])

# ------------------------------------------------------------------ misc: sparse representation example
d_ = np.array([[1, 0], [3, 7]]); c_ = csr_matrix(d_)
M["csr_example"] = {"data": c_.data.tolist(), "indices": c_.indices.tolist(), "indptr": c_.indptr.tolist(), "coo_row": coo_matrix(d_).row.tolist(), "coo_col": coo_matrix(d_).col.tolist(),
                    "roundtrip": bool((c_.toarray() == d_).all())}
M["seeds"] = SEEDS
pickle.dump(M, open("model_results.pkl", "wb"))
log("done")
