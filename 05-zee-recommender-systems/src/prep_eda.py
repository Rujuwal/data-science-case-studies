"""Part 1: read, format, merge, clean, feature engineering, EDA."""
import pickle, re, warnings, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", font_scale=0.9)
BLUE, RED, GREY, GREEN, ORANGE = "#2f5d8c", "#c0392b", "#8a99a8", "#2e8b57", "#e08e2b"
os.makedirs("figs", exist_ok=True)
R = {}

AGE = {1: "Under 18", 18: "18-24", 25: "25-34", 35: "35-44", 45: "45-49", 50: "50-55", 56: "56+"}
OCC = {0: "other / not specified", 1: "academic/educator", 2: "artist", 3: "clerical/admin", 4: "college/grad student", 5: "customer service",
       6: "doctor/health care", 7: "executive/managerial", 8: "farmer", 9: "homemaker", 10: "K-12 student", 11: "lawyer", 12: "programmer",
       13: "retired", 14: "sales/marketing", 15: "scientist", 16: "self-employed", 17: "technician/engineer", 18: "tradesman/craftsman",
       19: "unemployed", 20: "writer"}

# ------------------------------------------------------------------ read
# fields are separated by '::'. The Scaler copy of the files has a header line, the original GroupLens
# ml-1m files do not, so the header is skipped only when the first line does not start with a digit.
def hdr(path):
    with open(path, encoding="ISO-8859-1") as f:
        return 0 if f.readline()[:1].isdigit() else 1

ratings = pd.read_csv("ratings.dat", sep="::", engine="python", skiprows=hdr("ratings.dat"), names=["UserID", "MovieID", "Rating", "Timestamp"])
users = pd.read_csv("users.dat", sep="::", engine="python", skiprows=hdr("users.dat"), names=["UserID", "Gender", "Age", "Occupation", "Zip"], dtype={"Zip": str})
movies = pd.read_csv("movies.dat", sep="::", engine="python", skiprows=hdr("movies.dat"), names=["MovieID", "Title", "Genres"], encoding="ISO-8859-1")
R["shapes"] = {"ratings": ratings.shape, "users": users.shape, "movies": movies.shape}
R["dtypes"] = {"ratings": ratings.dtypes.astype(str).to_dict(), "users": users.dtypes.astype(str).to_dict(), "movies": movies.dtypes.astype(str).to_dict()}
R["nulls"] = {"ratings": int(ratings.isna().sum().sum()), "users": int(users.isna().sum().sum()), "movies": int(movies.isna().sum().sum())}
R["dup_pairs"] = int(ratings.duplicated(["UserID", "MovieID"]).sum())
R["dup_users"] = int(users.duplicated("UserID").sum()); R["dup_movie_ids"] = int(movies.duplicated("MovieID").sum())
R["dup_titles"] = int(movies.duplicated("Title").sum())
R["rating_values"] = sorted(ratings["Rating"].unique().tolist())
per_user = ratings.groupby("UserID").size()
R["min_ratings_user"] = int(per_user.min()); R["max_ratings_user"] = int(per_user.max())
R["users_in_ratings"] = int(ratings["UserID"].nunique()); R["movies_rated"] = int(ratings["MovieID"].nunique())
R["orphan_ratings_users"] = int((~ratings["UserID"].isin(users["UserID"])).sum())
R["orphan_ratings_movies"] = int((~ratings["MovieID"].isin(movies["MovieID"])).sum())
R["movies_never_rated"] = int((~movies["MovieID"].isin(ratings["MovieID"])).sum())
R["ts_range"] = (pd.to_datetime(ratings["Timestamp"].min(), unit="s"), pd.to_datetime(ratings["Timestamp"].max(), unit="s"))
R["sparsity"] = 1 - len(ratings) / (R["users_in_ratings"] * R["movies_rated"])
R["mean_rating"] = float(ratings["Rating"].mean())

# ------------------------------------------------------------------ feature engineering on the tables, then merge
movies["ReleaseYear"] = movies["Title"].str.extract(r"\((\d{4})\)\s*$")[0].astype(int)
movies["Name"] = movies["Title"].str.replace(r"\s*\(\d{4}\)\s*$", "", regex=True)
movies["Decade"] = (movies["ReleaseYear"] // 10) * 10
movies["GenreList"] = movies["Genres"].str.split("|")
movies["NGenres"] = movies["GenreList"].str.len()
users["AgeGroup"] = users["Age"].map(AGE)
users["OccupationName"] = users["Occupation"].map(OCC)
ratings["RatedAt"] = pd.to_datetime(ratings["Timestamp"], unit="s")
ratings["RatingYear"] = ratings["RatedAt"].dt.year

df = ratings.merge(users, on="UserID", how="left").merge(movies, on="MovieID", how="left")
R["merged_shape"] = df.shape
R["merged_nulls"] = int(df[["Gender", "Age", "Title", "Genres"]].isna().sum().sum())
df["MovieAgeAtRating"] = df["RatingYear"] - df["ReleaseYear"]
R["neg_movie_age"] = int((df["MovieAgeAtRating"] < 0).sum())
R["release_range"] = (int(movies["ReleaseYear"].min()), int(movies["ReleaseYear"].max()))
df.to_pickle("merged.pkl"); movies.to_pickle("movies_clean.pkl"); users.to_pickle("users_clean.pkl")
R["merged_cols"] = list(df.columns)
R["zip_len"] = users["Zip"].str.len().value_counts().to_dict()

# ------------------------------------------------------------------ questionnaire items
age_r = df.groupby("AgeGroup").size().reindex(list(AGE.values()))
age_u = users.groupby("AgeGroup").size().reindex(list(AGE.values()))
R["age_ratings"] = age_r; R["age_users"] = age_u; R["age_per_user"] = (age_r / age_u).round(1)
occ_r = df.groupby("OccupationName").size().sort_values(ascending=False)
occ_u = users.groupby("OccupationName").size()
R["occ_ratings"] = occ_r; R["occ_users"] = occ_u.reindex(occ_r.index)
R["gender_users"] = users["Gender"].value_counts(); R["gender_ratings"] = df["Gender"].value_counts()
R["decade_catalog"] = movies.groupby("Decade").size()
rated_ids = ratings["MovieID"].unique()
R["decade_rated"] = movies[movies["MovieID"].isin(rated_ids)].groupby("Decade").size()
R["decade_ratings"] = df.groupby("Decade").size()
cnt = df.groupby("Title").size().sort_values(ascending=False)
R["most_rated"] = cnt.head(10)
mv = df.groupby("Title")["Rating"].agg(count="size", mean="mean")
R["movie_stats"] = mv
C = mv["mean"].mean(); m_ = mv["count"].quantile(.9)
mv["wr"] = mv["count"] / (mv["count"] + m_) * mv["mean"] + m_ / (mv["count"] + m_) * mv["mean"].mean()
R["wr_m"] = float(m_); R["wr_C"] = float(C)
R["top_wr"] = mv.sort_values("wr", ascending=False).head(10)
R["top_mean_min100"] = mv[mv["count"] >= 100].sort_values("mean", ascending=False).head(10)
R["top_mean_any"] = mv.sort_values(["mean", "count"], ascending=False).head(8)
R["movies_lt_5"] = int((mv["count"] < 5).sum()); R["movies_ge_100"] = int((mv["count"] >= 100).sum()); R["movies_ge_1000"] = int((mv["count"] >= 1000).sum())
R["movie_count_desc"] = mv["count"].describe(percentiles=[.5, .9]).to_dict()
R["user_count_desc"] = per_user.describe(percentiles=[.5, .9]).to_dict()
R["corr_count_mean"] = float(np.corrcoef(np.log10(mv["count"]), mv["mean"])[0, 1])
R["avg_by_age"] = df.groupby("AgeGroup")["Rating"].mean().reindex(list(AGE.values())).round(3)
R["avg_by_gender"] = df.groupby("Gender")["Rating"].mean().round(3)
R["avg_by_occ"] = df.groupby("OccupationName")["Rating"].mean().sort_values().round(3)
R["avg_by_decade"] = df.groupby("Decade")["Rating"].mean().round(3)
R["ratings_by_year"] = df.groupby("RatingYear").size()
R["rating_dist"] = df["Rating"].value_counts().sort_index()

# genres
gm = movies.explode("GenreList")
R["genre_movies"] = gm.groupby("GenreList").size().sort_values(ascending=False)
gr = df.assign(G=df["GenreList"]).explode("G")
R["genre_ratings"] = gr.groupby("G").size().reindex(R["genre_movies"].index)
R["genre_mean"] = gr.groupby("G")["Rating"].mean().reindex(R["genre_movies"].index)
R["n_genres"] = int(R["genre_movies"].size)
R["multi_genre_share"] = float((movies["NGenres"] > 1).mean())
R["gender_genre_gap"] = (gr[gr["Gender"] == "F"].groupby("G")["Rating"].mean() - gr[gr["Gender"] == "M"].groupby("G")["Rating"].mean()).sort_values()
R["genre_share_by_gender"] = (gr.groupby(["Gender", "G"]).size().unstack(0).pipe(lambda t: t / t.sum()) * 100).round(1)

# ------------------------------------------------------------------ figures
fig, ax = plt.subplots(1, 3, figsize=(11, 3.1))
rd = R["rating_dist"]; ax[0].bar(rd.index.astype(str), rd.values, color=BLUE); ax[0].set_title("Ratings by star value"); ax[0].set_xlabel("rating"); ax[0].set_ylabel("count")
for i, v in enumerate(rd.values): ax[0].text(i, v + 5000, f"{v / len(df) * 100:.0f}%", ha="center", fontsize=8)
ax[1].hist(per_user, bins=np.logspace(np.log10(20), np.log10(per_user.max()), 40), color=BLUE); ax[1].set_xscale("log"); ax[1].set_title("Ratings per user"); ax[1].set_xlabel("ratings (log)")
ax[2].hist(mv["count"], bins=np.logspace(0, np.log10(mv["count"].max()), 40), color=BLUE); ax[2].set_xscale("log"); ax[2].set_title("Ratings per movie"); ax[2].set_xlabel("ratings (log)")
plt.tight_layout(); plt.savefig("figs/dist.png", dpi=170); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.6), gridspec_kw={"width_ratios": [1, 1.6, 0.8]})
ax[0].bar(age_r.index, age_r.values / 1e3, color=BLUE); ax[0].set_title("Ratings by age group (thousands)"); ax[0].tick_params(axis="x", labelrotation=45)
o = occ_r[::-1]; ax[1].barh(o.index, o.values / 1e3, color=BLUE); ax[1].set_title("Ratings by occupation (thousands)"); ax[1].tick_params(axis="y", labelsize=7.5)
g = R["gender_ratings"]; gu = R["gender_users"]
xx = np.arange(2); ax[2].bar(xx - .2, [gu["M"] / gu.sum() * 100, gu["F"] / gu.sum() * 100], .4, color=BLUE, label="users"); ax[2].bar(xx + .2, [g["M"] / g.sum() * 100, g["F"] / g.sum() * 100], .4, color=ORANGE, label="ratings")
ax[2].set_xticks(xx); ax[2].set_xticklabels(["Male", "Female"]); ax[2].set_title("Gender share (%)"); ax[2].legend(fontsize=7)
plt.tight_layout(); plt.savefig("figs/demo.png", dpi=170); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.2))
dc = R["decade_catalog"]; ax[0].bar(dc.index.astype(str) + "s", dc.values, color=BLUE); ax[0].set_title("Movies in catalogue by decade"); ax[0].tick_params(axis="x", labelrotation=45)
dr = R["decade_ratings"]; ax[1].bar(dr.index.astype(str) + "s", dr.values / 1e3, color=ORANGE); ax[1].set_title("Ratings by movie decade (thousands)"); ax[1].tick_params(axis="x", labelrotation=45)
ry = R["ratings_by_year"]; ax[2].bar(ry.index.astype(str), ry.values / 1e3, color=GREEN); ax[2].set_title("Ratings by year of rating (thousands)")
plt.tight_layout(); plt.savefig("figs/time.png", dpi=170); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.6))
gmv = R["genre_movies"][::-1]; ax[0].barh(gmv.index, gmv.values, color=BLUE); ax[0].set_title("Movies per genre"); ax[0].tick_params(axis="y", labelsize=7.5)
gg = R["genre_ratings"][::-1]; ax[1].barh(gg.index, gg.values / 1e3, color=ORANGE); ax[1].set_title("Ratings per genre (thousands)"); ax[1].tick_params(axis="y", labelsize=7.5)
gme = R["genre_mean"].sort_values()
ax[2].barh(gme.index, gme.values, color=GREEN); ax[2].set_xlim(3.0, 4.2); ax[2].set_title("Mean rating per genre"); ax[2].tick_params(axis="y", labelsize=7.5)
plt.tight_layout(); plt.savefig("figs/genres.png", dpi=170); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
hb = ax[0].hexbin(mv["count"], mv["mean"], xscale="log", gridsize=45, cmap="Blues", mincnt=1, bins="log")
ax[0].set_xlabel("number of ratings (log scale)"); ax[0].set_ylabel("average rating"); ax[0].set_title("Average rating vs number of ratings (per movie)"); plt.colorbar(hb, ax=ax[0], fraction=.04)
ax[1].bar(["Under 18", "18-24", "25-34", "35-44", "45-49", "50-55", "56+"], R["avg_by_age"].values, color=BLUE); ax[1].set_ylim(3.3, 3.8); ax[1].set_title("Mean rating by age group"); ax[1].tick_params(axis="x", labelrotation=45)
plt.tight_layout(); plt.savefig("figs/avg_vs_count.png", dpi=170); plt.close()

pickle.dump(R, open("eda_results.pkl", "wb"))
print(R["shapes"], R["merged_shape"], R["nulls"], R["dup_pairs"], R["min_ratings_user"], R["movies_never_rated"], R["orphan_ratings_movies"], R["neg_movie_age"], R["release_range"], R["dup_titles"])
print(R["age_ratings"].to_dict()); print(R["occ_ratings"].head(5).to_dict()); print(R["gender_users"].to_dict(), R["gender_ratings"].to_dict())
print(R["decade_catalog"].to_dict()); print(R["decade_rated"].to_dict()); print(R["most_rated"].head(5).to_dict()); print(R["corr_count_mean"], R["sparsity"])
print(R["top_wr"]); print(R["top_mean_any"]); print(R["avg_by_age"].to_dict(), R["avg_by_gender"].to_dict())
