import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Image, Table,
                                TableStyle, KeepTogether, ListFlowable, ListItem)
from PIL import Image as PILImage

OUT = "Zee_RecommenderSystems_RujuwalGarg.pdf"
R = pickle.load(open("eda_results.pkl", "rb"))
M = pickle.load(open("model_results.pkl", "rb"))
sns.set_theme(style="whitegrid", font_scale=0.9)
BLUE, RED, GREY_, GREEN, ORANGE = "#2f5d8c", "#c0392b", "#8a99a8", "#2e8b57", "#e08e2b"

# ---------------------------------------------------------------- two extra figures
dsw = M["d_sweep"]; mfr = M["mf_results"]
fig_, ax = plt.subplots(1, 2, figsize=(11, 3.2))
ax[0].plot(dsw.index, dsw["RMSE"], marker="o", color=BLUE); ax[0].scatter([4], [dsw.loc[4, "RMSE"]], s=90, color=RED, zorder=5, label="d = 4 (required)")
ax[0].set_xscale("log", base=2); ax[0].set_xticks(dsw.index); ax[0].set_xticklabels(dsw.index); ax[0].set_xlabel("number of factors d"); ax[0].set_ylabel("test RMSE")
ax[0].set_title("cmfrec: test RMSE against d (same regularisation)"); ax[0].legend(fontsize=8)
names = ["Global mean", "User + item\nbias only", "Surprise SVD\nd = 4", "cmfrec ALS\nd = 4"]
ax[1].bar(names, mfr["RMSE"].values, color=[GREY_, GREY_, BLUE, GREEN])
for i, v in enumerate(mfr["RMSE"].values): ax[1].text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
ax[1].set_ylim(0.6, 1.2); ax[1].set_title("Test RMSE by model (lower is better)"); ax[1].tick_params(axis="x", labelsize=8)
plt.tight_layout(); plt.savefig("figs/mf_compare.png", dpi=170); plt.close()

bn = M["bench"]
fig_, ax = plt.subplots(1, 3, figsize=(11.5, 3.2))
lab = ["Random", "Pearson\npairwise", "Pearson\nzero-filled", "Cosine\nKNN", "Adjusted\ncosine", "MF d = 4\nembeddings"]
cols_ = [GREY_, ORANGE, BLUE, BLUE, ORANGE, RED]
for a, c, t in zip(ax, ["Genre overlap (Jaccard)", "Neighbours sharing a genre", "Mean gap in release year"], ["Genre overlap with the movie (higher is better)", "Share of neighbours with a common genre", "Mean gap in release year (years, lower is better)"]):
    a.bar(lab, bn[c].values, color=cols_); a.set_title(t, fontsize=8.5); a.tick_params(axis="x", labelsize=6.8)
    for i, v in enumerate(bn[c].values): a.text(i, v * 1.02, f"{v:.2f}" if v < 3 else f"{v:.1f}", ha="center", fontsize=7)
plt.tight_layout(); plt.savefig("figs/bench.png", dpi=170); plt.close()

# ---------------------------------------------------------------- styles and helpers
NAVY = colors.HexColor("#1f3a5f"); LIGHT = colors.HexColor("#eef3f9"); GREY = colors.HexColor("#8a94a3")
body = ParagraphStyle("body", fontName="Helvetica", fontSize=9.3, leading=13, spaceAfter=5, alignment=TA_LEFT)
small = ParagraphStyle("small", parent=body, fontSize=8, leading=10.5, textColor=colors.HexColor("#444444"))
cell = ParagraphStyle("cell", parent=body, fontSize=8, leading=10, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold", textColor=colors.white)
cellbc = ParagraphStyle("cellbc", parent=cellb, alignment=1)
title = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=NAVY, spaceAfter=4)
subtitle = ParagraphStyle("sub", fontName="Helvetica", fontSize=10.5, leading=14, textColor=GREY, spaceAfter=10)
h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=14, leading=18, textColor=NAVY, spaceBefore=10, spaceAfter=6, keepWithNext=1)
h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11, leading=14, textColor=NAVY, spaceBefore=8, spaceAfter=4, keepWithNext=1)
cap = ParagraphStyle("cap", parent=small, fontName="Helvetica-Oblique", alignment=1, spaceBefore=3, spaceAfter=8)
code = ParagraphStyle("code", parent=body, fontName="Courier", fontSize=7.6, leading=9.6, backColor=colors.HexColor("#f3f5f8"), borderPadding=4, spaceBefore=3, spaceAfter=8, leftIndent=4)


def P(t, s=body): return Paragraph(t, s)
def bullets(items, s=body):
    return ListFlowable([ListItem(Paragraph(i, s), leftIndent=12) for i in items], bulletType="bullet", bulletFontSize=6, leftIndent=12, bulletOffsetY=-1)
def fig(path, w_cm=16.6):
    im = PILImage.open(path); w, h = im.size
    return Image(path, width=w_cm * cm, height=w_cm * cm * h / w)
def pct(x, d=1): return f"{x * 100:.{d}f}%"
def n0(x): return f"{int(round(x)):,}"
def table(rows, colw=None, hdr=True, left=(0,), font=8):
    data = []
    for ri, r in enumerate(rows):
        if hdr and ri == 0:
            data.append([Paragraph(str(c), cellb if ci in left else cellbc) for ci, c in enumerate(r)])
        else:
            data.append([Paragraph(str(c), cell) if isinstance(c, str) and len(str(c)) > 24 else c for c in r])
    t = Table(data, colWidths=colw, repeatRows=1 if hdr else 0)
    st = [("FONTSIZE", (0, 0), (-1, -1), font), ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
          ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#c4ccd8")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5), ("ALIGN", (0, 0), (-1, -1), "CENTER")] + \
         [("ALIGN", (c, 0), (c, -1), "LEFT") for c in left]
    if hdr:
        st += [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT])]
    t.setStyle(TableStyle(st)); return t


def footer(canvas, doc):
    canvas.saveState(); canvas.setFont("Helvetica", 7.5); canvas.setFillColor(GREY)
    canvas.drawString(1.8 * cm, 1.1 * cm, "Zee | Movie recommender systems")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"Page {doc.page}")
    canvas.setStrokeColor(colors.HexColor("#d5dbe5")); canvas.line(1.8 * cm, 1.5 * cm, A4[0] - 1.8 * cm, 1.5 * cm); canvas.restoreState()


doc = BaseDocTemplate(OUT, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.9 * cm,
                      title="Zee: Movie Recommender Systems", author="Rujuwal Garg")
doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)], onPage=footer)])
W = doc.width

# ---------------------------------------------------------------- numbers
sh = R["shapes"]; nU, nI, nR = 6040, R["movies_rated"], sh["ratings"][0]
male_u = R["gender_users"]["M"] / R["gender_users"].sum(); male_r = R["gender_ratings"]["M"] / R["gender_ratings"].sum()
age_top = R["age_ratings"].idxmax(); age_share = R["age_ratings"].max() / nR
occ_top = R["occ_ratings"].index[0]; occ_second = R["occ_ratings"].index[1]
dec = R["decade_catalog"]; dec90 = dec[1990]
top_movie = R["most_rated"].index[0]; top_cnt = int(R["most_rated"].iloc[0])
liar_p = M["pearson_zero"]["Liar Liar (1997)"]; liar_c = M["knn"]["Liar Liar (1997)"]; liar_pw = M["pearson"]["Liar Liar (1997)"]
liar_e = M["emb"]["Liar Liar (1997)"]; liar_a = M["adj"]["Liar Liar (1997)"]
cm4, sv4, bias = mfr.loc["cmfrec ALS, d = 4"], mfr.loc["Surprise SVD, d = 4"], mfr.loc["User + item bias only"]
gm = mfr.loc["Global mean"]
SPL = M["split"]
def short(t, n=44): return t if len(t) <= n else t[: n - 1] + "..."
SHORT8 = ["American Beauty", "Star Wars IV", "Star Wars V", "Star Wars VI", "Jurassic Park", "Saving Pvt Ryan", "Terminator 2", "The Matrix"]
SHORTC = ["Am. Beauty", "SW IV", "SW V", "SW VI", "Jur. Park", "Pvt Ryan", "Term. 2", "Matrix"]
bn = M["bench"]

S = []
# ================================================================= 1 summary
S += [P("Business Case: Zee - Recommender Systems", title),
      P("Item-based, user-based and matrix factorization recommenders on the MovieLens 1M ratings | Rujuwal Garg", subtitle),
      P("1. Executive summary", h1),
      P(f"The data hold {nR:,} ratings (1 to 5 stars) from {nU:,} users on {nI:,} movies, made between April 2000 and February 2003. Every user rated at least 20 movies. The user-movie matrix is {pct(R['sparsity'])} empty, "
        "which is why a recommender is needed: each user has seen only a sliver of the catalogue."),
      bullets([
          f"<b>Who rates.</b> The {age_top} age group gives the most ratings ({n0(R['age_ratings'].max())}, {pct(age_share, 0)}), and the top profession is {occ_top} ({n0(R['occ_ratings'].iloc[0])}), "
          f"with 'other / not specified' a hair behind. {pct(male_u, 0)} of users are male and they give {pct(male_r, 0)} of the ratings. The 1990s hold {n0(dec90)} of {n0(dec.sum())} movies ({pct(dec90 / dec.sum(), 0)}). "
          f"The most rated movie is {top_movie} ({n0(top_cnt)} ratings).",
          f"<b>Item-based collaborative filtering works well for 'more like this'.</b> For Liar Liar, both Pearson and cosine similarity return {liar_p['Movie'].iloc[0].split(' (')[0]}, "
          f"{liar_p['Movie'].iloc[1].split(' (')[0]} and {liar_p['Movie'].iloc[2].split(' (')[0]} (in slightly different orders), all 1990s family and slapstick comedies. "
          f"On 400 test movies, {pct(bn.loc['Cosine, zero-filled (KNN)', 'Neighbours sharing a genre'], 0)} of cosine neighbours share a genre with the query movie, against {pct(bn.loc['Random (baseline)', 'Neighbours sharing a genre'], 0)} for random picks. Genres were never given to the model.",
          f"<b>Matrix factorization predicts ratings best.</b> With d = 4 factors and a random 80/20 split, cmfrec (ALS) reaches <b>RMSE {cm4['RMSE']:.3f}</b> and <b>MAPE {cm4['MAPE']:.1f}%</b> on {n0(SPL['test'] - SPL['cold_dropped'])} held-out ratings; "
          f"Surprise SVD gives RMSE {sv4['RMSE']:.3f} and MAPE {sv4['MAPE']:.1f}%. Predicting the global mean gives RMSE {gm['RMSE']:.3f}, and user and movie biases alone give {bias['RMSE']:.3f}.",
          f"<b>But the d = 4 embeddings are poor for finding similar movies.</b> Only {pct(bn.loc['MF embeddings d = 4 (cosine)', 'Neighbours sharing a genre'], 0)} of their neighbours share a genre, against {pct(bn.loc['Cosine, zero-filled (KNN)', 'Neighbours sharing a genre'], 0)} for plain cosine. "
          "Four numbers can encode broad taste axes (blockbuster against serious film, light against dark) but not the fine structure that tells Liar Liar from a war film.",
          "<b>Recommendation in one line:</b> use item-based cosine similarity for 'because you watched' rows, matrix factorization to rank and predict ratings for logged-in users, "
          "and fall back to popular and genre-based lists for new users, who need a short onboarding quiz."]),
      Spacer(1, 4)]

# ================================================================= 2 problem + data
S += [P("2. Problem definition", h1),
      P("Zee wants to keep viewers watching by suggesting movies they are likely to enjoy. The task is to build and compare recommenders from past ratings: (1) item-based with Pearson correlation, "
        "(2) item-based and user-based with cosine similarity, including a nearest-neighbour model on a sparse matrix, (3) matrix factorization that predicts ratings, and (4) a user-based method for a brand-new user. "
        "Quality is judged on RMSE and MAPE for rating prediction, and by reading and benchmarking the recommended movies for 'similar movie' lists."),
      P("2.1 Reading and formatting the data", h2),
      P("The three files are plain text with <font face='Courier'>::</font> as separator and a header line each. They were read with pandas (<font face='Courier'>sep='::'</font>, <font face='Courier'>skiprows=1</font>); "
        "the movies file needs <font face='Courier'>encoding='ISO-8859-1'</font> because titles contain accented characters. The header line has to be skipped, otherwise the Rating column becomes text. "
        "<font face='Courier'>pd.read_fwf</font> is not needed because the fields are delimited, not fixed-width."),
      P("pd.read_csv('ratings.dat', sep='::', engine='python', skiprows=1, names=['UserID','MovieID','Rating','Timestamp'])<br/>"
        "pd.read_csv('users.dat', sep='::', engine='python', skiprows=1, names=['UserID','Gender','Age','Occupation','Zip'], dtype={'Zip': str})<br/>"
        "pd.read_csv('movies.dat', sep='::', engine='python', skiprows=1, names=['MovieID','Title','Genres'], encoding='ISO-8859-1')<br/>"
        "df = ratings.merge(users, on='UserID').merge(movies, on='MovieID')", code)]
dd = [["Table", "Columns", "Rows", "Notes"],
      ["ratings", "UserID, MovieID, Rating (1-5), Timestamp", n0(sh["ratings"][0]), "No missing values; no repeated (user, movie) pair"],
      ["users", "UserID, Gender (M/F), Age (7 coded bands), Occupation (21 codes), Zip", n0(sh["users"][0]), "Age and Occupation are codes; mapped to names"],
      ["movies", "MovieID, Title (with year), Genres (pipe-separated)", n0(sh["movies"][0]), f"{R['n_genres']} genres; {R['movies_never_rated']} movies were never rated"],
      ["merged", "All of the above plus the derived features in section 3", f"{R['merged_shape'][0]:,}", f"{R['merged_shape'][1]} columns, 0 missing in the merge keys"]]
S += [table(dd, colw=[2 * cm, 7.4 * cm, 2 * cm, 6 * cm], left=(0, 1, 3), font=7.8),
      P("Table 1: The three source tables and the merged dataframe (one row per rating).", cap)]

# ================================================================= 3 EDA
S += [P("3. Data cleaning, feature engineering and EDA", h1),
      P("3.1 Structure and consistency checks", h2),
      bullets([
          f"<b>Shape and types.</b> {nR:,} ratings, all integers 1 to 5; Timestamp is Unix seconds and was converted to a date. Zip codes are kept as text because they can start with zero; "
          f"{R['zip_len'][5]:,} of {nU:,} are 5-digit codes and the rest are longer (ZIP+4) or foreign, so zip was not used as a feature.",
          f"<b>Consistency.</b> No missing values in any table; 0 duplicate (user, movie) pairs; 0 duplicate movie ids or titles; every rating points to a user and a movie that exist. "
          f"All {R['movies_rated']:,} rated movies have a year in brackets in the title, and no movie was rated before it was released (checked with the rating year against the release year).",
          f"<b>Coverage.</b> {R['movies_never_rated']} of the {n0(sh['movies'][0])} catalogue movies have no ratings and cannot be recommended by any method here. "
          f"Users rated between {R['min_ratings_user']} and {n0(R['max_ratings_user'])} movies (median {R['user_count_desc']['50%']:.0f}); movies got between 1 and {n0(R['movie_count_desc']['max'])} ratings (median {R['movie_count_desc']['50%']:.0f}).",
          f"<b>Timing.</b> {pct(R['ratings_by_year'][2000] / nR, 0)} of ratings were made in 2000, so the data are a single snapshot, not a long history. Ratings are skewed to the high side: mean {R['mean_rating']:.2f}, "
          f"with 4 stars the most common value ({pct(R['rating_dist'][4] / nR, 0)})."]),
      P("3.2 Derived features", h2)]
ft = [["Feature", "How it was made", "Why"],
      ["ReleaseYear, Decade", "Regex on the title: the 4 digits in the last brackets; Decade = year // 10 x 10", "Era analysis; answers the decade question"],
      ["Name", "Title without the year", "Readable output"],
      ["GenreList, NGenres", "Genres split on '|'; count of genres", f"{pct(R['multi_genre_share'], 0)} of movies have 2 or more genres"],
      ["AgeGroup, OccupationName, Gender", "Coded values mapped with the data dictionary of the data set", "Readable demographic groups"],
      ["RatedAt, RatingYear", "Timestamp converted from Unix seconds", "Timing checks"],
      ["MovieAgeAtRating", "RatingYear - ReleaseYear", "Consistency check (no negative values)"],
      ["Average rating, number of ratings", "Group by movie title and aggregate (also by user)", "Section 3.4; popularity against quality"]]
S += [table(ft, colw=[4.2 * cm, 7.4 * cm, 5.8 * cm], left=(0, 1, 2), font=7.8),
      P("Table 2: New columns added to the merged dataframe.", cap),
      P("3.3 Who rates, and what", h2),
      fig("figs/dist.png"),
      P("Figure 1: Left: ratings by star value. Middle and right: ratings per user and per movie on log scales; both are strongly right-skewed (a few heavy users and blockbuster movies, a long tail of light ones).", cap),
      P(f"The long tail matters for modelling: {R['movies_lt_5']} movies have fewer than 5 ratings and only {R['movies_ge_100']:,} have 100 or more, so similarities for rarely rated movies are unreliable and are filtered by a minimum number of raters below."),
      fig("figs/demo.png"),
      P("Figure 2: Ratings by age group and by occupation (thousands), and gender share of users and of ratings.", cap),
      bullets([
          f"<b>Age.</b> {age_top} gives {pct(age_share, 0)} of ratings; it is also the largest group of users. Per user, 25-34 year-olds are the most active ({R['age_per_user']['25-34']:.0f} ratings per user, against {R['age_per_user']['Under 18']:.0f} for under 18 and {R['age_per_user']['56+']:.0f} for 56+). "
          f"Older users rate more generously: mean rating rises from {R['avg_by_age']['18-24']:.2f} (18-24) to {R['avg_by_age']['56+']:.2f} (56+).",
          f"<b>Occupation.</b> {occ_top} ({n0(R['occ_ratings'].iloc[0])} ratings, {R['occ_users'].iloc[0]} users) is first, followed by 'other / not specified' ({n0(R['occ_ratings'].iloc[1])}) and executive/managerial ({n0(R['occ_ratings'].iloc[2])}). "
          f"The first two are almost tied, and 'other' is not a real profession, so the top named profession is {occ_top}.",
          f"<b>Gender.</b> {pct(male_u, 1)} of users are male ({n0(R['gender_users']['M'])} of {n0(R['gender_users'].sum())}), so 'most users are male' is true. Men also rate more per head, giving {pct(male_r, 1)} of all ratings. "
          f"Women's average rating is slightly higher ({R['avg_by_gender']['F']:.2f} against {R['avg_by_gender']['M']:.2f})."]),
      fig("figs/time.png"),
      P("Figure 3: Movies in the catalogue by decade, ratings by decade of release, and ratings by year in which they were made.", cap),
      bullets([
          f"<b>Decade.</b> The 1990s dominate the catalogue with {n0(dec90)} movies ({pct(dec90 / dec.sum(), 0)}), far ahead of the 1980s ({n0(dec[1980])}), 1970s ({n0(dec[1970])}) and 1950s ({n0(dec[1950])}). Of the four options in the questionnaire, the answer is the 90s. "
          f"Release years run from {R['release_range'][0]} to {R['release_range'][1]}.",
          f"<b>Older movies score higher.</b> The mean rating falls from {R['avg_by_decade'][1940]:.2f} for 1940s movies to {R['avg_by_decade'][1990]:.2f} for 1990s movies. A likely reason is survivorship: only well-regarded old films are in the catalogue and are chosen by viewers who already like classics."]),
      fig("figs/genres.png"),
      P("Figure 4: Movies per genre, ratings per genre (thousands) and mean rating per genre (axis starts at 3.0).", cap),
      P(f"Drama ({n0(R['genre_movies']['Drama'])} movies) and Comedy ({n0(R['genre_movies']['Comedy'])}) are the largest genres. Mean rating is highest for Film-Noir ({R['genre_mean']['Film-Noir']:.2f}), Documentary ({R['genre_mean']['Documentary']:.2f}) and War ({R['genre_mean']['War']:.2f}) and lowest for Horror ({R['genre_mean']['Horror']:.2f}) and Children's ({R['genre_mean']['Children\'s']:.2f}). "
        f"Women rate Children's and Musical movies about {R['gender_genre_gap']['Children\'s']:.1f} stars higher than men do and Westerns about {abs(R['gender_genre_gap']['Western']):.1f} lower."),
      P("3.4 Average rating and number of ratings", h2),
      fig("figs/avg_vs_count.png"),
      P("Figure 5: Left: each movie's average rating against how often it was rated (darker is more movies). Right: mean rating by age group.", cap),
      P(f"Movies with few ratings have extreme averages (all of the highest raw averages, 5.0, belong to movies with 1 to 3 ratings), while heavily rated movies cluster between 3 and 4.5. "
        f"Popularity and quality are positively related (correlation of the average rating with log10 of the count is {R['corr_count_mean']:.2f}). To rank movies fairly, a weighted rating was used: "
        f"score = v/(v+m) x average + m/(v+m) x C, where v is the number of ratings, m = {R['wr_m']:.0f} (the 90th percentile of rating counts) and C = {R['wr_C']:.2f} (the mean of the movie averages). It pulls small-sample movies toward C."),
      ]
tw = R["top_wr"].head(8).reset_index()
rows = [["Rank", "Movie", "Ratings", "Average", "Weighted score"]] + [[str(i + 1), r["Title"], f"{int(r['count']):,}", f"{r['mean']:.2f}", f"{r['wr']:.2f}"] for i, r in tw.iterrows()]
S += [table(rows, colw=[1.2 * cm, 8.4 * cm, 2.2 * cm, 2.2 * cm, 3.4 * cm], left=(1,), font=7.8),
      P("Table 3: Top movies by weighted rating. All have more than 1,700 ratings and averages above 4.3.", cap)]
mr = R["most_rated"].head(8).reset_index()
rows = [["Rank", "Movie", "Ratings"]] + [[str(i + 1), r["Title"], f"{int(r[0]):,}"] for i, r in mr.iterrows()]
S += [table(rows, colw=[1.2 * cm, 11 * cm, 3 * cm], left=(1,), font=7.8),
      P(f"Table 4: Most rated movies. {top_movie} is first with {n0(top_cnt)} ratings, ahead of the three original Star Wars films.", cap)]

# ================================================================= 4 Pearson
S += [P("4. Item-based recommender with Pearson correlation", h1),
      P(f"<b>Pivot table.</b> The merged data were pivoted to one row per movie title and one column per user id, with the rating as value: {M['pivot_shape'][0]:,} movies x {M['pivot_shape'][1]:,} users. Only {M['pivot_filled_pct']:.1f}% of the cells hold a rating. "
        "<b>Imputation.</b> NaN (not rated) was replaced by 0 so that every pair of movies can be compared on the same {users} columns; the Pearson correlation between two movie rows is then computed on these filled rows "
        "(equivalent to cosine similarity after subtracting each movie's own mean). Zero is a deliberate 'no opinion' signal, not a one-star rating; the alternative of correlating only users who rated both movies is shown for comparison.".replace("{users}", f"{M['pivot_shape'][1]:,}")),
      P("<b>Method.</b> Given a movie name, find its row in the pivot table, compute the correlation of that row with every other movie row, sort in descending order and return the 5 highest (the movie itself is dropped). "
        "It is a single matrix product on the standardised rows, so it runs in a fraction of a second.")]
rows = [["#", "Movie (Pearson, NaN filled with 0)", "Pearson r", "Alternative: only users who rated both (at least 50)", "r", "Common raters"]]
for i in range(5):
    rows.append([str(i + 1), liar_p["Movie"].iloc[i], f"{liar_p['Pearson r'].iloc[i]:.3f}", liar_pw["Movie"].iloc[i], f"{liar_pw['Pearson r'].iloc[i]:.3f}", str(int(liar_pw["Common raters"].iloc[i]))])
S += [P("4.1 Five movies similar to Liar Liar (1997)", h2),
      table(rows, colw=[0.7 * cm, 4.9 * cm, 1.7 * cm, 5.6 * cm, 1.3 * cm, 2.3 * cm], left=(1, 3), font=7.8),
      P(f"Table 5: Pearson recommendations for Liar Liar ({M['pearson_n_liar']} ratings). The filled-with-zero version returns coherent comedies; the pairwise version returns noisier titles (Life, Spy Hard) because few users rated both movies.", cap),
      P("<b>Top 3 movies similar to Liar Liar (item-based): Mrs. Doubtfire (1993), Dumb &amp; Dumber (1994) and Ace Ventura: Pet Detective (1994).</b> "
        "Cosine similarity returns the same three movies in a slightly different order (section 5), so the answer is stable. All are 1990s slapstick comedies, the same genre and era as Liar Liar.")]
rows = [["Movie", "Top 5 by Pearson (NaN filled with 0)"]]
for s_ in M["seeds"][1:]:
    rows.append([s_, "; ".join(m.split(" (")[0] for m in M["pearson_zero"][s_]["Movie"])])
S += [P("4.2 Other examples", h2), table(rows, colw=[5.2 * cm, 12.2 * cm], left=(0, 1), font=7.8),
      P("Table 6: Pearson recommendations for four more movies. Sequels and same-franchise or same-director films come first, which is what a viewer would expect.", cap)]

# ================================================================= 5 Cosine
isr, usr = M["item_sim_range"], M["user_sim_range"]
S += [P("5. Recommender with cosine similarity", h1),
      P("<b>Definition.</b> Cosine similarity of two vectors is their dot product divided by the product of their lengths, i.e. the cosine of the angle between them. Rows of the pivot table (movies) give item-item similarity; "
        "columns (users) give user-user similarity. With NaN replaced by 0 and ratings between 1 and 5, all entries are non-negative, so all similarities lie between 0 and 1 "
        f"(observed: {isr[0]:.1f} to {isr[1]:.1f} for items and {usr[0]:.1f} to {usr[1]:.1f} for users). In general, for vectors with negative entries, cosine similarity lies between -1 and 1."),
      P("5.1 The similarity matrices", h2)]
im = M["item_sim_sample"].copy(); im.index = SHORT8; im.columns = SHORTC
rows = [["Movie x Movie"] + SHORTC] + [[n] + [f"{v:.2f}" for v in im.loc[n]] for n in SHORT8]
S += [table(rows, colw=[3.0 * cm] + [1.8 * cm] * 8, left=(0,), font=7.6),
      P(f"Table 7: Item-item cosine similarity ({M['item_sim_sample'].shape[0]} of the {nI:,} x {nI:,} matrix: the eight most rated movies). The three Star Wars films are the closest to each other (0.73 to 0.80); American Beauty is comparatively unlike the action films (0.51 to 0.58).", cap)]
um = M["user_sim_sample"]
rows = [["User x User"] + list(um.columns)] + [[i] + [f"{v:.2f}" for v in um.loc[i]] for i in um.index]
S += [table(rows, colw=[2.4 * cm] + [1.8 * cm] * 8, left=(0,), font=7.6),
      P(f"Table 8: User-user cosine similarity (first 8 of {nU:,} users). Similarities between individual users are low (about 0.05 to 0.3) because each user has rated a small and different set of movies; the full matrix is {nU:,} x {nU:,}.", cap),
      P("5.2 Sparse (CSR) representation", h2),
      P(f"A dense pivot of {nI:,} x {nU:,} floats takes {M['dense_bytes'] / 1e6:.0f} MB, but only {M['csr_nnz']:,} cells ({M['pivot_filled_pct']:.1f}%) are non-zero. The compressed sparse row (CSR) format "
        f"stores just the non-zero values (<font face='Courier'>data</font>), their column numbers (<font face='Courier'>indices</font>) and where each row starts in those arrays (<font face='Courier'>indptr</font>), "
        f"so it takes {M['csr_bytes'] / 1e6:.0f} MB, {M['dense_bytes'] / M['csr_bytes']:.0f} times less. Cosine similarity and nearest-neighbour search work directly on it (scipy.sparse.csr_matrix)."),
      P(f"<b>Example.</b> The dense matrix [[1, 0], [3, 7]] has non-zero values 1, 3, 7. In CSR, <font face='Courier'>data = {M['csr_example']['data']}</font>, <font face='Courier'>indices = {M['csr_example']['indices']}</font> (column of each value) and "
        f"<font face='Courier'>indptr = {M['csr_example']['indptr']}</font> (row 0 uses data[0:1], row 1 uses data[1:3]). Converting back gives the original matrix.")]
S += [P("5.3 Top-5 function and nearest-neighbour model", h2),
      P("A function <font face='Courier'>recommend(movie, n=5)</font> takes the row of the movie in the cosine matrix, sorts and returns the top 5. The second version uses scikit-learn "
        "<font face='Courier'>NearestNeighbors(metric='cosine', algorithm='brute')</font> fitted on the CSR matrix: <font face='Courier'>kneighbors</font> returns cosine distances, and similarity = 1 - distance. "
        "Brute force is the right choice for cosine distance, and with 3,706 movies it answers in milliseconds."),
      P("knn = NearestNeighbors(n_neighbors=6, metric='cosine', algorithm='brute').fit(csr_matrix(pivot.fillna(0)))<br/>"
        "dist, idx = knn.kneighbors(csr[movie_index], n_neighbors=6)   # first hit is the movie itself", code)]
rows = [["#", "Movie (cosine KNN)", "Cosine", "Ratings", "Movie (adjusted cosine)", "Cosine"]]
for i in range(5):
    rows.append([str(i + 1), liar_c["Movie"].iloc[i], f"{liar_c['Cosine similarity'].iloc[i]:.3f}", str(int(liar_c["Ratings"].iloc[i])), liar_a["Movie"].iloc[i], f"{liar_a['Adj. cosine'].iloc[i]:.3f}"])
S += [table(rows, colw=[0.7 * cm, 5.2 * cm, 1.5 * cm, 1.6 * cm, 6.3 * cm, 1.5 * cm], left=(1, 4), font=7.8),
      P("Table 9: Five movies similar to Liar Liar. Left: plain cosine on the sparse matrix (the required model). Right: adjusted cosine, which subtracts each user's mean rating first so that generous and harsh raters are comparable (movies with at least 50 ratings).", cap)]
rows = [["Movie", "Top 5 by cosine KNN"]]
for s_ in M["seeds"][1:]:
    rows.append([s_, "; ".join(m.split(" (")[0] for m in M["knn"][s_]["Movie"])])
S += [table(rows, colw=[5.2 * cm, 12.2 * cm], left=(0, 1), font=7.8),
      P("Table 10: Cosine KNN recommendations for the other four example movies.", cap),
      P("5.4 Which similarity is better? A benchmark", h2),
      P(f"There is no ground truth for 'similar movie', so a proxy was used on {M['n_targets']} randomly chosen movies with 200 or more ratings, searching among the {n0(M['n_cand'])} movies with 50 or more ratings: "
        "how much the genres of the five neighbours overlap with the genres of the query movie (Jaccard index), how many neighbours share at least one genre, and the gap in release year. Genres were not used to build any of the models, so this is an independent check."),
      fig("figs/bench.png"),
      P("Figure 6: Neighbour quality by method. Zero-filled Pearson and cosine are the best and almost identical; pairwise Pearson and MF d = 4 embeddings are only modestly better than random.", cap),
      P(f"Cosine and zero-filled Pearson find neighbours that share a genre {pct(bn.loc['Cosine, zero-filled (KNN)', 'Neighbours sharing a genre'], 0)} of the time and are released {bn.loc['Cosine, zero-filled (KNN)', 'Mean gap in release year']:.1f} years apart on average (random: {bn.loc['Random (baseline)', 'Mean gap in release year']:.1f} years). "
        f"Adjusted cosine is a little lower on genre ({pct(bn.loc['Adjusted cosine (user-centred)', 'Neighbours sharing a genre'], 0)}) because it removes the popularity signal, which in this data carries real information about what is watched together. "
        f"Cosine neighbours are also more popular films (mean log10 count {bn.loc['Cosine, zero-filled (KNN)', 'Popularity of neighbours (log10 ratings)']:.2f} against {bn.loc['Random (baseline)', 'Popularity of neighbours (log10 ratings)']:.2f}), a known popularity bias of similarity-based recommenders.")]

# ================================================================= 6 MF
S += [P("6. Matrix factorization", h1),
      P("<b>Idea.</b> The rating matrix is approximated by r(u, i) = mu + b_u + b_i + p_u . q_i, where mu is the global mean, b_u and b_i are user and movie biases, and p_u and q_i are vectors of length d = 4 learned for each user and movie. "
        "Each of the four numbers is a hidden taste dimension. Only observed ratings enter the loss, with L2 regularisation to avoid overfitting. Two libraries were used with d = 4: "
        "<b>cmfrec</b> (alternating least squares) and <b>Surprise</b> (<font face='Courier'>SVD</font>, trained by stochastic gradient descent)."),
      P("6.1 Train/test split for matrix factorization (bonus)", h2),
      bullets([
          f"<b>What was done.</b> A random split of the rating entries (not of users or movies): 80% for training ({n0(SPL['train'])} ratings) and 20% for testing. The split is by rating because MF needs a learned vector for every user and movie it predicts; "
          f"holding out whole users or movies would leave nothing to predict with (cold start). {SPL['cold_dropped']} test ratings whose user or movie never appears in training were dropped, leaving {n0(SPL['test'] - SPL['cold_dropped'])}. The random seed is fixed (42).",
          f"<b>Tuning.</b> The regularisation strength was chosen on a validation set (10% of the training data), not on the test set: Surprise reg = {M['best_reg']} (validation RMSE {M['svd_grid'][M['best_reg']]:.3f}) and cmfrec lambda = {M['best_lam']:.0f} (validation RMSE {M['cmf_grid'][M['best_lam']]:.3f}). The final models were refit on the full 80%.",
          "<b>Alternatives.</b> A per-user holdout (hide the last 20% of each user's ratings) tests every user and mimics recommending the next items; a time-based split (train on earlier ratings, test on later ones) is the most realistic but here "
          f"{pct(R['ratings_by_year'][2000] / nR, 0)} of ratings fall in 2000, so there is little time spread to split on. K-fold cross-validation gives a more stable estimate at a higher cost."]),
      P("6.2 Metrics", h2),
      P("RMSE = sqrt(mean((actual - predicted)^2)) punishes large misses; MAPE = mean(|actual - predicted| / actual) x 100 expresses the error as a percentage of the true rating. "
        "Predictions were clipped to the 1 to 5 range. MAPE is harsher on low ratings (a 1.0-star error on a 1-star movie is 100%, on a 5-star movie 20%), so it should be compared across models, not read as an accuracy percentage.")]
rows = [["Model", "RMSE", "MAE", "MAPE (%)"]]
for k, r in mfr.iterrows(): rows.append([k, f"{r['RMSE']:.3f}", f"{r['MAE']:.3f}", f"{r['MAPE']:.1f}"])
S += [table(rows, colw=[6.6 * cm, 3 * cm, 3 * cm, 3 * cm], left=(0,), font=8),
      P(f"Table 11: Test-set error of the baselines and the two d = 4 matrix factorization models ({n0(SPL['test'] - SPL['cold_dropped'])} held-out ratings).", cap),
      fig("figs/mf_compare.png"),
      P("Figure 7: Left: cmfrec test RMSE as the number of factors d changes with the regularisation held fixed (shown for sensitivity only; the case study fixes d = 4). Right: model comparison.", cap),
      bullets([
          f"<b>Result.</b> cmfrec ALS with d = 4 has <b>RMSE {cm4['RMSE']:.3f} and MAPE {cm4['MAPE']:.1f}%</b>; Surprise SVD has RMSE {sv4['RMSE']:.3f} and MAPE {sv4['MAPE']:.1f}%. The typical miss is about {cm4['MAE']:.2f} stars.",
          f"<b>Where the gain comes from.</b> Biases alone (some users rate high, some movies are liked by everyone) cut RMSE from {gm['RMSE']:.3f} to {bias['RMSE']:.3f}. The four latent factors cut it a further {(1 - cm4['RMSE'] / bias['RMSE']) * 100:.0f}% to {cm4['RMSE']:.3f}, which is the personalisation on top of the averages.",
          f"<b>Overfitting check.</b> Surprise's training RMSE is {M['svd_train_rmse']:.3f} against {sv4['RMSE']:.3f} on test, a small gap. More factors help at first (d = 8 gives {dsw.loc[8, 'RMSE']:.3f}), but at d = 16 and 32 the test error rises again ({dsw.loc[16, 'RMSE']:.3f} and {dsw.loc[32, 'RMSE']:.3f}), a sign of overfitting unless the regularisation is raised.",
          "<b>Reading the error.</b> An RMSE near 0.86 on a 5-point scale is in the usual range for this data set. Rating-prediction error is not the same as ranking quality, so a live recommender should also be judged on precision at k or click-through."])]

# ================================================================= 7 embeddings
S += [P("7. Similarity from the matrix factorization embeddings (d = 4)", h1),
      P(f"The cmfrec model was refit on all ratings. Its factors give a 4-number embedding for each of {M['emb_shape'][0][0]:,} movies and {M['emb_shape'][1][0]:,} users. Item-item and user-user cosine similarity were recomputed on these embeddings, "
        "so each similarity now comes from 4 numbers instead of a 6,040- or 3,706-long sparse vector. The embeddings can be negative, so similarities range from -1 to 1."),
      P("7.1 Similarity matrices on the embeddings", h2)]
ie = M["emb_item_sim_sample"].copy(); ie.index = SHORT8; ie.columns = SHORTC
rows = [["Movie x Movie"] + SHORTC] + [[n] + [f"{v:.2f}" for v in ie.loc[n]] for n in SHORT8]
S += [table(rows, colw=[3.0 * cm] + [1.8 * cm] * 8, left=(0,), font=7.6),
      P(f"Table 12: Item-item cosine similarity of the d = 4 embeddings for the same eight movies as Table 7. Values are much more spread than before (median over all movie pairs {M['emb_item_sim_median']:.2f}); the Star Wars and Terminator films are close (0.94 to 0.99), and American Beauty and Jurassic Park are far apart.", cap)]
ue = M["emb_user_sim_sample"]
rows = [["User x User"] + list(ue.columns)] + [[i] + [f"{v:.2f}" for v in ue.loc[i]] for i in ue.index]
S += [table(rows, colw=[2.4 * cm] + [1.8 * cm] * 8, left=(0,), font=7.6),
      P("Table 13: User-user cosine similarity of the d = 4 embeddings for the first 8 users. In contrast to Table 8 there are strongly negative values: user 5 sits on the opposite side of the taste axis from users 1 and 3 (-0.89 and -0.93).", cap)]
rows = [["#", "Liar Liar: neighbours by embedding cosine", "Cosine"]] + [[str(i + 1), liar_e["Movie"].iloc[i], f"{liar_e['Embedding cosine'].iloc[i]:.3f}"] for i in range(5)]
S += [P("7.2 Nearest movies and users in the embedding space", h2),
      table(rows, colw=[0.7 * cm, 12.5 * cm, 2.2 * cm], left=(1,), font=7.8),
      P("Table 14: The embedding neighbours of Liar Liar are action films (Lethal Weapon 2, Die Hard 2). They share its position on the broad axes but not its genre, so the list is less useful than Tables 5 and 9.", cap),
      P(f"<b>Why the neighbours are weaker.</b> Four dimensions describe broad taste (blockbuster against serious film, light against dark), after the biases have been removed. Many different movies therefore get very similar vectors (cosine above 0.97), and the ranking among them is decided by small differences. "
        f"Genre agreement is {bn.loc['MF embeddings d = 4 (cosine)', 'Genre overlap (Jaccard)']:.2f} (Jaccard) against {bn.loc['Cosine, zero-filled (KNN)', 'Genre overlap (Jaccard)']:.2f} for cosine on the raw matrix (random is {bn.loc['Random (baseline)', 'Genre overlap (Jaccard)']:.2f}); "
        "only about half of the embedding neighbours share any genre. The embeddings are trained to predict ratings, not to place look-alike movies together, so raising d (or training an item-item model) would be the next step.")]
eu1 = M["emb_users_example"]; eu2 = M["emb_users_example2"]
def urow(e):
    p = e["profile"]; return f"User {e['uid']} ({p[0]}, {p[1]}, {p[2]})"
rows = [["Query user", "Most similar users by embedding cosine (gender, age group, occupation)"]]
for e in (eu1, eu2):
    rows.append([urow(e), "; ".join(f"{int(r.User)} ({r.Gender}, {r._4}, {r.Occupation}; {r.Cosine:.2f})" for r in e["similar"].itertuples())])
S += [table(rows, colw=[4.6 * cm, 12.8 * cm], left=(0, 1), font=7.6),
      P("Table 15: The most similar users in the embedding space are not demographic look-alikes: user 1 (a girl under 18) is matched with adults, so taste, not demographics, drives similarity. Cosine 0.99 here only means the same direction in a 4-d space.", cap)]

# ================================================================= 8 d=2
S += [P("8. Two-dimensional embeddings: plot and analysis", h1),
      P("With d = 2 the embeddings can be plotted directly. The cmfrec model was refit with d = 2 on all ratings (same regularisation); its test RMSE is " + f"{dsw.loc[2, 'RMSE']:.3f} (d = 4: {dsw.loc[4, 'RMSE']:.3f}), so two factors already keep most of the gain over biases ({bias['RMSE']:.3f})."),
      fig("figs/emb_items.png"),
      P(f"Figure 8: Movies with 200 or more ratings ({M['viz_n_items']:,} movies) in three spaces: the d = 2 embeddings, a PCA projection of the d = 4 embeddings and a t-SNE projection of the d = 4 embeddings. Points are coloured by the first listed genre for the eight largest genres; grey points are other genres.", cap),
      fig("figs/emb_labelled.png"),
      P("Figure 9: Left: well-known movies in the d = 2 item space. Right: users in the d = 2 user space, by gender.", cap)]
cg = M["d2_genre_centroids"]; dcor = M["d2_corr"]
S += [P("8.1 What the two factors mean", h2),
      bullets([
          f"<b>Factor 1 separates 'blockbuster and comedy' (low values) from 'serious and classic' (values near zero or positive).</b> Dumb &amp; Dumber (-2.05), Jurassic Park (-1.47), Terminator 2 (-1.43), Aliens (-1.26) and Star Wars (-1.21) are far left; "
          f"Schindler's List (-0.28), Casablanca (-0.16), American Beauty (-0.15) and Fargo (-0.10) are near zero. Action sits furthest left on average (mean {cg.loc['Action', 'f1']:.2f}); Drama and Romance are on the right ({cg.loc['Drama', 'f1']:.2f} and {cg.loc['Romance', 'f1']:.2f}). Factor 1 is also related to popularity (correlation {dcor['f1_pop']:.2f} with log10 of the rating count).",
          f"<b>Factor 2 separates light, mainstream films (high) from dark, acclaimed crime and drama films (low).</b> Titanic (+0.82), Liar Liar (+0.45), Jurassic Park (+0.31) and The Lion King (+0.24) are high; Pulp Fiction (-1.34), Fargo (-1.25), The Godfather (-1.04) and American Beauty (-0.91) are low. "
          f"Factor 2 correlates {dcor['f2_mean']:.2f} with a movie's average rating, so films high on this axis (mass-market comedies and family films) tend to be rated lower on average and films low on it (acclaimed crime and drama) higher. Romance, Thriller, Action and Children's have positive means on factor 2; Drama and Horror are negative.",
          "<b>The signs and orientation are arbitrary.</b> Any rotation or flip of the plane gives an equally good model, so only relative positions are meaningful, and 'factor 1' and 'factor 2' are not guaranteed to line up with the names above on another run.",
          f"<b>Users.</b> Women sit on average at ({M['d2_user_gender_centroids'].loc['F', 'f1']:+.2f}, {M['d2_user_gender_centroids'].loc['F', 'f2']:+.2f}) and men at ({M['d2_user_gender_centroids'].loc['M', 'f1']:+.2f}, {M['d2_user_gender_centroids'].loc['M', 'f2']:+.2f}), "
          f"a visible but small shift compared with the spread of users (standard deviation about {M['d2_user_std']['f1']:.2f} per axis): taste varies much more within a gender than between them. This is consistent with women rating Children's and Musical movies higher."]),
      P("8.2 Comparison with other visualisation techniques", h2)]
vs = M["viz_scores"]
rows = [["Space", "Genre overlap of the 5 nearest neighbours (Jaccard)"]] + [[r["Space"], f"{r['Genre overlap of 5 nearest neighbours']:.3f}"] for _, r in vs.iterrows()]
S += [table(rows, colw=[9.5 * cm, 7.9 * cm], left=(0,), font=8),
      P(f"Table 16: How well each 2-d picture (and the full 4-d space) keeps similar movies close, measured on the {M['viz_n_items']:,} movies in Figure 8. Random neighbours score {bn.loc['Random (baseline)', 'Genre overlap (Jaccard)']:.2f}.", cap),
      bullets([
          "<b>d = 2 embeddings</b> have a direct meaning (each axis is a taste factor, and the position is what the model uses to predict), but they are a heavy compression: neighbours in the plane share genres only slightly more often than random.",
          "<b>PCA</b> of the d = 4 embeddings is linear and keeps the directions with most variance. It is stable and fast and looks like the d = 2 plot, but it does not improve neighbour quality much.",
          "<b>t-SNE</b> bends the space to keep local neighbourhoods together. It shows small islands (for example the horror and action clusters in the lower part of the plot) and improves neighbour agreement to nearly the level of the full 4-d space, "
          "but distances between islands and the sizes of clusters are not meaningful, and the picture changes with the random seed and perplexity.",
          "<b>Conclusion.</b> For explaining what the model learned, use the d = 2 plot with labelled movies; for exploring neighbourhoods, use t-SNE; for serving recommendations, do not rely on any 2-d picture, and use the original similarity matrix or a higher-dimensional embedding."])]

# ================================================================= 9 user-based
nu = M["new_user"]
S += [P("9. User-based recommender for a new user (Pearson)", h1),
      P("A new user has rated a few movies and has no history in the system, so item-based and factorization models have nothing to say about them yet. The user-based approach finds existing users with similar taste and borrows their ratings. "
        "A made-up profile of a science-fiction and action fan with 10 ratings is used for the demonstration."),
      bullets([
          "<b>Step 1. Overlap.</b> For each existing user count how many of the 10 movies they have rated; sort in descending order. "
          f"The maximum is 10, {M['ub_common_dist']['users_with_all']} users rated all ten and {n0(M['ub_common_dist']['users_ge5'])} users rated at least five.",
          f"<b>Step 2. Similarity.</b> Take the top 100 users by overlap, compute the Pearson correlation between the new user's ratings and theirs on the common movies ({M['ub_n_sim']} could be computed; the rest have no variation in their ratings). "
          f"The similarities range from {M['ub_sim_desc']['min']:.2f} to {M['ub_sim_desc']['max']:.2f} (median {M['ub_sim_desc']['50%']:.2f}). Keep the top 10 (correlation 0.60 to 0.90).",
          "<b>Step 3. Weighted rating.</b> For every movie these 10 users rated and the new user has not, multiply each neighbour's rating by their similarity and add up.",
          "<b>Step 4. Recommendation score</b> = sum of weighted ratings divided by sum of similarities, i.e. a similarity-weighted average rating on the 1 to 5 scale. Recommend the 10 highest."])]
rows = [["Movie rated by the new user", "Rating"]] + [[k, str(v)] for k, v in nu.items()]
S += [KeepTogether([P("9.1 The new user and the nearest neighbours", h2), table(rows, colw=[9 * cm, 2.4 * cm], left=(0,), font=7.8),
      P("Table 17: The ratings the new user gave (they like Matrix, Star Wars and Aliens and dislike Fargo and Titanic).", cap)])]
t10 = M["ub_top10"]
rows = [["User", "Pearson similarity", "Common movies", "Gender", "Age group"]] + [[str(int(r.User)), f"{r.Similarity:.3f}", str(int(r._3)), r.Gender, r._5] for r in t10.itertuples()]
S += [table(rows, colw=[2.6 * cm, 3.6 * cm, 3.2 * cm, 2.4 * cm, 3.2 * cm], left=(0,), font=7.8),
      P("Table 18: The 10 most similar users. All are men between 18 and 44, which fits the profile (a sci-fi fan), though gender and age were not used in the similarity.", cap)]
rec = M["ub_rec"]
rows = [["#", "Recommended movie", "Score", "Neighbours who rated", "Genres"]] + [[str(i + 1), r["Movie"], f"{r['Score']:.2f}", str(int(r["Neighbours who rated"])), r["Genres"]] for i, r in rec.iterrows()]
S += [table(rows, colw=[0.7 * cm, 6.4 * cm, 1.4 * cm, 2.6 * cm, 6.3 * cm], left=(1, 4), font=7.6),
      P(f"Table 19: Ten recommendations with their weighted-average scores. Of the {n0(M['ub_candidates'])} candidate movies, only those rated by at least {M['ub_rec_min_raters']} of the 10 neighbours were ranked (see text).", cap),
      P(f"<b>Reading the result.</b> The list is plausible for the profile: The Empire Strikes Back and Raiders of the Lost Ark (rated by all 10 neighbours, scores 4.7 and 4.6), epic adventures such as Lawrence of Arabia and The Great Escape, and Princess Mononoke. "
        "Without the minimum of 3 neighbours the top of the list is filled with obscure movies (Fresh, Barcelona) that a single neighbour rated 5, because the average of one rating is not evidence. "
        "Weaknesses: the method needs several overlapping movies, is slower than item-based lookup (it must scan users), and gives no result at all for a user who has rated nothing.")]

# ================================================================= 10 questionnaire
S += [P("10. Questionnaire", h1)]
q = [["#", "Question", "Answer"],
     ["1", "Which age group rated the most?", f"<b>{age_top}</b> ({n0(R['age_ratings'].max())} ratings, {pct(age_share, 0)})"],
     ["2", "Which profession rated the most?", f"<b>{occ_top.capitalize().replace('Grad', 'grad')}</b> ({n0(R['occ_ratings'].iloc[0])} ratings); 'other / not specified' is a close second ({n0(R['occ_ratings'].iloc[1])})"],
     ["3", "Most users are Male: True or False?", f"<b>True</b> ({n0(R['gender_users']['M'])} of {n0(R['gender_users'].sum())} users, {pct(male_u, 1)})"],
     ["4", "Which decade has the most movies (70s / 90s / 50s / 80s)?", f"<b>90s</b> ({n0(dec90)} movies; 80s {n0(dec[1980])}, 70s {n0(dec[1970])}, 50s {n0(dec[1950])})"],
     ["5", "Which movie has the most ratings?", f"<b>{top_movie}</b> ({n0(top_cnt)} ratings)"],
     ["6", "Top 3 movies similar to 'Liar Liar' (item-based)", "<b>Mrs. Doubtfire (1993); Dumb &amp; Dumber (1994); Ace Ventura: Pet Detective (1994)</b> (cosine gives the same three, with Ace Ventura second)"],
     ["7", "Collaborative filtering is ___-based and ___-based", "<b>user-based and item-based</b>"],
     ["8", "Pearson correlation ranges from ___ to ___", "<b>-1 to +1</b>"],
     ["9", "Cosine similarity ranges from ___ to ___", "<b>-1 to +1</b> in general; <b>0 to 1</b> for non-negative data such as 1 to 5 star ratings"],
     ["10", "RMSE and MAPE obtained for matrix factorization (d = 4)", f"<b>RMSE {cm4['RMSE']:.3f}, MAPE {cm4['MAPE']:.1f}%</b> (cmfrec ALS); Surprise SVD: RMSE {sv4['RMSE']:.3f}, MAPE {sv4['MAPE']:.1f}%. 80/20 random split"],
     ["11", "Sparse 'row' (CSR) representation of the dense matrix [[1, 0], [3, 7]]", f"<b>data = {M['csr_example']['data']}, indices = {M['csr_example']['indices']}, indptr = {M['csr_example']['indptr']}</b>"]]
rows = [q[0]] + [[a, Paragraph(b, cell), Paragraph(c, cell)] for a, b, c in q[1:]]
S += [table(rows, colw=[0.8 * cm, 7.2 * cm, 9.4 * cm], left=(1, 2), font=8),
      P("Table 20: Answers to the questionnaire.", cap)]

# ================================================================= 11 insights
S += [P("11. Insights, recommendations and limits", h1),
      P("11.1 Insights", h2),
      bullets([
          f"<b>Demand is concentrated.</b> The data are {pct(R['sparsity'])} empty, the median movie has {R['movie_count_desc']['50%']:.0f} ratings but the top ones have over 2,500, and the most rated movies are blockbusters (Star Wars, Jurassic Park, Terminator 2). Similarity methods inherit this popularity bias.",
          "<b>Audience.</b> The core audience is male, 25 to 34 and made up of students and executives; women, older viewers and teenagers are under-represented, so recommendations will fit the core group best. Older users and women rate more generously, so raw averages should be adjusted for the rater (the biases in matrix factorization do this).",
          "<b>Taste has few dimensions.</b> Two factors (blockbuster against serious, light against dark) already explain a good part of the personalisation, which is why d = 4 gives a solid rating prediction.",
          "<b>The best method depends on the job.</b> Item-based cosine is best for finding similar movies, matrix factorization is best for predicting a user's rating, and the user-based method is a transparent way to handle a user with only a handful of ratings."]),
      P("11.2 Recommendations for Zee", h2),
      bullets([
          "<b>'Because you watched X' rows:</b> serve item-based cosine neighbours (precomputed, cached, with a minimum of 50 ratings per movie). They are fast, explainable and have the highest genre coherence.",
          f"<b>Personal ranking and 'predicted rating':</b> use matrix factorization (cmfrec or Surprise) refreshed on a schedule. Its RMSE of {cm4['RMSE']:.2f} against {bias['RMSE']:.2f} for biases alone is the measured lift from personalisation.",
          "<b>New users:</b> show popular and genre-based lists and ask for 5 to 10 ratings at sign-up; then use the user-based method (with a minimum number of neighbours) until enough data exist for factorization.",
          "<b>New and rarely rated movies:</b> they cannot be recommended from ratings alone. Add content features (genre, cast, language, year) in a hybrid model, and give new titles guaranteed exposure to collect ratings.",
          "<b>Diversity and discovery:</b> mix in less popular items to counter popularity bias, and measure it (catalogue coverage, share of long-tail items shown)."]),
      P("11.3 Limits and next steps", h2),
      bullets([
          "<b>Old data.</b> Ratings were made from 2000 to 2003 and movies end in 2000; tastes, catalogue and the way people watch have changed. The workflow transfers; the numbers do not.",
          "<b>Explicit ratings only.</b> Real services have more signals (watch time, skips, searches); implicit-feedback methods (for example ALS on watch counts) should be tested.",
          "<b>Offline error is not business impact.</b> RMSE and MAPE do not show whether people watch more. Next steps: add ranking metrics (precision at k, NDCG), a per-user or time-based split, and an online A/B test.",
          "<b>Single random split.</b> The test RMSE depends a little on the split; repeated splits or cross-validation would give a confidence interval. Hyper-parameters other than regularisation (learning rate, epochs) were kept at library defaults or simple values.",
          "<b>The genre check is a proxy.</b> Sharing a genre is not the same as being a good recommendation; a user study or click data would be the real test."])]

# ---------------------------------------------------------------- group heading+figure+caption together
S2, i = [], 0
while i < len(S):
    nxt = S[i + 1] if i + 1 < len(S) else None
    nn = S[i + 2] if i + 2 < len(S) else None
    if (isinstance(S[i], Paragraph) and S[i].style.name == "h2" and isinstance(nxt, (Image, Table)) and isinstance(nn, Paragraph) and nn.style.name == "cap"):
        S2.append(KeepTogether([S[i], nxt, nn])); i += 3
    elif (isinstance(S[i], Paragraph) and S[i].style.name == "h1" and isinstance(nxt, Table) and isinstance(nn, Paragraph) and nn.style.name == "cap"):
        S2.append(KeepTogether([S[i], nxt, nn])); i += 3
    elif isinstance(S[i], (Image, Table)) and isinstance(nxt, Paragraph) and nxt.style.name == "cap":
        S2.append(KeepTogether([S[i], nxt])); i += 2
    else:
        S2.append(S[i]); i += 1
doc.build(S2)
print("built", OUT)
