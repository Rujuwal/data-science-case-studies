"""FlipItNews: news article classification. Explore, process text, encode, vectorise (BoW / TF-IDF), train and compare four classifiers.
Input: flipitnews-data.csv in the current folder (columns Article, Category). Writes results.pkl and figures in figs/.

Text processing uses scikit-learn's English stop-word list, NLTK's tree-bank tokenizer and the lemminflect lemmatizer. (NLTK's WordNet data is a separate
download; lemminflect ships its dictionary inside the pip package, so the pipeline needs no extra downloads.)"""
import os, re, time, pickle, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from collections import Counter
from nltk.tokenize import TreebankWordTokenizer
from lemminflect import getLemma
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

os.makedirs("figs", exist_ok=True); SEED = 42
sns.set_theme(style="whitegrid", font_scale=0.9)
BLUE, RED, GREY, GREEN, ORANGE = "#2f5d8c", "#c0392b", "#8a99a8", "#2e8b57", "#e08e2b"
R = {}

# ----------------------------------------------------------------------------- 1 load and explore
df = pd.read_csv("flipitnews-data.csv")
R["shape"] = df.shape; R["nulls"] = df.isna().sum().to_dict(); R["dups"] = int(df.duplicated().sum()); R["dup_articles"] = int(df.Article.duplicated().sum())
R["counts"] = df.Category.value_counts(); R["share"] = (df.Category.value_counts(normalize=True) * 100)
df["n_words_raw"] = df.Article.str.split().str.len(); df["n_chars"] = df.Article.str.len()
R["len_desc"] = df.n_words_raw.describe(); R["len_by_cat"] = df.groupby("Category").n_words_raw.agg(["mean", "median", "min", "max"])
R["dup_by_cat"] = df[df.duplicated(keep="first")].Category.value_counts()

fig, ax = plt.subplots(1, 3, figsize=(12.2, 3.3))
order = R["counts"].index; pal = [BLUE, ORANGE, GREEN, RED, GREY]
sns.barplot(x=R["counts"].values, y=order, palette=pal, ax=ax[0]); ax[0].set_title("Articles per category")
for i, v in enumerate(R["counts"].values): ax[0].text(v + 5, i, f"{v} ({R['share'].iloc[i]:.1f}%)", va="center", fontsize=8)
ax[0].set_xlim(0, 640)
ax[1].pie(R["counts"].values, labels=order, colors=pal, autopct="%1.0f%%", startangle=90, textprops={"fontsize": 8}); ax[1].set_title("Share of articles")
sns.boxplot(data=df, x="n_words_raw", y="Category", order=order, palette=pal, ax=ax[2], fliersize=1.5); ax[2].set_xlim(0, 1500); ax[2].set_title("Words per article (axis cut at 1,500)"); ax[2].set_xlabel("words"); ax[2].set_ylabel("")
plt.tight_layout(); plt.savefig("figs/categories.png", dpi=170); plt.close()

# ----------------------------------------------------------------------------- 2 text processing function
STOP = set(ENGLISH_STOP_WORDS); TOK = TreebankWordTokenizer()
def lemma(w):
    """Dictionary lemma: try the noun reading, then the verb reading; words that are not in the dictionary (names such as chelsea, athens) are kept as they are."""
    for pos in ("NOUN", "VERB"):
        r = getLemma(w, pos, lemmatize_oov=False)
        if r and r[0] != w: return r[0]
    return w                                                   # markets -> market, running -> run, chelsea -> chelsea
def process_text(text, return_steps=False):
    s1 = re.sub(r"[^a-zA-Z]", " ", str(text)).lower()           # 1 remove non-letters, lower-case
    toks = TOK.tokenize(s1)                                     # 2 word tokenise
    s3 = [t for t in toks if t not in STOP and len(t) > 1]      # 3 remove stop words (and stray single letters)
    s4 = [lemma(t) for t in s3]                                 # 4 lemmatise
    s4 = [t for t in s4 if t not in STOP]                       # lemmas that are stop words (e.g. "has" -> "have")
    return (s1, toks, s3, s4) if return_steps else " ".join(s4)

ex = df.Article.iloc[0]; steps = process_text(ex, True)
R["example"] = {"raw": ex, "letters": steps[0], "tokens": steps[1], "no_stop": steps[2], "lemmas": steps[3]}
t0 = time.time(); df["clean"] = df.Article.map(process_text); R["process_seconds"] = time.time() - t0
df["n_words_clean"] = df.clean.str.split().str.len()
R["tokens_before"] = int(df.n_words_raw.sum()); R["tokens_after"] = int(df.n_words_clean.sum())
vocab_raw = set(w for t in df.Article.map(lambda x: re.sub(r"[^a-zA-Z]", " ", x).lower().split()) for w in t); vocab_clean = set(w for t in df.clean.str.split() for w in t)
R["vocab_raw"] = len(vocab_raw); R["vocab_clean"] = len(vocab_clean)
R["lemma_examples"] = {w: lemma(w) for w in ["markets", "companies", "running", "was", "better", "elections", "players", "films", "shares", "technologies"]}
fig, ax = plt.subplots(2, 3, figsize=(12.2, 5.6))
for a, c, col in zip(ax.ravel(), order, pal):
    cnt = Counter(w for t in df[df.Category == c].clean for w in t.split()).most_common(10)
    a.barh([w for w, _ in cnt][::-1], [n for _, n in cnt][::-1], color=col); a.set_title(f"{c}: 10 most frequent words", fontsize=9); a.tick_params(labelsize=8)
R["top_words"] = {c: Counter(w for t in df[df.Category == c].clean for w in t.split()).most_common(10) for c in order}
a = ax.ravel()[5]; a.hist(df.n_words_raw.clip(upper=1500), bins=50, alpha=.6, color=RED, label="before"); a.hist(df.n_words_clean.clip(upper=1500), bins=50, alpha=.6, color=GREEN, label="after"); a.set_title("Words per article before / after", fontsize=9); a.legend(fontsize=8)
plt.tight_layout(); plt.savefig("figs/top_words.png", dpi=170); plt.close()

# ----------------------------------------------------------------------------- 3 encode, split, vectorise
le = LabelEncoder(); df["label"] = le.fit_transform(df.Category); CLASSES = list(le.classes_); R["classes"] = CLASSES; R["label_map"] = {c: int(i) for i, c in enumerate(CLASSES)}
def split(frame):
    return train_test_split(frame.clean.values, frame.label.values, test_size=0.25, random_state=SEED, stratify=frame.label.values)
Xtr_t, Xte_t, ytr, yte = split(df)
R["split"] = {"train": len(Xtr_t), "test": len(Xte_t)}
R["dup_leak"] = int(pd.Series(Xte_t).isin(set(Xtr_t)).sum())                      # test articles that also appear in training
def vectorize(train_texts, test_texts, method="tfidf"):
    """User option: 'bow' (word counts) or 'tfidf' (term frequency x inverse document frequency). Fitted on the training texts only."""
    v = CountVectorizer(min_df=2) if method == "bow" else TfidfVectorizer(min_df=2, sublinear_tf=True)
    return v.fit_transform(train_texts), v.transform(test_texts), v
V = {}
for m in ["bow", "tfidf"]:
    a, b, v = vectorize(Xtr_t, Xte_t, m); V[m] = (a, b, v); R[f"shape_{m}"] = (a.shape, b.shape)
R["vocab_min_df2"] = V["bow"][0].shape[1]

# ----------------------------------------------------------------------------- 4 models
MODELS = {"Naive Bayes": lambda: MultinomialNB(), "Decision Tree": lambda: DecisionTreeClassifier(random_state=SEED),
          "Nearest Neighbors": lambda: KNeighborsClassifier(n_neighbors=5), "Random Forest": lambda: RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=2)}
def train_evaluate(name, make, Xa, ya, Xb, yb):
    m = make(); t = time.time(); m.fit(Xa, ya); fit_s = time.time() - t; t = time.time(); p = m.predict(Xb); pred_s = time.time() - t
    pr, rc, f1, _ = precision_recall_fscore_support(yb, p, average="macro", zero_division=0); pw, rw, fw, _ = precision_recall_fscore_support(yb, p, average="weighted", zero_division=0)
    return {"model": m, "pred": p, "accuracy": accuracy_score(yb, p), "precision": pr, "recall": rc, "f1": f1, "f1_weighted": fw, "fit_s": fit_s, "pred_s": pred_s, "cm": confusion_matrix(yb, p),
            "report": classification_report(yb, p, target_names=CLASSES, digits=3, output_dict=True)}
RES = {}
for m in ["bow", "tfidf"]:
    Xa, Xb, _ = V[m]
    for name, make in MODELS.items():
        mk = make
        if name == "Nearest Neighbors": mk = (lambda: KNeighborsClassifier(n_neighbors=5, metric="cosine", algorithm="brute"))
        RES[(name, m)] = train_evaluate(name, mk, Xa, ytr, Xb, yte); print(name, m, round(RES[(name, m)]["accuracy"], 4), flush=True)
R["default"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("model", "pred")} for k, v in RES.items()}

# 5-fold cross-validation on the training set (accuracy), to show how stable the ranking is
skf = StratifiedKFold(5, shuffle=True, random_state=SEED); cvres = {}
for m in ["bow", "tfidf"]:
    for name, make in MODELS.items():
        mk = make if name != "Nearest Neighbors" else (lambda: KNeighborsClassifier(n_neighbors=5, metric="cosine", algorithm="brute"))
        s = cross_val_score(mk(), V[m][0], ytr, cv=skf, scoring="accuracy", n_jobs=1); cvres[(name, m)] = (float(s.mean()), float(s.std()))
R["cv"] = cvres; print("cv done", flush=True)

# small grid search on TF-IDF features (5-fold CV on the training set only)
GRIDS = {"Naive Bayes": (MultinomialNB(), {"alpha": [0.01, 0.03, 0.1, 0.3, 1.0]}),
         "Decision Tree": (DecisionTreeClassifier(random_state=SEED), {"max_depth": [None, 20, 50], "min_samples_leaf": [1, 2, 5]}),
         "Nearest Neighbors": (KNeighborsClassifier(metric="cosine", algorithm="brute"), {"n_neighbors": [1, 3, 5, 7, 11, 15]}),
         "Random Forest": (RandomForestClassifier(random_state=SEED, n_jobs=2), {"n_estimators": [200, 400], "max_features": ["sqrt", 0.1]})}
TUNED = {}
for name, (est, grid) in GRIDS.items():
    gs = GridSearchCV(est, grid, cv=skf, scoring="accuracy", n_jobs=1).fit(V["tfidf"][0], ytr)
    Xb = V["tfidf"][1]; p = gs.best_estimator_.predict(Xb); pr, rc, f1, _ = precision_recall_fscore_support(yte, p, average="macro", zero_division=0)
    TUNED[name] = {"best_params": gs.best_params_, "cv_accuracy": float(gs.best_score_), "test_accuracy": float(accuracy_score(yte, p)), "precision": pr, "recall": rc, "f1": f1, "pred": p, "cm": confusion_matrix(yte, p), "model": gs.best_estimator_}
    print("tuned", name, TUNED[name]["best_params"], round(TUNED[name]["cv_accuracy"], 4), round(TUNED[name]["test_accuracy"], 4), flush=True)
R["tuned"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("model", "pred")} for k, v in TUNED.items()}

# ----------------------------------------------------------------------------- 5 figures: confusion matrices, comparison
fig, ax = plt.subplots(2, 2, figsize=(10.4, 8.4))
for a, name in zip(ax.ravel(), MODELS):
    r = RES[(name, "tfidf")]; sns.heatmap(r["cm"], annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES, cbar=False, ax=a, annot_kws={"size": 9})
    a.set_title(f"{name} (TF-IDF): accuracy {r['accuracy'] * 100:.1f}%", fontsize=9.5); a.set_xlabel("predicted"); a.set_ylabel("actual"); a.tick_params(axis="x", rotation=35, labelsize=8); a.tick_params(axis="y", labelsize=8)
plt.tight_layout(); plt.savefig("figs/confusion.png", dpi=170); plt.close()
fig, ax = plt.subplots(1, 2, figsize=(11.2, 3.5)); w = 0.38; x = np.arange(4)
for k, (key, t) in enumerate([("accuracy", "Test accuracy"), ("f1", "Test macro F1")]):
    ax[k].bar(x - w / 2, [RES[(n, "bow")][key] for n in MODELS], w, color=ORANGE, label="Bag of Words"); ax[k].bar(x + w / 2, [RES[(n, "tfidf")][key] for n in MODELS], w, color=BLUE, label="TF-IDF")
    for i, n in enumerate(MODELS):
        ax[k].text(i - w / 2, RES[(n, "bow")][key] + .003, f"{RES[(n, 'bow')][key] * 100:.1f}", ha="center", fontsize=7); ax[k].text(i + w / 2, RES[(n, "tfidf")][key] + .003, f"{RES[(n, 'tfidf')][key] * 100:.1f}", ha="center", fontsize=7)
    ax[k].set_xticks(x); ax[k].set_xticklabels(MODELS, fontsize=8); ax[k].set_ylim(0.7, 1.02); ax[k].set_title(t); ax[k].legend(fontsize=8, loc="lower left")
plt.tight_layout(); plt.savefig("figs/compare.png", dpi=170); plt.close()

# ----------------------------------------------------------------------------- 6 which words drive each class, and which articles are missed
best_name = max(MODELS, key=lambda n: RES[(n, "tfidf")]["accuracy"]); R["best_default"] = best_name
nb = RES[("Naive Bayes", "tfidf")]["model"]; fn = np.array(V["tfidf"][2].get_feature_names_out())
R["nb_top_words"] = {c: list(fn[np.argsort(nb.feature_log_prob_[i] - nb.feature_log_prob_.mean(axis=0))[::-1][:10]]) for i, c in enumerate(CLASSES)}
pb = RES[(best_name, "tfidf")]["pred"]; wrong = np.where(pb != yte)[0]; R["n_wrong_best"] = len(wrong)
R["wrong_pairs"] = Counter((CLASSES[yte[i]], CLASSES[pb[i]]) for i in wrong).most_common(6)
R["wrong_examples"] = [(CLASSES[yte[i]], CLASSES[pb[i]], Xte_t[i][:230]) for i in wrong[:3]]
# articles every model gets wrong
allwrong = np.ones(len(yte), bool)
for n in MODELS: allwrong &= (RES[(n, "tfidf")]["pred"] != yte)
R["n_all_wrong"] = int(allwrong.sum())
# robustness: drop duplicate articles before splitting
dd = df.drop_duplicates(subset="Article").reset_index(drop=True); R["dedup_n"] = len(dd)
a_, b_, ya_, yb_ = split(dd); R["dedup_split"] = (len(a_), len(b_)); va, vb, _ = vectorize(a_, b_, "tfidf"); R["dedup"] = {}
for name, make in MODELS.items():
    mk = make if name != "Nearest Neighbors" else (lambda: KNeighborsClassifier(n_neighbors=5, metric="cosine", algorithm="brute"))
    r = train_evaluate(name, mk, va, ya_, vb, yb_); R["dedup"][name] = {k: r[k] for k in ("accuracy", "precision", "recall", "f1")}
R["dedup_leak"] = int(pd.Series(b_).isin(set(a_)).sum())
# learning curve for the tuned Naive Bayes and random forest (how much data is needed)
lc = {}
for frac in [0.1, 0.25, 0.5, 0.75, 1.0]:
    n = int(len(Xtr_t) * frac); idx = np.random.default_rng(SEED).permutation(len(Xtr_t))[:n]
    v = TfidfVectorizer(min_df=2, sublinear_tf=True); A = v.fit_transform(Xtr_t[idx]); B = v.transform(Xte_t)
    lc[frac] = {"n": n, "Naive Bayes": accuracy_score(yte, MultinomialNB(alpha=TUNED["Naive Bayes"]["best_params"]["alpha"]).fit(A, ytr[idx]).predict(B)),
                "Random Forest": accuracy_score(yte, RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=2).fit(A, ytr[idx]).predict(B))}
R["learning_curve"] = lc
fig, ax = plt.subplots(figsize=(5.6, 3.2)); fr = list(lc)
for n, col in [("Naive Bayes", BLUE), ("Random Forest", ORANGE)]: ax.plot([lc[f]["n"] for f in fr], [lc[f][n] * 100 for f in fr], marker="o", color=col, label=n)
ax.set_xlabel("training articles"); ax.set_ylabel("test accuracy (%)"); ax.set_title("Accuracy against training-set size (TF-IDF)"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig("figs/learning_curve.png", dpi=170); plt.close()

R["tuned_best_name"] = max(TUNED, key=lambda n: TUNED[n]["test_accuracy"])
R["report_best_text"] = classification_report(yte, pb, target_names=CLASSES, digits=3)
pickle.dump(R, open("results.pkl", "wb")); df.to_pickle("processed.pkl")
print("best default", best_name, "dups leak", R["dup_leak"], "all wrong", R["n_all_wrong"], R["dedup"]); print("done")
