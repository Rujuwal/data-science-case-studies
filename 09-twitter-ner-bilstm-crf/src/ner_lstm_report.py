"""Rebuild the selected BiLSTM-CRF, score it on the test set (overall and per entity type), analyse errors, predict on own sentences, make figures."""
import pickle, re, collections
import os
from ner_lib import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split
from gensim.models import KeyedVectors
sns.set_theme(style="whitegrid", font_scale=0.9); BLUE, RED, GREY, GREEN, ORANGE = "#2f5d8c", "#c0392b", "#8a99a8", "#2e8b57", "#e08e2b"
R = pickle.load(open("lstm_results.pkl", "rb")); best = pickle.load(open("lstm_best.pkl", "rb")); res = R["res"]; cfg = best["cfg"]; print(best["name"], cfg)
X, Y = read_conll("train.conll"); Xt, Yt = read_conll("test.conll"); tag2id, id2tag = make_tag_maps(Y, Yt)
Xa, Xv, Ya, Yv = train_test_split(X, Y, test_size=0.15, random_state=SEED)
kv = KeyedVectors.load_word2vec_format(os.path.expanduser("~/gensim-data/glove-twitter-100/glove-twitter-100.gz"))
tk = build_tokenizer(Xa, kv.index_to_key[:100000]); V = len(tk.word_index) + 1; M, _ = embedding_matrix(tk, kv); del kv
model = BiLSTMCRF(V, len(tag2id), M, 100, cfg["units"], cfg["dropout"], cfg["bidirectional"], cfg["trainable_emb"], cfg["use_shape"], cfg["use_crf"], cfg.get("layers", 1))
ids0, sh0, _ = encode(tk, Xa[:2], Ya[:2], tag2id); model.emissions(ids0, sh0); model.set_weights(best["weights"])
ids_te, sh_te, _ = encode(tk, Xt, Yt, tag2id); pred = to_labels(model.predict_tags(ids_te, sh_te), id2tag)
assert pred == best["te_pred"], "rebuilt model does not reproduce stored predictions"
out = {"cfg": cfg, "name": best["name"], "overall": entity_scores(Yt, pred), "report": classification_report(Yt, pred, output_dict=True, zero_division=0), "report_text": classification_report(Yt, pred, digits=3, zero_division=0)}
print(out["report_text"])
# ---- entity-level error analysis: seen / unseen surface forms, and error kinds
def spans(tags):
    sp, i = [], 0
    while i < len(tags):
        if tags[i] != "O":
            ty = tags[i][2:]; j = i + 1
            while j < len(tags) and tags[j] == "I-" + ty: j += 1
            sp.append((i, j, ty)); i = j
        else: i += 1
    return sp
train_forms = {(" ".join(s[i:j]).lower(), ty) for s, l in zip(Xa + Xv, Ya + Yv) for i, j, ty in spans(l)}
cnt = collections.Counter(); wrong_ex = []
for s, g, p in zip(Xt, Yt, pred):
    gs, ps = set(spans(g)), set(spans(p))
    for sp_ in gs:
        form = (" ".join(s[sp_[0]:sp_[1]]).lower(), sp_[2]); seen = form in train_forms; cnt["seen_total" if seen else "unseen_total"] += 1
        if sp_ in ps: cnt["seen_hit" if seen else "unseen_hit"] += 1
        else:
            same_span = [q for q in ps if q[0] == sp_[0] and q[1] == sp_[1]]; overlap = [q for q in ps if q[0] < sp_[1] and sp_[0] < q[1]]
            cnt["wrong_type" if same_span else "wrong_boundary" if overlap else "missed"] += 1
            if len(wrong_ex) < 400: wrong_ex.append((s, g, p, sp_, same_span, overlap))
    for q in ps:
        if not any(q[0] < g_[1] and g_[0] < q[1] for g_ in gs): cnt["spurious"] += 1
out["errors"] = dict(cnt); print(out["errors"])
# ---- own sentences
def split_tweet(t): return re.findall(r"@\w+|#\w+|https?://\S+|\w+(?:'\w+)?|[^\w\s]", t)
MINE = ["Just landed in London , heading to see Coldplay at Wembley Stadium tomorrow", "Apple released the new iPhone and Tim Cook said it will ship in Chicago next week",
        "Watching Game of Thrones on HBO tonight with Sarah", "Real Madrid beat Barcelona 3-1 at the Bernabeu last night", "@john check out this Taylor Swift video http://t.co/abc123 #music",
        "Microsoft Windows crashed again , thanks Satya Nadella lol", "Meeting friends at Starbucks near Central Park in New York", "Avengers Endgame was the best movie I saw this year"]
mine = []
for t in MINE:
    w = split_tweet(t); i, s, _ = encode(tk, [w], [["O"] * len(w)], tag2id); p = to_labels(model.predict_tags(i, s), id2tag)[0]
    mine.append({"words": w, "tags": p, "entities": [(" ".join(w[a:b]), ty) for a, b, ty in spans(p)]}); print(mine[-1]["entities"])
out["mine"] = mine
pickle.dump(out, open("lstm_final.pkl", "wb"))
# ---- figures
E = [r for r in res if r["name"][0] == "E"]; H = [r for r in res if r["name"][0] == "H"]
fig, ax = plt.subplots(1, 2, figsize=(12.4, 3.9))
lab = [r["name"].split(" ")[0] for r in E]; x = np.arange(len(E)); w = .4
ax[0].bar(x - w / 2, [r["val"]["f1"] for r in E], w, color=BLUE, label="validation (360 tweets)"); ax[0].bar(x + w / 2, [r["test"]["f1"] for r in E], w, color=ORANGE, label="test (3,850 tweets)")
for i, r in enumerate(E): ax[0].text(i + w / 2, r["test"]["f1"] + .008, f"{r['test']['f1']:.2f}", ha="center", fontsize=7); ax[0].text(i - w / 2, r["val"]["f1"] + .008, f"{r['val']['f1']:.2f}", ha="center", fontsize=7)
ax[0].set_xticks(x); ax[0].set_xticklabels(lab); ax[0].set_title("Entity-level F1 of the eight base experiments"); ax[0].legend(fontsize=8); ax[0].set_ylim(0, .72)
for r, c in [(E[0], GREY), (E[3], ORANGE), (E[5], BLUE), (E[6], GREEN)]:
    ax[1].plot([h["epoch"] for h in r["hist"]], [h["val_f1"] for h in r["hist"]], color=c, label=r["name"].split(" ")[0] + " " + r["name"].split(", ")[0].split(" ", 1)[1][:34])
ax[1].set_xlabel("epoch"); ax[1].set_ylabel("validation entity F1"); ax[1].set_title("Validation F1 per epoch"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig("figs/lstm_experiments.png", dpi=170); plt.close()
es = [r for r in res if r["name"].startswith("ES")][0]; bref = [r for r in res if r["name"] == best["name"]][0]
fig, ax = plt.subplots(1, 2, figsize=(11.6, 3.4))
for r, c, l in [(bref, BLUE, "with early stopping (best run)"), (es, RED, "no early stopping (60 epochs)")]:
    ax[0].plot([h["epoch"] for h in r["hist"]], [h["val_loss"] for h in r["hist"]], color=c, label=l); ax[1].plot([h["epoch"] for h in r["hist"]], [h["val_f1"] for h in r["hist"]], color=c, label=l)
ax[0].axvline(bref["best_epoch"], color=BLUE, ls="--", lw=1); ax[0].set_title("Validation loss (CRF negative log-likelihood)"); ax[0].set_xlabel("epoch"); ax[0].legend(fontsize=8)
ax[1].set_title("Validation entity F1"); ax[1].set_xlabel("epoch"); plt.tight_layout(); plt.savefig("figs/lstm_early_stopping.png", dpi=170); plt.close()
types = [t for t in ["person", "geo-loc", "company", "facility", "product", "musicartist", "sportsteam", "movie", "tvshow", "other"]]
rep = out["report"]; fig, ax = plt.subplots(figsize=(6.6, 3.4)); x = np.arange(len(types)); w = .27
for k, (m, c) in enumerate([("precision", BLUE), ("recall", ORANGE), ("f1-score", GREEN)]): ax.bar(x + (k - 1) * w, [rep[t][m] for t in types], w, color=c, label=m)
ax.set_xticks(x); ax.set_xticklabels(types, rotation=40, ha="right", fontsize=8); ax.set_title("Selected BiLSTM-CRF: test scores per entity type"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig("figs/lstm_per_type.png", dpi=170); plt.close(); print("ok")
