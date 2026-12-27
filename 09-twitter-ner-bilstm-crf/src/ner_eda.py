"""Twitter NER (WNUT-16): load the CoNLL files, check structure, tag and token statistics, figures."""
import os, pickle, collections, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from ner_lib import read_conll, norm, shape, URL
os.makedirs("figs", exist_ok=True); sns.set_theme(style="whitegrid", font_scale=0.9)
BLUE, RED, GREY, GREEN, ORANGE = "#2f5d8c", "#c0392b", "#8a99a8", "#2e8b57", "#e08e2b"
X, Y = read_conll("train.conll"); Xt, Yt = read_conll("test.conll"); E = {}
E["n_train"], E["n_test"] = len(X), len(Xt); E["tok_train"], E["tok_test"] = sum(map(len, X)), sum(map(len, Xt))
E["len_train"] = pd.Series([len(s) for s in X]).describe(); E["len_test"] = pd.Series([len(s) for s in Xt]).describe()
def ent_counts(Yl):
    c = collections.Counter(t[2:] for s in Yl for t in s if t.startswith("B-")); return c
def tag_counts(Yl): return collections.Counter(t for s in Yl for t in s)
E["ent_train"], E["ent_test"] = ent_counts(Y), ent_counts(Yt); E["tag_train"], E["tag_test"] = tag_counts(Y), tag_counts(Yt)
# entity spans (BIO): number of entities, tweets with at least one entity, entity length
def spans(Yl):
    out = []
    for s in Yl:
        cur = None
        for i, t in enumerate(s + ["O"]):
            if t.startswith("B-") or t == "O" or (t.startswith("I-") and (cur is None or cur[0] != t[2:])):
                if cur: out.append((cur[0], i - cur[1]))
                cur = (t[2:], i) if t != "O" else None
        # I- without B- starts an entity (handled above)
    return out
sp_tr, sp_te = spans(Y), spans(Yt); E["n_ent_train"], E["n_ent_test"] = len(sp_tr), len(sp_te)
E["ent_len_train"] = float(np.mean([l for _, l in sp_tr])); E["ent_len_test"] = float(np.mean([l for _, l in sp_te]))
E["tweets_with_ent_train"] = float(np.mean([any(t != "O" for t in s) for s in Y])); E["tweets_with_ent_test"] = float(np.mean([any(t != "O" for t in s) for s in Xt and Yt]))
E["o_share_train"] = E["tag_train"]["O"] / E["tok_train"]; E["o_share_test"] = E["tag_test"]["O"] / E["tok_test"]
E["bad_I"] = sum(1 for s in Y + Yt for i, t in enumerate(s) if t.startswith("I-") and (i == 0 or s[i - 1][2:] != t[2:]))
# token types
def kinds(Xl):
    c = collections.Counter()
    for s in Xl:
        for t in s:
            c["URL" if URL.match(t) else "@mention" if t.startswith("@") and len(t) > 1 else "#hashtag" if t.startswith("#") and len(t) > 1 else "number" if re.fullmatch(r"[0-9][0-9,.:/]*", t) else "punctuation/symbol" if not re.search(r"[A-Za-z0-9]", t) else "word"] += 1
    return c
E["kinds_train"], E["kinds_test"] = kinds(X), kinds(Xt)
vtr = {norm(t) for s in X for t in s}; test_tok = [norm(t) for s in Xt for t in s]
E["vocab_train"] = len(vtr); E["oov_test_tokens"] = float(np.mean([t not in vtr for t in test_tok])); E["oov_test_types"] = len({t for t in test_tok if t not in vtr}) / len(set(test_tok))
ent_tok_oov = [norm(t) not in vtr for s, l in zip(Xt, Yt) for t, y in zip(s, l) if y != "O"]; E["oov_test_entity_tokens"] = float(np.mean(ent_tok_oov))
E["cap_entity"] = float(np.mean([t[0].isupper() for s, l in zip(X, Y) for t, y in zip(s, l) if y != "O" and t[0].isalpha()])); E["cap_other"] = float(np.mean([t[0].isupper() for s, l in zip(X, Y) for t, y in zip(s, l) if y == "O" and t[0].isalpha()]))
E["examples"] = [(s, l) for s, l in zip(X, Y) if any(t != "O" for t in l) and 8 <= len(s) <= 14][:3]
# most common entities per type in train
ents = collections.defaultdict(collections.Counter)
for s, l in zip(X, Y):
    i = 0
    while i < len(s):
        if l[i].startswith("B-") or (l[i].startswith("I-")):
            ty = l[i][2:]; j = i + 1
            while j < len(s) and l[j] == "I-" + ty: j += 1
            ents[ty][" ".join(s[i:j])] += 1; i = j
        else: i += 1
E["top_entities"] = {k: v.most_common(4) for k, v in ents.items()}
pickle.dump(E, open("eda.pkl", "wb"))
# ---- figures
types = [k for k, _ in E["ent_train"].most_common()]
fig, ax = plt.subplots(1, 3, figsize=(12.4, 3.5))
w = .4; x = np.arange(len(types))
ax[0].bar(x - w / 2, [E["ent_train"][t] for t in types], w, color=BLUE, label="train"); ax[0].bar(x + w / 2, [E["ent_test"][t] for t in types], w, color=ORANGE, label="test")
ax[0].set_xticks(x); ax[0].set_xticklabels(types, rotation=40, ha="right", fontsize=8); ax[0].set_title("Entities per type (counted at B- tags)"); ax[0].legend(fontsize=8)
ax[1].hist([len(s) for s in X], bins=range(0, 42, 2), alpha=.6, color=BLUE, label="train", density=True); ax[1].hist([len(s) for s in Xt], bins=range(0, 42, 2), alpha=.6, color=ORANGE, label="test", density=True)
ax[1].set_title("Tokens per tweet"); ax[1].set_xlabel("tokens"); ax[1].legend(fontsize=8)
kk = ["word", "punctuation/symbol", "@mention", "#hashtag", "URL", "number"]
ax[2].bar(np.arange(len(kk)) - w / 2, [E["kinds_train"][k] / E["tok_train"] * 100 for k in kk], w, color=BLUE); ax[2].bar(np.arange(len(kk)) + w / 2, [E["kinds_test"][k] / E["tok_test"] * 100 for k in kk], w, color=ORANGE)
ax[2].set_xticks(range(len(kk))); ax[2].set_xticklabels(kk, rotation=40, ha="right", fontsize=8); ax[2].set_ylabel("% of tokens"); ax[2].set_title("Token types")
plt.tight_layout(); plt.savefig("figs/eda.png", dpi=170); plt.close()
print({k: v for k, v in E.items() if k not in ("examples", "top_entities")}); print(E["top_entities"]); print(E["examples"][0])
