"""BiLSTM + CRF experiments on WNUT-16: embeddings, bidirectional vs one direction, CRF vs softmax, hyperparameters, early stopping."""
import pickle, sys, json
import os
from ner_lib import *
from sklearn.model_selection import train_test_split
from gensim.models import KeyedVectors, Word2Vec
X, Y = read_conll("train.conll"); Xt, Yt = read_conll("test.conll")
tag2id, id2tag = make_tag_maps(Y, Yt)
Xa, Xv, Ya, Yv = train_test_split(X, Y, test_size=0.15, random_state=SEED)                       # 85 / 15 split of the training file
print("split", len(Xa), len(Xv), len(Xt), flush=True)
kv = KeyedVectors.load_word2vec_format(os.path.expanduser("~/gensim-data/glove-twitter-100/glove-twitter-100.gz"))
def make_setup(extra):
    tk = build_tokenizer(Xa, extra); V = len(tk.word_index) + 1; M_pre, hit = embedding_matrix(tk, kv)
    w2v_ = Word2Vec([[norm(t) for t in s] for s in Xa], vector_size=100, window=5, min_count=1, sg=1, epochs=60, seed=SEED, workers=1)
    M_own, hit_own = embedding_matrix(tk, w2v_.wv)
    d = {"train": encode(tk, Xa, Ya, tag2id), "val": encode(tk, Xv, Yv, tag2id), "val_gold": Yv}; te = encode(tk, Xt, Yt, tag2id)
    oov = float(np.mean([tk.word_index.get(norm(t), 1) == 1 for s in Xt for t in s]))
    return {"tk": tk, "V": V, "pre": M_pre, "own": M_own, "data": d, "te": te, "oov": oov, "hit": hit}
SET = {"small": make_setup(()), "big": make_setup(kv.index_to_key[:100000])}       # small: training vocabulary only; big: + 100,000 most frequent words of the Twitter vectors
train_vocab = {norm(t) for s in Xa for t in s}
info = {"vocab_small": SET["small"]["V"], "vocab_big": SET["big"]["V"], "train_vocab": len(train_vocab), "train_vocab_cov": float(np.mean([w in kv.key_to_index for w in train_vocab])), "oov_test_small": SET["small"]["oov"], "oov_test_big": SET["big"]["oov"], "split": (len(Xa), len(Xv), len(Xt))}
print(info, flush=True)
BASE = dict(units=128, dropout=0.5, lr=2e-3, batch=32, bidirectional=True, use_crf=True, pretrained=False, trainable_emb=True, use_shape=False, vocab="small")
EXPS = [("E1 random embeddings, BiLSTM+CRF", {}),
        ("E2 random embeddings, LSTM (one direction)+CRF", {"bidirectional": False}),
        ("E3 random embeddings, BiLSTM + softmax (no CRF)", {"use_crf": False}),
        ("E4 own word2vec init (train tweets), trainable", {"pretrained": "own"}),
        ("E5 Twitter vectors, trainable, training vocabulary", {"pretrained": True}),
        ("E6 Twitter vectors, frozen, 100k vocabulary", {"pretrained": True, "trainable_emb": False, "vocab": "big"}),
        ("E7 Twitter vectors, frozen, 100k vocab + casing features", {"pretrained": True, "trainable_emb": False, "vocab": "big", "use_shape": True}),
        ("E8 Twitter vectors, trainable, training vocab + casing features", {"pretrained": True, "use_shape": True})]
res = []; best = {"f1": -1}
def run(name, over, extra_cfg=None):
    global best
    cfg = {**BASE, **over, **(extra_cfg or {})}
    S = SET[cfg["vocab"]]; emb = S["own"] if cfg["pretrained"] == "own" else S["pre"]; V = S["V"]; data = S["data"]; te = S["te"]
    kw = {k: cfg.pop(k) for k in ("early_stop", "max_epochs") if k in cfg}
    t = time.time(); m, hist, be, sec = train_model({**cfg, "pretrained": bool(cfg["pretrained"])}, data, tag2id, id2tag, emb, V, **kw)
    va_pred = to_labels(m.predict_tags(*data["val"][:2]), id2tag); te_pred = to_labels(m.predict_tags(te[0], te[1]), id2tag)
    r = {"name": name, "cfg": cfg, "best_epoch": be, "epochs_run": len(hist), "seconds": sec, "hist": hist, "val": entity_scores(Yv, va_pred), "test": entity_scores(Yt, te_pred), "params": int(sum(int(np.prod(w.shape)) for w in m.weights))}
    res.append(r); print(f"{name:55s} val F1 {r['val']['f1']:.4f}  test P {r['test']['precision']:.3f} R {r['test']['recall']:.3f} F1 {r['test']['f1']:.4f}  best ep {be}/{len(hist)}  {sec:.0f}s", flush=True)
    pickle.dump({"info": info, "res": res}, open("lstm_results.pkl", "wb"))
    if r["val"]["f1"] > best["f1"]:
        best = {"f1": r["val"]["f1"], "name": name, "cfg": cfg, "te_pred": te_pred, "weights": m.get_weights(), "emb": "own" if cfg["pretrained"] == "own" else "pre"}
    return r
for name, over in EXPS: run(name, over)
b = max(res, key=lambda r: r["val"]["f1"])["cfg"]; print("best so far by validation F1:", max(res, key=lambda r: r["val"]["f1"])["name"], flush=True)
# hyperparameter grid around the best configuration (one factor at a time)
for k, vals in [("units", [64, 256]), ("dropout", [0.3, 0.6]), ("lr", [1e-3, 5e-3]), ("batch", [16, 64]), ("layers", [2])]:
    for v in vals:
        if b.get(k) != v: run(f"H {k} = {v}", b | {k: v})
b = max(res, key=lambda r: r["val"]["f1"])["cfg"]
run("H best + word dropout 0.1", b | {"word_dropout": 0.1}); run("H best + word dropout 0.25", b | {"word_dropout": 0.25})
b = max(res, key=lambda r: r["val"]["f1"])["cfg"]
run("ES best, no early stopping (60 epochs, last weights)", b, {"early_stop": False, "max_epochs": 60})
pickle.dump({"info": info, "res": res, "best": {k: v for k, v in best.items() if k != "weights"}}, open("lstm_results.pkl", "wb"))
pickle.dump(best, open("lstm_best.pkl", "wb"))
print("done; best:", best["name"], best["f1"], flush=True)
