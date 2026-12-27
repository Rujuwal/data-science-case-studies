"""Fine-tune bert-base-uncased (TensorFlow) for token classification on WNUT-16: sub-token alignment, hyperparameters, early stopping, save_pretrained."""
import os, sys, re, time, pickle, collections
os.environ["TF_USE_LEGACY_KERAS"] = "1"; os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, tensorflow as tf
from sklearn.model_selection import train_test_split
from transformers import BertTokenizerFast, TFBertForTokenClassification, BertConfig
from seqeval.metrics import f1_score, precision_score, recall_score, classification_report
BERT = os.environ.get("BERT_NAME", "bert-base-uncased"); SEED = 42; MAXB = 64; IGN = -100
def read_conll(p):
    S, cur = [], []
    for ln in open(p, encoding="utf-8", errors="replace").read().replace("\r", "").split("\n"):
        if not ln.strip():
            if cur: S.append(cur); cur = []
        else: a = ln.split("\t"); cur.append((a[0], a[-1]))
    if cur: S.append(cur)
    return [[t for t, _ in s] for s in S], [[l for _, l in s] for s in S]
X, Y = read_conll("train.conll"); Xt, Yt = read_conll("test.conll")
labels = ["O"] + sorted({t for s in Y + Yt for t in s} - {"O"}); l2i = {l: i for i, l in enumerate(labels)}
Xa, Xv, Ya, Yv = train_test_split(X, Y, test_size=0.15, random_state=SEED)                    # same split as the BiLSTM-CRF runs
tok = BertTokenizerFast.from_pretrained(BERT)
def encode(tokens, tags=None):
    enc = tok(tokens, is_split_into_words=True, truncation=True, max_length=MAXB, padding="max_length", return_tensors="np")
    lab = np.full(enc["input_ids"].shape, IGN, "int32"); first = np.full(enc["input_ids"].shape, -1, "int32")
    for i in range(len(tokens)):
        prev = None
        for j, w in enumerate(enc.word_ids(i)):
            if w is not None and w != prev:                                                    # only the first sub-token of a word carries the label
                first[i, j] = w
                if tags is not None: lab[i, j] = l2i[tags[i][w]]
            prev = w
    return enc["input_ids"].astype("int32"), enc["attention_mask"].astype("int32"), lab, first
def decode(logits, first, n_words):
    """Combine sub-tokens back to words: the prediction at a word's first sub-token is the word's tag."""
    pred = logits.argmax(-1); out = []
    for i, n in enumerate(n_words):
        tags = ["O"] * n
        for j in range(first.shape[1]):
            if first[i, j] >= 0: tags[first[i, j]] = labels[pred[i, j]]
        out.append(tags)
    return out
tr, va, te = encode(Xa, Ya), encode(Xv, Yv), encode(Xt, Yt)
def tokenisation_report():
    n_tok = [len(tok.tokenize(w)) for s in Xa for w in s]; wp = np.array(n_tok); trunc = int(sum(len(tok(s, is_split_into_words=True)["input_ids"]) > MAXB for s in Xa + Xv + Xt))
    ex = [("@SammieLynnsMom", tok.tokenize("@SammieLynnsMom")), ("http://bit.ly/dbDMs8", tok.tokenize("http://bit.ly/dbDMs8")), ("#MASHABLE", tok.tokenize("#MASHABLE")), ("Vancouver", tok.tokenize("Vancouver")), ("kingsofleon", tok.tokenize("kingsofleon"))]
    return {"words": len(wp), "subtokens": int(wp.sum()), "ratio": float(wp.mean()), "share_split": float((wp > 1).mean()), "max_per_word": int(wp.max()), "truncated_tweets": trunc, "examples": ex}
REP = tokenisation_report(); print(REP, flush=True)
def evaluate(model, d, gold_words, bs=64):
    L = []
    for i in range(0, len(d[0]), bs):
        ids, am = d[0][i:i + bs], d[1][i:i + bs]; k = int(am.sum(1).max()); L.append(model(input_ids=ids[:, :k], attention_mask=am[:, :k], training=False).logits.numpy()); 
    pad = lambda a: np.pad(a, ((0, 0), (0, MAXB - a.shape[1]), (0, 0)))
    logits = np.concatenate([pad(a) for a in L]); pred = decode(logits, d[3], [len(s) for s in gold_words])
    return pred, {"precision": precision_score(gold_words, pred, zero_division=0), "recall": recall_score(gold_words, pred, zero_division=0), "f1": f1_score(gold_words, pred, zero_division=0)}
def train(cfg, tag):
    tf.random.set_seed(SEED); np.random.seed(SEED); rng = np.random.default_rng(SEED)
    model = TFBertForTokenClassification.from_pretrained(BERT, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=l2i, from_pt=cfg.get("from_pt", False))
    bs, ep_max, lr = cfg["batch"], cfg["epochs"], cfg["lr"]; n = len(tr[0]); steps = ep_max * ((n + bs - 1) // bs); warm = int(0.1 * steps)
    lr_var = tf.Variable(lr, trainable=False, dtype=tf.float32); opt = tf.keras.optimizers.Adam(lr_var, clipnorm=1.0)
    hist, best, step_i = [], (-1, None, 0), 0
    for ep in range(1, ep_max + 1):
        order = rng.permutation(n); losses = []; t0 = time.time()
        for i in range(0, n, bs):
            b = order[i:i + bs]; k = int(tr[1][b].sum(1).max()); ids, am, lab = tr[0][b, :k], tr[1][b, :k], tr[2][b, :k]
            lr_var.assign(lr * (step_i + 1) / warm if step_i < warm else lr * max(0.0, (steps - step_i) / (steps - warm))); step_i += 1
            with tf.GradientTape() as tape:
                logits = model(input_ids=ids, attention_mask=am, training=True).logits; msk = tf.cast(lab != IGN, tf.float32)
                ce = tf.keras.losses.sparse_categorical_crossentropy(tf.maximum(lab, 0), logits, from_logits=True); loss = tf.reduce_sum(ce * msk) / tf.reduce_sum(msk)
            g = tape.gradient(loss, model.trainable_variables); opt.apply_gradients(zip(g, model.trainable_variables)); losses.append(float(loss))
        _, vs = evaluate(model, va, Yv); hist.append({"epoch": ep, "train_loss": float(np.mean(losses)), "val_f1": vs["f1"], "val_p": vs["precision"], "val_r": vs["recall"], "seconds": time.time() - t0}); print(tag, hist[-1], flush=True)
        if vs["f1"] > best[0]: best = (vs["f1"], model.get_weights(), ep)
        if cfg.get("early_stop") and ep - best[2] >= cfg["patience"]: break
    last = model.get_weights(); out = {"cfg": cfg, "hist": hist, "best_epoch": best[2], "epochs_run": len(hist)}
    if not cfg.get("early_stop"):                                           # fixed-length run: score both the last epoch and the best-validation epoch on the test set
        _, out["test_last"] = evaluate(model, te, Xt); out["val_last"] = hist[-1]["val_f1"]
    model.set_weights(best[1]); pred, out["test"] = evaluate(model, te, Xt); out["val"] = best[0]; out["test_pred"] = pred
    print(tag, "best epoch", best[2], "val", round(best[0], 4), "test", {k: round(v, 4) for k, v in out["test"].items()}, flush=True); return model, out
if __name__ == "__main__":
    RUNS = [("B1 lr 5e-5, batch 16, 4 epochs, no early stopping", {"lr": 5e-5, "batch": 16, "epochs": 4, "early_stop": False}),
            ("B2 lr 3e-5, batch 16, up to 5 epochs, early stopping (patience 1)", {"lr": 3e-5, "batch": 16, "epochs": 5, "early_stop": True, "patience": 1}),
            ("B3 lr 5e-5, batch 32, up to 5 epochs, early stopping (patience 1)", {"lr": 5e-5, "batch": 32, "epochs": 5, "early_stop": True, "patience": 1})]
    results = []; best_model = None
    for name, cfg in RUNS:
        m, out = train(cfg, name.split()[0]); out["name"] = name; results.append(out); pickle.dump({"rep": REP, "results": results, "labels": labels}, open("bert_results.pkl", "wb"))
        if best_model is None or out["val"] > best_model[1]: best_model = (m, out["val"], name)
    m = best_model[0]; m.save_pretrained("bert_ner_model"); tok.save_pretrained("bert_ner_model"); print("saved best:", best_model[2], flush=True)
