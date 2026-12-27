"""Shared code for the Twitter NER case: data reading, text normalisation, tokenizer, pretrained vectors, CRF layer, BiLSTM-CRF model, metrics."""
import os, re, random, time
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3"); os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
import numpy as np
import tensorflow as tf
import tf_keras as keras
from tf_keras.preprocessing.text import Tokenizer
from seqeval.metrics import f1_score, precision_score, recall_score, classification_report

SEED = 42; MAXLEN = 40


def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); tf.random.set_seed(s)


# ---------------------------------------------------------------- data (CoNLL: one token per line, "token<TAB>label", blank line between tweets)
def read_conll(path):
    sents, cur = [], []
    for ln in open(path, encoding="utf-8", errors="replace").read().replace("\r", "").split("\n"):
        if not ln.strip():
            if cur: sents.append(cur); cur = []
        else:
            parts = ln.split("\t") if "\t" in ln else ln.rsplit(" ", 1)
            cur.append((parts[0], parts[-1]))
    if cur: sents.append(cur)
    return [[t for t, _ in s] for s in sents], [[l for _, l in s] for s in sents]


URL = re.compile(r"^(https?://|www\.)", re.I)
def norm(tok):
    """Map a raw tweet token to the form used for the vocabulary (and for the pretrained Twitter vectors)."""
    if URL.match(tok): return "<url>"
    if tok.startswith("@") and len(tok) > 1: return "<user>"
    if tok.startswith("#") and len(tok) > 1: tok = tok[1:]
    t = tok.lower()
    return "<number>" if re.fullmatch(r"[0-9][0-9,.:/]*", t) else t


def shape(tok):
    """Casing / token-type feature id (the tokenizer lower-cases, so capitalisation is passed separately)."""
    if URL.match(tok): return 8
    if tok.startswith("@") and len(tok) > 1: return 6
    if tok.startswith("#") and len(tok) > 1: return 7
    if re.fullmatch(r"[0-9][0-9,.:/]*", tok): return 4
    if not re.search(r"[A-Za-z0-9]", tok): return 5
    if tok.isupper() and len(tok) > 1: return 2
    if tok[0].isupper() and tok[1:].islower(): return 1
    if tok[0].isupper(): return 3
    return 0
N_SHAPES = 9


# ---------------------------------------------------------------- labels, tokenizer, padding
def make_tag_maps(*tag_lists):
    tags = sorted({t for tl in tag_lists for s in tl for t in s}, key=lambda x: (x != "O", x))
    return {t: i + 1 for i, t in enumerate(tags)}, ["<pad>"] + tags         # 0 is padding


def build_tokenizer(train_tokens, extra_words=()):
    """TensorFlow Tokenizer fitted on the training tweets; extra_words (e.g. frequent words of the pretrained vectors) enlarge the vocabulary."""
    tk = Tokenizer(oov_token="<unk>", lower=False, filters="")
    tk.fit_on_texts([[norm(t) for t in s] for s in train_tokens])
    if len(extra_words): tk.fit_on_texts([[w] for w in extra_words])
    return tk


def encode(tk, tokens, tags=None, tag2id=None):
    ids = np.zeros((len(tokens), MAXLEN), "int32"); sh = np.zeros((len(tokens), MAXLEN), "int32"); y = np.zeros((len(tokens), MAXLEN), "int32")
    for i, s in enumerate(tokens):
        ids[i, :len(s)] = [tk.word_index.get(norm(t), 1) for t in s]; sh[i, :len(s)] = [shape(t) + 1 for t in s]
        if tags is not None: y[i, :len(s)] = [tag2id[t] for t in tags[i]]
    return ids, sh, y


def embedding_matrix(tk, kv, dim=100, seed=SEED):
    rng = np.random.default_rng(seed); n = len(tk.word_index) + 1; M = rng.normal(0, 0.1, (n, dim)).astype("float32"); M[0] = 0; hit = 0
    for w, i in tk.word_index.items():
        if kv is not None and w in kv.key_to_index: M[i] = kv[w]; hit += 1
    return M, hit


# ---------------------------------------------------------------- CRF layer (linear-chain, transition scores learned jointly with the LSTM)
class CRF(keras.layers.Layer):
    def __init__(self, n_tags, **kw):
        super().__init__(**kw); self.K = n_tags
        self.trans = self.add_weight("trans", (self.K, self.K), initializer="glorot_uniform"); self.start = self.add_weight("start", (self.K,), initializer="zeros"); self.end = self.add_weight("end", (self.K,), initializer="zeros")
    def nll(self, emis, y, mask):
        """Negative log-likelihood of the gold tag sequence, averaged over the batch. emis [B,T,K], y [B,T] (0-based tag ids), mask [B,T] float."""
        B, T = emis.shape[0], emis.shape[1]; m = mask
        oh = tf.one_hot(y, self.K)
        gold = tf.reduce_sum(self.start * oh[:, 0], -1) + tf.reduce_sum(emis[:, 0] * oh[:, 0], -1)
        for t in range(1, T):
            step = tf.einsum("bi,ij,bj->b", oh[:, t - 1], self.trans, oh[:, t]) + tf.reduce_sum(emis[:, t] * oh[:, t], -1)
            gold += step * m[:, t]
        last = tf.reduce_sum(oh * tf.cast(tf.one_hot(tf.cast(tf.reduce_sum(m, 1), "int32") - 1, T), "float32")[:, :, None], 1)
        gold += tf.reduce_sum(last * self.end, -1)
        alpha = self.start + emis[:, 0]
        for t in range(1, T):
            nxt = tf.reduce_logsumexp(alpha[:, :, None] + self.trans[None], axis=1) + emis[:, t]
            alpha = tf.where(m[:, t:t + 1] > 0, nxt, alpha)
        logz = tf.reduce_logsumexp(alpha + self.end, -1)
        return tf.reduce_mean(logz - gold)
    def decode(self, emis, mask):
        """Viterbi decoding (numpy) -> list of 0-based tag id lists."""
        E = emis.numpy() if hasattr(emis, "numpy") else emis; M = mask.numpy() if hasattr(mask, "numpy") else mask
        tr, st, en = self.trans.numpy(), self.start.numpy(), self.end.numpy(); out = []
        for e, m in zip(E, M):
            n = int(m.sum()); score = st + e[0]; back = []
            for t in range(1, n):
                cand = score[:, None] + tr; back.append(cand.argmax(0)); score = cand.max(0) + e[t]
            best = int((score + en).argmax()); path = [best]
            for b in reversed(back): best = int(b[best]); path.append(best)
            out.append(path[::-1])
        return out


class BiLSTMCRF(keras.Model):
    """Embedding (optionally initialised from word vectors) -> (Bi)LSTM -> dense emission scores -> CRF."""
    def __init__(self, vocab, n_tags, emb_matrix=None, emb_dim=100, units=128, dropout=0.5, bidirectional=True, trainable_emb=True, use_shape=False, use_crf=True, layers=1):
        super().__init__()
        self.K = n_tags; self.use_shape = use_shape; self.use_crf = use_crf
        self.emb = keras.layers.Embedding(vocab, emb_dim, weights=None if emb_matrix is None else [emb_matrix], trainable=trainable_emb, mask_zero=False)
        self.shape_emb = keras.layers.Embedding(N_SHAPES + 1, 8) if use_shape else None
        self.drop_in = keras.layers.Dropout(dropout)
        rnn = lambda: keras.layers.LSTM(units, return_sequences=True)
        self.rnns = [keras.layers.Bidirectional(rnn()) if bidirectional else rnn() for _ in range(layers)]
        self.drop_out = keras.layers.Dropout(dropout)
        self.dense = keras.layers.Dense(n_tags)
        self.crf = CRF(n_tags) if use_crf else None
    def emissions(self, ids, sh=None, training=False):
        mask = tf.cast(ids > 0, "float32"); x = self.emb(ids)
        if self.use_shape: x = tf.concat([x, self.shape_emb(sh)], -1)
        x = self.drop_in(x, training=training)
        for r in self.rnns: x = r(x, mask=tf.cast(mask, "bool"))
        return self.dense(self.drop_out(x, training=training)), mask
    def loss(self, ids, sh, y, training=True):
        e, m = self.emissions(ids, sh, training)
        if self.use_crf: return self.crf.nll(e, y - 1, m)
        ce = tf.keras.losses.sparse_categorical_crossentropy(tf.maximum(y - 1, 0), e, from_logits=True); return tf.reduce_sum(ce * m) / tf.reduce_sum(m)
    def predict_tags(self, ids, sh, batch=256):
        out = []
        for i in range(0, len(ids), batch):
            e, m = self.emissions(ids[i:i + batch], sh[i:i + batch], False)
            out += self.crf.decode(e, m) if self.use_crf else [list(a[: int(mm.sum())]) for a, mm in zip(tf.argmax(e, -1).numpy(), m.numpy())]
        return out


def to_labels(pred_ids, id2tag):
    return [[id2tag[i + 1] for i in p] for p in pred_ids]


def entity_scores(gold, pred):
    return {"precision": precision_score(gold, pred, zero_division=0), "recall": recall_score(gold, pred, zero_division=0), "f1": f1_score(gold, pred, zero_division=0)}


def train_model(cfg, data, tag2id, id2tag, emb_matrix=None, vocab=None, max_epochs=60, patience=8, verbose=False, early_stop=True):
    """Train with Adam, mini-batches, gradient clipping and early stopping on validation entity-level F1 (best weights are restored)."""
    set_seed(cfg.get("seed", SEED))
    (ids_tr, sh_tr, y_tr), (ids_va, sh_va, y_va), gold_va = data["train"], data["val"], data["val_gold"]
    model = BiLSTMCRF(vocab, len(tag2id), emb_matrix if cfg.get("pretrained") else None, emb_matrix.shape[1] if emb_matrix is not None else 100, cfg.get("units", 128), cfg.get("dropout", 0.5),
                      cfg.get("bidirectional", True), cfg.get("trainable_emb", True), cfg.get("use_shape", False), cfg.get("use_crf", True), cfg.get("layers", 1))
    opt = keras.optimizers.Adam(cfg.get("lr", 1e-3), clipnorm=5.0); bs = cfg.get("batch", 32); n = len(ids_tr); hist = []; best = (-1, None, 0); rng = np.random.default_rng(cfg.get("seed", SEED))
    @tf.function(reduce_retracing=True)
    def step(ids, sh, y):
        with tf.GradientTape() as tape: l = model.loss(ids, sh, y, True)
        g = tape.gradient(l, model.trainable_variables); opt.apply_gradients(zip(g, model.trainable_variables)); return l
    wd = cfg.get("word_dropout", 0.0); t0 = time.time()
    for ep in range(1, max_epochs + 1):
        order = rng.permutation(n); tl = []
        for i in range(0, n, bs):
            b = order[i:i + bs]; ids = ids_tr[b].copy()
            if wd: ids = np.where((rng.random(ids.shape) < wd) & (ids > 0), 1, ids)          # word dropout: replace a word by <unk> so the model learns to handle unseen words
            tl.append(float(step(ids, sh_tr[b], y_tr[b])))
        va_loss = float(model.loss(ids_va, sh_va, y_va, False)); f1 = f1_score(gold_va, to_labels(model.predict_tags(ids_va, sh_va), id2tag), zero_division=0)
        hist.append({"epoch": ep, "train_loss": float(np.mean(tl)), "val_loss": va_loss, "val_f1": f1})
        if verbose: print(ep, round(np.mean(tl), 3), round(va_loss, 3), round(f1, 4), flush=True)
        if f1 > best[0]: best = (f1, model.get_weights(), ep)
        elif early_stop and ep - best[2] >= patience: break
    if early_stop: model.set_weights(best[1])            # restore the weights of the best validation epoch
    return model, hist, best[2], time.time() - t0
