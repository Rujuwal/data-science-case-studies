import os, pickle, numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Image, Table, TableStyle, KeepTogether, ListFlowable, ListItem)
from PIL import Image as PILImage

OUT = "Twitter_NER_RujuwalGarg.pdf"
E = pickle.load(open("eda.pkl", "rb")); L = pickle.load(open("lstm_results.pkl", "rb")); F = pickle.load(open("lstm_final.pkl", "rb")); RES = L["res"]; INFO = L["info"]
B = pickle.load(open("bert_results.pkl", "rb")) if os.path.exists("bert_results.pkl") else None
NAVY = colors.HexColor("#1f3a5f"); LIGHT = colors.HexColor("#eef3f9"); GREY = colors.HexColor("#8a94a3")
body = ParagraphStyle("body", fontName="Helvetica", fontSize=9.3, leading=13, spaceAfter=5, alignment=TA_LEFT)
small = ParagraphStyle("small", parent=body, fontSize=8, leading=10.5, textColor=colors.HexColor("#444444"))
cell = ParagraphStyle("cell", parent=body, fontSize=7.8, leading=9.6, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold", textColor=colors.white)
cellbc = ParagraphStyle("cellbc", parent=cellb, alignment=1)
title = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=NAVY, spaceAfter=4)
subtitle = ParagraphStyle("sub", fontName="Helvetica", fontSize=10.5, leading=14, textColor=GREY, spaceAfter=10)
h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=14, leading=18, textColor=NAVY, spaceBefore=10, spaceAfter=6, keepWithNext=1)
h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11, leading=14, textColor=NAVY, spaceBefore=8, spaceAfter=4, keepWithNext=1)
cap = ParagraphStyle("cap", parent=small, fontName="Helvetica-Oblique", alignment=1, spaceBefore=3, spaceAfter=8)
code = ParagraphStyle("code", parent=body, fontName="Courier", fontSize=7.1, leading=9.0, backColor=colors.HexColor("#f3f5f8"), borderPadding=4, spaceBefore=3, spaceAfter=8, leftIndent=4)
def P(t, s=body): return Paragraph(t, s)
def bullets(items, s=body): return ListFlowable([ListItem(Paragraph(i, s), leftIndent=12) for i in items], bulletType="bullet", bulletFontSize=6, leftIndent=12, bulletOffsetY=-1)
def fig(path, w_cm=16.6):
    im = PILImage.open(path); w, h = im.size; return Image(path, width=w_cm * cm, height=w_cm * cm * h / w)
def codeblock(txt): return Paragraph(txt.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace(" ", "&nbsp;").replace("\n", "<br/>"), code)
def table(rows, colw=None, hdr=True, left=(0,), font=7.8):
    data = []
    for ri, r in enumerate(rows):
        if hdr and ri == 0: data.append([Paragraph(str(c), cellb if ci in left else cellbc) for ci, c in enumerate(r)])
        else: data.append([Paragraph(str(c), cell) if isinstance(c, str) and (len(str(c)) > 22 or '<' in str(c)) else c for c in r])
    t = Table(data, colWidths=colw, repeatRows=1 if hdr else 0)
    st = [("FONTSIZE", (0, 0), (-1, -1), font), ("FONTNAME", (0, 0), (-1, -1), "Helvetica"), ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#c4ccd8")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5), ("ALIGN", (0, 0), (-1, -1), "CENTER")] + [("ALIGN", (c, 0), (c, -1), "LEFT") for c in left]
    if hdr: st += [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT])]
    t.setStyle(TableStyle(st)); return t
def footer(canvas, doc):
    canvas.saveState(); canvas.setFont("Helvetica", 7.5); canvas.setFillColor(GREY)
    canvas.drawString(1.8 * cm, 1.1 * cm, "Twitter | Named entity recognition on tweets"); canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"Page {doc.page}")
    canvas.setStrokeColor(colors.HexColor("#d5dbe5")); canvas.line(1.8 * cm, 1.5 * cm, A4[0] - 1.8 * cm, 1.5 * cm); canvas.restoreState()
doc = BaseDocTemplate(OUT, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.9 * cm, title="Twitter: Named entity recognition", author="Rujuwal Garg")
doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)], onPage=footer)])
W = doc.width

# ----------------------------------------------------------------------------- numbers
def f3(x): return f"{x:.3f}"
def byname(prefix): return [r for r in RES if r["name"].startswith(prefix)][0]
E1, E2, E3, E4, E5, E6, E7, E8 = [byname(f"E{i} ") for i in range(1, 9)]
sel = [r for r in RES if r["name"] == F["name"]][0]; ES = byname("ES"); ov = F["overall"]; rep = F["report"]; er = F["errors"]
H = [r for r in RES if r["name"][0] == "H"]; hf = [r["test"]["f1"] for r in H]
nE_tr, nE_te = E["n_ent_train"], E["n_ent_test"]
tr_ent = sum(E["ent_train"].values()); te_ent = sum(E["ent_test"].values())
types = ["person", "geo-loc", "company", "facility", "product", "musicartist", "sportsteam", "movie", "tvshow", "other"]
from sklearn.model_selection import train_test_split
from ner_lib import read_conll
_X, _Y = read_conll("train.conll"); _, _, _, _Yv = train_test_split(_X, _Y, test_size=0.15, random_state=42); NVAL = sum(t.startswith("B-") for s_ in _Yv for t in s_)
S = []

# ================================================================================================ 1 summary
S += [P("Business Case: Twitter - Named Entity Recognition on Tweets", title),
      P("Word2vec-initialised BiLSTM + CRF with a hand-built CRF layer, and a BERT fine-tuning pipeline | Rujuwal Garg", subtitle),
      P("1. Executive summary", h1),
      P(f"Twitter wants to tag tweets with the people, places, companies and other things they mention, without relying on hashtags. I trained a sequence tagger on the WNUT-16 tweet corpus ({E['n_train']:,} training tweets and {E['n_test']:,} test tweets, 10 entity types, CoNLL BIO format). "
        f"The model is a <b>bidirectional LSTM with a CRF output layer</b> on top of pretrained Twitter word vectors (word2vec text format), tested in {len(RES)} controlled runs."),
      table([["Model", "Precision", "Recall", "Entity F1"],
             ["Bidirectional LSTM + CRF, random embeddings (E1)", f3(E1["test"]["precision"]), f3(E1["test"]["recall"]), f3(E1["test"]["f1"])],
             ["BiLSTM + CRF, word2vec trained on the training tweets (E4)", f3(E4["test"]["precision"]), f3(E4["test"]["recall"]), f3(E4["test"]["f1"])],
             ["BiLSTM + CRF, Twitter vectors, frozen, 100k vocabulary, casing features (E7)", f3(E7["test"]["precision"]), f3(E7["test"]["recall"]), f3(E7["test"]["f1"])],
             [f"<b>Selected model</b> (best validation F1; E7 with learning rate 0.005)", f"<b>{f3(ov['precision'])}</b>", f"<b>{f3(ov['recall'])}</b>", f"<b>{f3(ov['f1'])}</b>"],
             ["BERT (bert-base-uncased) fine-tuned" if B else "BERT (bert-base-uncased) fine-tuned: <b>not trained, weights could not be downloaded</b>"] + ([f3(B['best']['test']['precision']), f3(B['best']['test']['recall']), f3(B['best']['test']['f1'])] if B else ["n/a", "n/a", "n/a"])],
            colw=[10.0 * cm, 2.4 * cm, 2.4 * cm, W - 14.8 * cm]),
      P(f"Table 1. Entity-level precision, recall and F1 on the official test set ({E['n_test']:,} tweets, {nE_te:,} entities). An entity counts only if both its boundaries and its type are right.", cap),
      bullets([f"<b>Pretrained vectors with wide coverage were the biggest gain.</b> Random embeddings gave F1 {f3(E1['test']['f1'])}; Twitter vectors frozen over a 100,000-word vocabulary gave {f3(E6['test']['f1'])}, and adding casing features {f3(E7['test']['f1'])}. The test tweets contain many words never seen in training ({E['oov_test_tokens'] * 100:.0f}% of test tokens), and the frozen wide vocabulary cuts that to {INFO['oov_test_big'] * 100:.0f}%.",
               f"<b>The CRF layer helped</b> (F1 {f3(E3['test']['f1'])} without it, {f3(E1['test']['f1'])} with it, same network and embeddings), because it learns which tag may follow which (an I- tag cannot start an entity).",
               f"<b>Early stopping</b> kept validation F1 at {f3(sel['val']['f1'])} after {sel['epochs_run']} epochs; the same model trained for 60 epochs without it ended at {f3(ES['hist'][-1]['val_f1'])} (test F1 {f3(ES['test']['f1'])} against {f3(sel['test']['f1'])}).",
               f"<b>The task is hard on this data.</b> The test set has {nE_te / nE_tr:.1f} times as many entities as the training set, and {E['oov_test_entity_tokens'] * 100:.0f}% of the tokens inside test entities never appear in training. Recall is the weak side ({f3(ov['recall'])}): the model finds a third of the entities, and gets about {er['seen_hit'] / er['seen_total'] * 100:.0f}% of those whose exact name it saw in training but only {er['unseen_hit'] / er['unseen_total'] * 100:.0f}% of new names."]),
      P("<b>Important notes.</b> (1) " + ("BERT was fine-tuned as the brief asks." if B else "The pretrained BERT weights live on huggingface.co, which my working environment blocks, so I could not train BERT. Section 7 gives the complete pipeline code and the plan, and says plainly that no BERT numbers are claimed.") +
        " (2) The brief asks for TensorFlow 2.15 and a ready-made CRF; this environment runs Python 3.13 with TensorFlow 2.22, where TensorFlow 2.15 and TF-Addons cannot be installed, so I wrote the CRF layer myself (section 4) and used the tf_keras (Keras 2) API, which is the API TensorFlow 2.15 uses.", small)]

# ================================================================================================ 2 problem and data
ex1 = E["examples"][0]; ex2 = E["examples"][1]
def conll_rows(ex):
    return [[w, l] for w, l in zip(*ex)]
S += [P("2. Problem statement and data", h1),
      P("<b>Problem.</b> Many tweets carry no hashtag, or carry a wrong or misspelt one. Named entity recognition (NER) finds and labels the names inside the text itself, so tweets can be tagged for trend and topic analysis without depending on what the author typed after the # sign. "
        "The model reads a tweet as a sequence of tokens and gives each token a tag that says whether it starts, continues or is outside a named entity, and of which type."),
      P("<b>Data.</b> WNUT-16 (the Workshop on Noisy User-generated Text 2016 shared task), as supplied by Scaler: two CoNLL files, one with the training tweets and one with the test tweets. Each line is a token and its tag, separated by a tab, and tweets are separated by blank lines. There are 10 entity types: person, geo-loc, company, facility, product, musicartist, movie, sportsteam, tvshow and other."),
      table([["Token"] + [w for w in ex1[0]], ["Tag"] + [l for l in ex1[1]]], colw=[1.4 * cm] + [(W - 1.4 * cm) / len(ex1[0])] * len(ex1[0]), font=6.6),
      P("Table 2. One training tweet as it appears in the CoNLL file (shown across; in the file each token and tag is on its own line). B- marks the first token of an entity, I- a continuation, O a token outside any entity.", cap),
      table([["Item", "Training file", "Test file"],
             ["Tweets", f"{E['n_train']:,}", f"{E['n_test']:,}"], ["Tokens", f"{E['tok_train']:,}", f"{E['tok_test']:,}"],
             ["Tokens per tweet (mean / max)", f"{E['len_train']['mean']:.1f} / {E['len_train']['max']:.0f}", f"{E['len_test']['mean']:.1f} / {E['len_test']['max']:.0f}"],
             ["Entities", f"{nE_tr:,} (mean length {E['ent_len_train']:.2f} tokens)", f"{nE_te:,} (mean length {E['ent_len_test']:.2f} tokens)"],
             ["Tweets with at least one entity", f"{E['tweets_with_ent_train'] * 100:.0f}%", f"{E['tweets_with_ent_test'] * 100:.0f}%"],
             ["Tokens tagged O", f"{E['o_share_train'] * 100:.1f}%", f"{E['o_share_test'] * 100:.1f}%"],
             ["Distinct normalised words in training / test tokens not seen in training", f"{E['vocab_train']:,}", f"{E['oov_test_tokens'] * 100:.1f}% of tokens, {E['oov_test_types'] * 100:.0f}% of word types"],
             ["Tag labels", "21 (O plus B- and I- for 10 types); no I- tag without a matching B- before it", "same"]], colw=[6.2 * cm, 5.9 * cm, W - 12.1 * cm], left=(0, 1, 2)),
      P("Table 3. Structure of the two files. There are no missing values: every token has a tag.", cap),
      KeepTogether([fig("figs/eda.png"), P("Figure 1. Entities per type, tweet length and the types of token in the training and test files.", cap)]),
      P(f"<b>What stands out.</b> (a) The classes are very imbalanced: {E['o_share_train'] * 100:.0f}% of training tokens are O, and movie and tvshow have only {E['ent_train']['movie']} entities each in training. "
        f"(b) The test set is not a sample of the training set: it has more entities per tweet ({E['tweets_with_ent_test'] * 100:.0f}% of tweets against {E['tweets_with_ent_train'] * 100:.0f}%), a different mix of types (geo-loc and company lead, where person leads in training) and many more URLs, hashtags and numbers. "
        f"(c) Tweets are noisy: mentions, hashtags and URLs make up {(E['kinds_train']['@mention'] + E['kinds_train']['#hashtag'] + E['kinds_train']['URL']) / E['tok_train'] * 100:.0f}% of training tokens. "
        f"(d) Capitalisation is a strong clue but not a rule: {E['cap_entity'] * 100:.0f}% of entity tokens start with a capital letter against {E['cap_other'] * 100:.0f}% of other tokens, yet entities such as 'twitter' and 'kings of leon' are written in lower case. "
        "(e) Entity names are often rare: the most common training entities are Twitter, Justin Bieber, YouTube and Lindsay Lohan, and most others occur once or twice.")]

# ================================================================================================ 3 preprocessing
S += [P("3. Preparing the data for the model", h1),
      P("<b>Reading and normalising.</b> The files were read into lists of tokens and tags (blank line = end of tweet). Before a token is looked up in the vocabulary it is normalised the way the Twitter word vectors were prepared: every URL becomes <i>&lt;url&gt;</i>, every @mention <i>&lt;user&gt;</i>, a number <i>&lt;number&gt;</i>, a hashtag loses its # sign, and everything else is lower-cased. "
        "Capitalisation is not thrown away: it is passed to the model separately as a small 'token shape' feature (capitalised, all capitals, digits, punctuation, mention, hashtag, URL)."),
      P("<b>Tokenizer.</b> A TensorFlow (Keras) <i>Tokenizer</i> was trained on the training tweets only, with an out-of-vocabulary token. Each tweet became a list of integer ids, padded with 0 to 40 tokens (the longest tweet has 39), and each tag became an integer in 1 to 21, with 0 for padding. A mask of the non-padding positions keeps the padding out of the LSTM, the loss and the decoder, so the labels stay aligned with the words."),
      codeblock("tk = Tokenizer(oov_token='<unk>', lower=False, filters='')\ntk.fit_on_texts([[norm(t) for t in tweet] for tweet in train_tokens])   # training vocabulary\ntk.fit_on_texts([[w] for w in pretrained.index_to_key[:100000]])        # + 100k most frequent vector words\nids = [tk.word_index.get(norm(t), 1) for t in tweet]                    # 1 = unknown word, 0 = padding"),
      P(f"<b>Split.</b> The training file was split 85:15 into {INFO['split'][0]:,} tweets for training and {INFO['split'][1]} for validation (random, seed 42). The validation tweets choose the epoch and the settings; the official test file ({INFO['split'][2]:,} tweets) is used only to report results. "
        "Because the validation tweets come from the same collection as the training tweets, they score higher than the test tweets, so validation F1 is used to pick a model and test F1 to describe it."),
      P("<b>Word vectors.</b> The brief asks for word2vec embeddings. I tried two sources, both stored in the word2vec text format and loaded with gensim:"),
      bullets([f"<b>Own word2vec</b> (skip-gram, 100 dimensions, window 5, 60 epochs) trained on the {INFO['split'][0]:,} training tweets only. This corpus is tiny, about 40,000 tokens.",
               f"<b>Pretrained Twitter vectors</b> (gensim's glove-twitter-100: 100 dimensions, 1.2 million words, trained on 2 billion tweets). These are GloVe vectors, not word2vec vectors, but they use the same file format and serve the same purpose. They cover {INFO['train_vocab_cov'] * 100:.0f}% of the training vocabulary. I used them because a sample of 2,034 tweets is far too small to learn good word meanings."]),
      P(f"<b>Two vocabularies.</b> 'Small' means only the {INFO['vocab_small']:,} words of the training tweets (test tokens unknown: {INFO['oov_test_small'] * 100:.1f}%). 'Wide' adds the 100,000 most frequent words of the Twitter vectors ({INFO['vocab_big']:,} words), so that a test word like 'Ohio' still has a meaningful vector even if training never showed it (test tokens unknown: {INFO['oov_test_big'] * 100:.1f}%). "
        "Only the vector file, not the test tweets, decides which words are added, so the test text is never used to build the vocabulary.")]

# ================================================================================================ 4 model
S += [P("4. The BiLSTM + CRF model", h1),
      P("<b>Architecture.</b> Each token goes through (1) an embedding layer (100 dimensions, initialised from word vectors, optionally with an 8-dimensional token-shape embedding added), (2) dropout, (3) an LSTM that reads the tweet left to right and, in the bidirectional model, another that reads it right to left, (4) dropout, (5) a dense layer that gives one score per tag for each token, and (6) a linear-chain CRF."),
      P("<b>Why a bidirectional LSTM.</b> To tag 'Apple' the model needs the words before and after it ('ate an Apple' against 'Apple released'). A one-direction LSTM only sees what came before; the bidirectional model combines a forward and a backward pass, so every token's representation uses the whole tweet. The cost is twice the parameters in the recurrent layer, and the model cannot be used to predict one word at a time as text arrives."),
      P("<b>Why a CRF layer.</b> A plain softmax picks each tag on its own and can produce impossible sequences such as O followed by I-person. The CRF scores a whole tag sequence as the sum of the per-token scores and learned transition scores between tags, and training maximises the probability of the correct sequence; at prediction time Viterbi decoding finds the best sequence. "
        "TensorFlow Addons, which provided a CRF for TensorFlow 2.15, cannot be installed with the Python and TensorFlow versions here, so the CRF layer is implemented directly in TensorFlow (about 40 lines, shown in part below) and checked by reproducing the stored predictions after rebuilding the model."),
      codeblock("def nll(self, emis, y, mask):                       # emis [B,T,K] tag scores, y [B,T] gold tags, mask [B,T]\n    gold = start[y0] + emis[:,0,y0] + sum_t mask_t * (trans[y_{t-1}, y_t] + emis[:,t,y_t]) + end[y_last]\n    alpha = start + emis[:,0]                               # forward algorithm: log-sum over all tag sequences\n    for t in range(1, T):\n        nxt = logsumexp(alpha[:,:,None] + trans[None], axis=1) + emis[:,t]\n        alpha = where(mask[:,t] > 0, nxt, alpha)            # padded positions leave alpha unchanged\n    return mean(logsumexp(alpha + end) - gold)            # negative log-likelihood of the gold sequence"),
      P("<b>Training.</b> Adam with gradient clipping (norm 5), mini-batches of 32 tweets, dropout 0.5, up to 60 epochs. After every epoch the model predicts the validation tweets and its entity-level F1 is computed; training stops after 8 epochs without improvement (early stopping), and the weights of the best epoch are restored. "
        "<b>Metrics</b> are entity-level precision, recall and F1 from the <i>seqeval</i> library: an entity is correct only if its boundaries and its type both match. This is stricter than token accuracy, which would be 90% to 95% for a model that predicts O everywhere."),
      P("<b>Aligning labels to input.</b> Labels and tokens stay in the same positions in the padded arrays; the mask ignores positions after the end of the tweet; predictions are cut at each tweet's true length and converted back to tag names, so that each predicted tag lines up with its word.")]

# ================================================================================================ 5 experiments
rows = [["Run", "Val F1", "Test P", "Test R", "Test F1", "Best epoch / run", "Time"]]
for r in RES: rows.append([r["name"], f3(r["val"]["f1"]), f3(r["test"]["precision"]), f3(r["test"]["recall"]), f3(r["test"]["f1"]), f"{r['best_epoch']} / {r['epochs_run']}", f"{r['seconds']:.0f} s"])
S += [P("5. Experiments", h1),
      P("All runs use seed 42 and the same 85:15 split. E1 to E8 change one design choice at a time; the H runs then vary one hyperparameter at a time around the best base configuration (E7), and the last run turns early stopping off. Selection used validation F1 only. Test scores are shown for every run to see the effect of each choice, but they were not used to choose."),
      table(rows, colw=[7.0 * cm, 1.4 * cm, 1.4 * cm, 1.4 * cm, 1.5 * cm, 2.5 * cm, W - 15.2 * cm], left=(0,), font=7.2),
      P("Table 4. All BiLSTM-CRF runs. 'Best epoch / run' is the epoch with the best validation F1 and the number of epochs run before stopping.", cap),
      KeepTogether([fig("figs/lstm_experiments.png"), P("Figure 2. Validation and test F1 of the base experiments, and validation F1 per epoch for four of them.", cap)]),
      P("5.1 What each choice did", h2),
      bullets([f"<b>Bidirectional against one direction (E1 against E2).</b> On the test set the bidirectional model is ahead ({f3(E1['test']['f1'])} against {f3(E2['test']['f1'])}); on the validation tweets the one-direction model scored slightly higher ({f3(E2['val']['f1'])} against {f3(E1['val']['f1'])}), and the validation set has only about {NVAL} entities, so the evidence is mixed. Context from both sides is the more plausible explanation of the test gain, but I would call this a small effect.",
               f"<b>CRF against softmax (E1 against E3).</b> The CRF gave a consistent gain on both sets (test F1 {f3(E3['test']['f1'])} to {f3(E1['test']['f1'])}, validation {f3(E3['val']['f1'])} to {f3(E1['val']['f1'])}).",
               f"<b>Embedding source (E1, E4, E5).</b> Word2vec trained on the training tweets barely helped ({f3(E1['test']['f1'])} to {f3(E4['test']['f1'])}): the corpus is too small. Pretrained Twitter vectors, still limited to the training vocabulary, reached {f3(E5['test']['f1'])}.",
               f"<b>Coverage of unseen words (E5 against E6).</b> Freezing the Twitter vectors and widening the vocabulary to 100,000 words raised test F1 from {f3(E5['test']['f1'])} to {f3(E6['test']['f1'])}, and recall from {f3(E5['test']['recall'])} to {f3(E6['test']['recall'])}. Two things changed at once (frozen and wide), so I cannot say how much each contributed; a trainable wide vocabulary was too slow to run here (it makes the optimiser update 10 million embedding values at each step).",
               f"<b>Casing features (E6 against E7, E5 against E8).</b> +{(E7['test']['f1'] - E6['test']['f1']) * 100:.1f} and +{(E8['test']['f1'] - E5['test']['f1']) * 100:.1f} F1 points. The tokenizer lower-cases words, so without this feature the model cannot see that 'Paris' is capitalised and 'paris' is not.",
               f"<b>Hyperparameters (H runs).</b> Across units 64 to 256, dropout 0.3 to 0.6, learning rate 0.001 to 0.005, batch 16 to 64, a second LSTM layer and word dropout, test F1 stayed between {min(hf):.3f} and {max(hf):.3f}. Differences of about 0.02 are within what one random seed can change, so these are fine adjustments and not clear winners. The best validation F1 came from learning rate 0.005 (validation {f3(sel['val']['f1'])}), so that is the selected configuration; batch 16 scored higher on the test set ({f3(byname('H batch = 16')['test']['f1'])}), but choosing by test would be unfair and I did not."]),
      P("5.2 Effect of early stopping", h2),
      KeepTogether([fig("figs/lstm_early_stopping.png", 14.6), P("Figure 3. The selected configuration with early stopping, and the same configuration trained for the full 60 epochs.", cap)]),
      P(f"With early stopping, training ended after {sel['epochs_run']} epochs and kept epoch {sel['best_epoch']} (validation F1 {f3(sel['val']['f1'])}). Without it, training ran all 60 epochs; validation loss rose again after about epoch {int(np.argmin([h['val_loss'] for h in ES['hist']])) + 1} while the training loss kept falling, and the last-epoch validation F1 was {f3(ES['hist'][-1]['val_f1'])}. "
        f"On the test set the early-stopped model scored {f3(sel['test']['f1'])} against {f3(ES['test']['f1'])}: a gain of {(sel['test']['f1'] - ES['test']['f1']) * 100:.1f} points for {ES['epochs_run'] - sel['epochs_run']} fewer epochs. The effect is real but modest, and it comes from one run each.")]

# ================================================================================================ 6 final results
rt = [["Entity type", "Precision", "Recall", "F1", "Test entities"]] + [[t, f3(rep[t]["precision"]), f3(rep[t]["recall"]), f3(rep[t]["f1-score"]), f"{int(rep[t]['support']):,}"] for t in types] + \
     [["<b>All (micro average)</b>", f"<b>{f3(rep['micro avg']['precision'])}</b>", f"<b>{f3(rep['micro avg']['recall'])}</b>", f"<b>{f3(rep['micro avg']['f1-score'])}</b>", f"{int(rep['micro avg']['support']):,}"], ["Macro average", f3(rep["macro avg"]["precision"]), f3(rep["macro avg"]["recall"]), f3(rep["macro avg"]["f1-score"]), ""]]
miss = er["missed"]; wb = er["wrong_boundary"]; wt = er["wrong_type"]; spur = er["spurious"]
S += [P("6. Results of the selected BiLSTM-CRF", h1),
      P(f"The selected model (bidirectional, 128 units, frozen Twitter vectors over 100,000 words, casing features, dropout 0.5, learning rate 0.005, early stopping) scores <b>precision {f3(ov['precision'])}, recall {f3(ov['recall'])} and F1 {f3(ov['f1'])}</b> on the {E['n_test']:,} test tweets."),
      table(rt, colw=[4.6 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 3.0 * cm]),
      P("Table 5. Test scores per entity type.", cap),
      KeepTogether([fig("figs/lstm_per_type.png", 10.6), P("Figure 4. Precision, recall and F1 per entity type.", cap)]),
      bullets([f"<b>Best types:</b> geo-loc (F1 {f3(rep['geo-loc']['f1-score'])}) and person ({f3(rep['person']['f1-score'])}). Place and person names are common in the training tweets and also well represented in the Twitter word vectors.",
               f"<b>Company</b> has good precision ({f3(rep['company']['precision'])}) but low recall ({f3(rep['company']['recall'])}): the model knows Twitter and YouTube but misses the long tail of brands.",
               f"<b>Weak types:</b> musicartist, tvshow, movie, product and other score near zero to 0.15. They have few training examples (34 to 97 entities for movie, tvshow, product and musicartist), and the names are often ordinary words (a band called 'Kings and Queens', a film called 'The Town'), which only the surrounding words can reveal.",
               f"<b>Precision against recall:</b> the model is cautious. It predicts {int(round(ov['recall'] * nE_te / ov['precision'])):,} entities, against {nE_te:,} real ones, and about half of its predictions are right."]),
      P("6.1 Where the errors come from", h2),
      table([["Kind of error on the test set", "Entities", "Share of the real entities"],
             ["Found, boundaries and type correct", f"{er['seen_hit'] + er['unseen_hit']:,}", f"{(er['seen_hit'] + er['unseen_hit']) / nE_te * 100:.1f}%"],
             ["Missed completely (all tokens predicted O)", f"{miss:,}", f"{miss / nE_te * 100:.1f}%"],
             ["Right boundaries, wrong type", f"{wt:,}", f"{wt / nE_te * 100:.1f}%"],
             ["Overlapping prediction with wrong boundaries", f"{wb:,}", f"{wb / nE_te * 100:.1f}%"],
             ["Extra predictions that overlap no real entity (spurious)", f"{spur:,}", "n/a"],
             ["Real entities whose exact name and type appeared in the training tweets", f"{er['seen_total']:,}  (found: {er['seen_hit'] / er['seen_total'] * 100:.0f}%)", f"{er['seen_total'] / nE_te * 100:.0f}%"],
             ["Real entities with a name and type never seen in training", f"{er['unseen_total']:,}  (found: {er['unseen_hit'] / er['unseen_total'] * 100:.0f}%)", f"{er['unseen_total'] / nE_te * 100:.0f}%"]], colw=[9.4 * cm, 4.6 * cm, W - 14.0 * cm], left=(0,)),
      P("Table 6. Error analysis of the selected model. 'Seen' means the same lower-cased name with the same type occurs among the training or validation tweets.", cap),
      P(f"Most of the loss is recall on <b>new names</b>: {er['unseen_total'] / nE_te * 100:.0f}% of the test entities never appeared in training, and the model finds {er['unseen_hit'] / er['unseen_total'] * 100:.0f}% of them against {er['seen_hit'] / er['seen_total'] * 100:.0f}% of the familiar ones. "
        "This is the reason the pretrained vectors matter, and also the reason a pretrained language model such as BERT, which has read far more text, is the natural next step.")]
S += [P("6.2 Predictions on my own sentences", h2),
      KeepTogether([table([["Sentence", "Entities found by the model"]] + [[" ".join(m["words"]), "; ".join(f"{a} [{b}]" for a, b in m["entities"]) or "(none)"] for m in F["mine"]], colw=[9.4 * cm, W - 9.4 * cm], left=(0, 1)),
      P("Table 7. The selected BiLSTM-CRF on eight new tweets I wrote.", cap)]),
      P("Mixed, as the scores suggest. Correct: London, Coldplay (musicartist), Wembley Stadium (facility), Chicago, iPhone, Sarah, Microsoft, Satya Nadella, New York. Wrong or incomplete: 'Taylor Swift' is tagged person, where this corpus would call her a musicartist; 'Tim Cook' is labelled a product instead of a person; 'Thrones' and 'HBO' are both labelled tvshow, and 'Game of' is missed; "
        "'Starbucks near Central Park' is merged into one facility; and Real Madrid, Barcelona (sports teams), Bernabeu, and the film Avengers Endgame were missed. Names that are common in tweets are caught; teams and films are the weak spots, as in Table 5.")]

# ================================================================================================ 7 BERT
S += [P("7. Transformer model (BERT)", h1)]
if B is None:
    S += [P("<b>Status: not trained.</b> The brief asks for fine-tuning <i>bert-base-uncased</i> from the transformers library. The model weights, configuration and word-piece vocabulary are downloaded from huggingface.co, and that site is blocked in the environment where I worked, so the tokenizer could not even be loaded. "
            "I did not substitute another model or report any BERT numbers. The script <i>ner_bert.py</i> in the project repository contains the complete pipeline, written for TensorFlow, and it runs unchanged where the site is reachable. What it does:"),
          bullets(["<b>Load</b> the model config, the pretrained TFBertForTokenClassification (22 output labels) and the matching fast tokenizer.",
                   "<b>Tokenise</b> each tweet as a list of words with <i>is_split_into_words</i> and a maximum of 64 word pieces, which adds [CLS] and [SEP] and splits rare words into pieces: '@SammieLynnsMom' or a URL becomes many pieces.",
                   "<b>Align labels</b> with <i>word_ids()</i>: only the first piece of a word gets the word's label; other pieces, [CLS], [SEP] and padding get -100 and are ignored by the loss. Check, after tokenising, how many pieces each word became, how many tweets are cut at 64 pieces and that no label is shifted.",
                   "<b>Train</b> with Adam, a linear warm-up and decay, gradient clipping, the same 85:15 split, early stopping on validation entity F1; three settings are compared (learning rate 5e-5 or 3e-5, batch 16 or 32, epochs and early stopping), and the best validation model is saved with <i>save_pretrained</i>.",
                   "<b>Predict</b>: take the argmax at each word's first piece and join the pieces back into words, then score with seqeval as for the BiLSTM-CRF, and try the model on my own sentences."]),
          codeblock("enc = tok(tweet_words, is_split_into_words=True, truncation=True, max_length=64, padding='max_length')\nfor j, w in enumerate(enc.word_ids(i)):\n    if w is not None and w != prev: labels[i, j] = tag_id[tags[i][w]]     # first sub-token carries the label\n    else:                           labels[i, j] = -100                    # other pieces, [CLS], [SEP], padding\n    prev = w\n# prediction: tags[word] = argmax(logits at the first sub-token of that word)"),
          P("Expectation, not a result: a pretrained transformer should help most where the BiLSTM-CRF is weakest, the new and rare names, because it has seen far more text. I will not quote a number before the run exists.")]
else:
    S += [P("BERT results go here.")]

# ================================================================================================ 8 questions
S += [P("8. Questionnaire", h1),
      P("<b>1. Define the problem statement and where this and modifications of this can be used.</b>", h2),
      P("<b>Problem:</b> given a tweet, find every span of words that names a person, place, company, facility, product, music artist, movie, sports team, TV show or another named thing, and give it a type, without relying on the author's hashtags. The output supports trend and topic analysis, and a tweet can be tagged even if it has no hashtag or a wrong one. "
        "<b>Uses of NER and its variants:</b> brand and product monitoring and customer-support routing; news and event tracking; search and recommendation (links from a mention to a knowledge-base entry, entity linking); content moderation and ad targeting; question answering and chatbots; "
        "extracting drugs, genes and symptoms from medical text; finding parties, dates and amounts in contracts and invoices; anonymising text by removing names; and compliance checks for companies and people in financial news."),
      P("<b>2. Explain the data format (CoNLL BIO format).</b>", h2),
      P("A text file with one token per line, the token first and its label last, and an empty line between sentences (here, tweets). The label says what the token is: <b>B-</b>type begins an entity, <b>I-</b>type continues the same entity, and <b>O</b> means outside any entity. "
        "'Harry B-PER, Potter I-PER, was O' marks 'Harry Potter' as one person; 'Disney B-facility, World I-facility' marks one facility. The B tag matters because it separates two entities of the same type that sit next to each other. "
        f"In this dataset the label set has 21 tags (O plus B and I for 10 types), and the files are tab separated."),
      P("<b>3. What other NER data annotation formats are available and how are they different?</b>", h2),
      table([["Format", "How it marks entities", "Difference from BIO"],
             ["IO", "I-type inside an entity, O outside", "Simpler, but two adjacent entities of one type cannot be told apart"],
             ["IOB1 (original CoNLL-2003)", "B- only when an entity follows another of the same type, else I-", "B is rarely used; the older convention of the CoNLL-2003 files"],
             ["BIOES / BILOU", "Adds E- (end) and S- (single-token entity), or L- and U-", "Marks the end and single tokens explicitly; more tags, often a little more accurate"],
             ["Span or stand-off (brat .ann, JSON offsets, spaCy)", "Start and end character offsets plus a type, stored apart from the text", "Not tied to tokenisation; allows overlapping or nested entities"],
             ["Inline tags (XML/SGML, markdown)", "Entity wrapped in tags in the text: &lt;PER&gt;Harry Potter&lt;/PER&gt;", "Human readable; needs parsing and cannot nest easily"]], colw=[4.4 * cm, 6.0 * cm, W - 10.4 * cm], left=(0, 1, 2)),
      P("<b>4. Why do we need tokenization of the data in our case?</b>", h2),
      P("A model works on numbers, not text, and the labels belong to tokens, so the text must first be cut into units that each get an id and a tag. The CoNLL files are already split into words, so for the BiLSTM-CRF the tokenizer's job is to build the vocabulary and turn each word into an integer id that selects its embedding. "
        "For BERT, tokenisation is needed in another way: BERT only knows its own word-piece vocabulary (about 30,000 pieces), so each word must be split into those pieces ('Vancouver' may stay whole, a handle or URL becomes many pieces), and special tokens [CLS] and [SEP] are added. "
        "Because there is one tag per word but several pieces per word, the labels then have to be realigned to the pieces (first piece carries the label), and the predictions joined back to words. On tweets this matters more than on clean text, because of misspellings, handles, hashtags and URLs."),
      P("<b>5. What other models can you use for this task?</b>", h2),
      bullets(["<b>Classical:</b> a CRF on hand-made features (word shape, prefixes and suffixes, neighbouring words, gazetteers), or a Hidden Markov Model; these are fast and strong with little data.",
               "<b>Neural:</b> BiLSTM-CRF with character-level embeddings (a character CNN or LSTM helps with misspelt and new words), BiGRU, convolutional taggers.",
               "<b>Contextual embeddings:</b> ELMo or Flair embeddings feeding a BiLSTM-CRF.",
               "<b>Transformers:</b> BERT and its variants (RoBERTa, DistilBERT, ALBERT, DeBERTa); BERTweet and TwHIN-BERT, which are pretrained on tweets; XLM-R for several languages; with or without a CRF on top.",
               "<b>Other approaches:</b> span-based and generative models, and large language models used with a prompt or a few examples; spaCy's NER pipeline for a ready-made option."]),
      P("<b>6. Did early stopping have any effect on the training and results?</b>", h2),
      P(f"Yes, a modest one. For the BiLSTM-CRF, early stopping on validation entity F1 ended training after {sel['epochs_run']} epochs (best epoch {sel['best_epoch']}) and gave validation F1 {f3(sel['val']['f1'])} and test F1 {f3(sel['test']['f1'])}. Training the same model for all 60 epochs let it overfit (validation loss rose after epoch {int(np.argmin([h['val_loss'] for h in ES['hist']])) + 1}) and gave validation F1 {f3(ES['hist'][-1]['val_f1'])} and test F1 {f3(ES['test']['f1'])}, so early stopping saved time and improved both slightly (section 5.2). "
        + ("" if B else "I have no BERT measurement of this effect, because BERT was not trained.")),
      P("<b>7. How does the BERT model expect a pair of sentences to be processed?</b>", h2),
      P("As one sequence: <b>[CLS] sentence A [SEP] sentence B [SEP]</b>. [CLS] is a start token whose output is used for sentence-level classification; [SEP] marks the end of each sentence. A second input, <i>token_type_ids</i>, holds 0 for every token of sentence A (including [CLS] and the first [SEP]) and 1 for every token of sentence B, so that the model knows which sentence a token belongs to; "
        "the attention mask marks real tokens against padding, and position embeddings are added. The tokenizer does this when called with two texts, <i>tok(text_a, text_b)</i>. BERT was pretrained with this format for its next-sentence-prediction task, and it is the format used for tasks such as entailment and question answering. "
        "For NER there is only one 'sentence' per tweet: [CLS] tweet [SEP], with all type ids 0."),
      P("<b>8. Why choose attention-based models over recurrent ones?</b>", h2),
      bullets(["<b>Parallel training:</b> an RNN must process tokens one after another; self-attention processes all tokens at once, so training is much faster on GPUs.",
               "<b>Long-range dependencies:</b> any token can look directly at any other token in one step, while an RNN must pass information through every step in between, where it fades (vanishing gradients).",
               "<b>Better use of pretraining:</b> the transformer scales to very large pretraining, and pretrained models such as BERT transfer well to NER and other tasks.",
               "<b>Interpretability:</b> attention weights show which words the model used.",
               "<b>Costs:</b> attention grows with the square of the length, and transformers need more data or pretraining and more memory; for short tweets and little data, a BiLSTM-CRF is still a sensible, cheap baseline, as the results here show."]),
      P("<b>9. Differentiate BERT and simple transformers.</b>", h2),
      P("The question can mean two things, so both are covered. <b>(a) BERT against a plain (vanilla) Transformer:</b> the original Transformer has an encoder and a decoder and is trained end to end for a task such as translation, reading left to right in the decoder. "
        "BERT keeps only the <b>encoder</b> stack, is <b>bidirectional</b> (every token sees the left and right context), and is <b>pretrained</b> on large text with masked-word prediction and next-sentence prediction, and then fine-tuned with a small task layer. "
        "<b>(b) BERT against the Simple Transformers library:</b> BERT is a model; Simple Transformers is a Python library that wraps Hugging Face's transformers so that a model such as BERT can be trained for classification, NER or question answering in a few lines, with less control over the training loop than the code written here."),
      P("9. Limits and reproducibility", h1),
      bullets([f"<b>Single seeds, small validation set.</b> Each run was done once, and the validation set has about {NVAL} entities, so differences of about 0.02 F1 between runs are within noise.",
               "<b>Test distribution.</b> The test tweets differ from the training tweets (more entities, more unseen names); scores here are lower than on held-out tweets from the training period would be.",
               "<b>Pretrained vectors are GloVe</b> (word2vec file format), not word2vec trained by the word2vec algorithm; own word2vec on 2,034 tweets was tested and was too small to help.",
               "<b>No character-level features</b> and no gazetteers were used; these are the usual next steps, together with BERT-class models and model averaging over several seeds.",
               "<b>Software:</b> Python 3.13, TensorFlow 2.22 through tf_keras (Keras 2 API), gensim, seqeval, transformers 4.57 for the BERT script; TensorFlow 2.15 as in the brief could not be installed."]),
      P("<b>Reproducibility.</b> Seed 42. The code in the accompanying repository runs in this order: ner_eda.py, ner_lstm.py, ner_lstm_report.py, ner_bert.py (needs huggingface.co), build_pdf.py. The pretrained Twitter vectors are downloaded with gensim's downloader.", small)]
doc.build(S); print("built", OUT)
