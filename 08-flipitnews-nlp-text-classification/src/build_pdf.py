import pickle, numpy as np, pandas as pd
from nltk.stem import PorterStemmer
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Image, Table, TableStyle, KeepTogether, ListFlowable, ListItem, PageBreak)
from PIL import Image as PILImage

OUT = "FlipItNews_NLP_RujuwalGarg.pdf"
R = pickle.load(open("results.pkl", "rb")); D = R["default"]; T = R["tuned"]; CV = R["cv"]; DD = R["dedup"]; LC = R["learning_curve"]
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
code = ParagraphStyle("code", parent=body, fontName="Courier", fontSize=7.3, leading=9.3, backColor=colors.HexColor("#f3f5f8"), borderPadding=4, spaceBefore=3, spaceAfter=8, leftIndent=4)

def P(t, s=body): return Paragraph(t, s)
def bullets(items, s=body):
    return ListFlowable([ListItem(Paragraph(i, s), leftIndent=12) for i in items], bulletType="bullet", bulletFontSize=6, leftIndent=12, bulletOffsetY=-1)
def fig(path, w_cm=16.6):
    im = PILImage.open(path); w, h = im.size
    return Image(path, width=w_cm * cm, height=w_cm * cm * h / w)
def pc(x, d=1): return f"{x * 100:.{d}f}%"
def codeblock(txt): return Paragraph(txt.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace(" ", "&nbsp;").replace("\n", "<br/>"), code)
def table(rows, colw=None, hdr=True, left=(0,), font=8):
    data = []
    for ri, r in enumerate(rows):
        if hdr and ri == 0: data.append([Paragraph(str(c), cellb if ci in left else cellbc) for ci, c in enumerate(r)])
        else: data.append([Paragraph(str(c), cell) if isinstance(c, str) and len(str(c)) > 24 else c for c in r])
    t = Table(data, colWidths=colw, repeatRows=1 if hdr else 0)
    st = [("FONTSIZE", (0, 0), (-1, -1), font), ("FONTNAME", (0, 0), (-1, -1), "Helvetica"), ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#c4ccd8")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5), ("ALIGN", (0, 0), (-1, -1), "CENTER")] + [("ALIGN", (c, 0), (c, -1), "LEFT") for c in left]
    if hdr: st += [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT])]
    t.setStyle(TableStyle(st)); return t
def footer(canvas, doc):
    canvas.saveState(); canvas.setFont("Helvetica", 7.5); canvas.setFillColor(GREY)
    canvas.drawString(1.8 * cm, 1.1 * cm, "FlipItNews | News article classification with NLP"); canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"Page {doc.page}")
    canvas.setStrokeColor(colors.HexColor("#d5dbe5")); canvas.line(1.8 * cm, 1.5 * cm, A4[0] - 1.8 * cm, 1.5 * cm); canvas.restoreState()
doc = BaseDocTemplate(OUT, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.9 * cm, title="FlipItNews: News article classification with NLP", author="Rujuwal Garg")
doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)], onPage=footer)])
W = doc.width

# ------------------------------------------------------------------------------------------ numbers
n, ncol = R["shape"]; cnt = R["counts"]; share = R["share"]; CL = R["classes"]; M = ["Naive Bayes", "Decision Tree", "Nearest Neighbors", "Random Forest"]
ld = R["len_desc"]; lbc = R["len_by_cat"]; ex = R["example"]; sp = R["split"]
nbt = D[("Naive Bayes", "tfidf")]; nbb = D[("Naive Bayes", "bow")]
ps = PorterStemmer(); stem_ex = {w: ps.stem(w) for w in ["studies", "companies", "running", "better", "universities"]}
lem_ex = {"studies": "study", "companies": "company", "running": "run", "better": "better", "universities": "university"}
from lemminflect import getLemma
for w in lem_ex:
    for pos in ("NOUN", "VERB"):
        r_ = getLemma(w, pos, lemmatize_oov=False)
        if r_ and r_[0] != w: lem_ex[w] = r_[0]; break
    else: lem_ex[w] = w
ci = 1.96 * (0.97 * 0.03 / sp["test"]) ** 0.5 * 100
S = []

# ================================================================================================ 1 summary
S += [P("Business Case: FlipItNews - News Article Classification with NLP", title),
      P("Cleaning text, vectorising it with Bag of Words and TF-IDF, and comparing four classifiers | Rujuwal Garg", subtitle),
      P("1. Executive summary", h1),
      P(f"FlipItNews wants to sort incoming news stories into five categories (Politics, Technology, Sports, Business, Entertainment) automatically. The file has <b>{n:,} articles</b>, each with a category and the full text. "
        f"I cleaned the text with a function of my own (remove non-letters, remove stop words, tokenise, lemmatise), encoded the target, built Bag of Words and TF-IDF features, split the data 75:25 and compared four models: Naive Bayes, Decision Tree, Nearest Neighbors and Random Forest."),
      table([["Model", "Accuracy: BoW", "Accuracy: TF-IDF", "Macro F1: TF-IDF", "5-fold CV (TF-IDF)", "Tuned test accuracy"]] +
            [[m, pc(D[(m, 'bow')]['accuracy']), pc(D[(m, 'tfidf')]['accuracy']), f"{D[(m, 'tfidf')]['f1']:.3f}", f"{CV[(m, 'tfidf')][0] * 100:.1f}% +/- {CV[(m, 'tfidf')][1] * 100:.1f}", pc(T[m]['test_accuracy'])] for m in M],
            colw=[3.6 * cm, 2.6 * cm, 2.8 * cm, 2.7 * cm, 3.1 * cm, 2.6 * cm]),
      P(f"Table 1. Test results on {sp['test']} articles the models never saw (training: {sp['train']:,}). Random seed 42, stratified split.", cap),
      bullets([f"<b>Naive Bayes is the best of the three models the brief asks about</b> ({pc(nbt['accuracy'])} with TF-IDF, {pc(nbb['accuracy'])} with Bag of Words), ahead of Random Forest ({pc(D[('Random Forest','tfidf')]['accuracy'])}) and Nearest Neighbors ({pc(D[('Nearest Neighbors','tfidf')]['accuracy'])}). It is also the cheapest to train: about {D[('Naive Bayes','tfidf')]['fit_s'] * 1000:.0f} milliseconds against {D[('Random Forest','tfidf')]['fit_s']:.1f} seconds for the forest.",
               f"<b>The Decision Tree is clearly the weakest</b> ({pc(D[('Decision Tree','tfidf')]['accuracy'])}): with over 10,000 word features a single tree splits on a few words and does not generalise.",
               f"<b>The top three are close.</b> One test article is worth {100 / sp['test']:.2f} percentage points and the 95% margin on a score near 97% is about +/- {ci:.1f} points, so I treat the gaps among Naive Bayes, Random Forest and Nearest Neighbors as small. Naive Bayes led in every view except one (a de-duplicated split in section 5.5, where Nearest Neighbors was ahead by 1.5 points).",
               f"<b>Bag of Words against TF-IDF is a mixed result</b>: Bag of Words is a little better for Naive Bayes, Decision Tree and Random Forest, and TF-IDF is better for Nearest Neighbors (+{(D[('Nearest Neighbors','tfidf')]['accuracy'] - D[('Nearest Neighbors','bow')]['accuracy']) * 100:.1f} points).",
               f"<b>Data quality:</b> {R['dups']} of the {n:,} rows are exact duplicates (54 of them in Technology), and {R['dup_leak']} test articles also appear in the training set. I follow the brief for the main numbers and show a de-duplicated check as well."]),
      P("<b>Tools note.</b> NLTK's word lists and WordNet need a separate download that was blocked in my working environment, so I used scikit-learn's English stop-word list, NLTK's tokenizer and the <i>lemminflect</i> lemmatizer (its dictionary comes inside the pip package). The steps are the ones the brief asks for; a different stop-word list changes a few words, not the method.", small)]

# ================================================================================================ 2 libraries, data
S += [P("2. Libraries and data", h1),
      P("The libraries used are pandas and NumPy for the data, NLTK, lemminflect and scikit-learn for the text work, scikit-learn for the models and metrics, and matplotlib and seaborn for the charts. The file was read with pandas from the course link."),
      codeblock("import re, time, numpy as np, pandas as pd\nimport matplotlib.pyplot as plt, seaborn as sns\nfrom nltk.tokenize import TreebankWordTokenizer\nfrom lemminflect import getLemma\nfrom sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer\nfrom sklearn.preprocessing import LabelEncoder\nfrom sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold\nfrom sklearn.naive_bayes import MultinomialNB\nfrom sklearn.tree import DecisionTreeClassifier\nfrom sklearn.neighbors import KNeighborsClassifier\nfrom sklearn.ensemble import RandomForestClassifier\nfrom sklearn.metrics import accuracy_score, confusion_matrix, classification_report\n\ndf = pd.read_csv('flipitnews-data.csv')        # columns: Category, Article"),
      P("2.1 Structure of the data", h2),
      table([["Item", "Finding"],
             ["Shape", f"{n:,} rows x {ncol} columns (Category, Article)"],
             ["Missing values", "None in either column"],
             ["Exact duplicate rows", f"{R['dups']} ({R['dups'] / n * 100:.1f}%); {n - R['dups']:,} unique articles. By category: " + ", ".join(f"{k} {v}" for k, v in R['dup_by_cat'].items())],
             ["Article length (words)", f"mean {ld['mean']:.0f}, median {ld['50%']:.0f}, min {ld['min']:.0f}, max {ld['max']:,.0f}"],
             ["Text format", "Already lower case, with punctuation and double spaces left in; no markup"]], colw=[4.4 * cm, W - 4.4 * cm], left=(0, 1)),
      P("Table 2. Structure of the dataset.", cap),
      P("2.2 Articles per category", h2),
      KeepTogether([fig("figs/categories.png"), P("Figure 1. Articles per category, their share, and article length by category.", cap)]),
      P(f"<b>Sports ({cnt['Sports']}) and Business ({cnt['Business']})</b> are the largest categories, each about 23% of the data, and <b>Entertainment ({cnt['Entertainment']})</b> is the smallest at {share['Entertainment']:.1f}%. The classes are fairly balanced (the largest is {cnt.max() / cnt.min():.2f} times the smallest), so accuracy is a fair headline metric, and I use a stratified split so each class keeps its share in both sets. "
        f"<b>Technology has {cnt['Technology']} articles</b> as stored, but 54 of them are duplicates, which leaves {cnt['Technology'] - 54} unique ones. Technology and Politics articles are longest (median {lbc.loc['Technology', 'median']:.0f} and {lbc.loc['Politics', 'median']:.0f} words) and Business and Entertainment the shortest ({lbc.loc['Business', 'median']:.0f} and {lbc.loc['Entertainment', 'median']:.0f})."),
      ]

# ================================================================================================ 3 text processing
S += [P("3. Processing the text", h1),
      P("Raw text has words that carry no topic information (the, of, was), several forms of the same word (market, markets), and punctuation and numbers that a classifier does not need. The function below makes four changes in order, and the whole corpus passes through it once."),
      codeblock("STOP = set(ENGLISH_STOP_WORDS); TOK = TreebankWordTokenizer()\n\ndef lemma(w):\n    # noun reading first, then verb reading; words not in the dictionary (names) are kept as they are\n    for pos in ('NOUN', 'VERB'):\n        r = getLemma(w, pos, lemmatize_oov=False)\n        if r and r[0] != w: return r[0]\n    return w\n\ndef process_text(text):\n    s = re.sub(r'[^a-zA-Z]', ' ', str(text)).lower()        # 1 remove non-letters, lower-case\n    toks = TOK.tokenize(s)                                  # 2 word tokenisation\n    toks = [t for t in toks if t not in STOP and len(t) > 1]   # 3 remove stop words, stray letters\n    toks = [lemma(t) for t in toks]                         # 4 lemmatise\n    return ' '.join(t for t in toks if t not in STOP)\n\ndf['clean'] = df['Article'].map(process_text)"),
      P("3.1 One article before and after", h2),
      table([["Step", "Output (first words of article 1)"],
             ["Original", ex["raw"][:150] + " ..."],
             ["1. Letters only, lower case", " ".join(ex["letters"].split()[:22]) + " ..."],
             ["2. Tokenised", ", ".join(ex["tokens"][:14]) + " ..."],
             ["3. Stop words removed", ", ".join(ex["no_stop"][:14]) + " ..."],
             ["4. Lemmatised (final)", ", ".join(ex["lemmas"][:14]) + " ..."]], colw=[4.2 * cm, W - 4.2 * cm], left=(0, 1)),
      P("Table 3. The same article after each processing step. In step 4, 'hands' becomes 'hand', 'viewers' 'viewer', 'recorders' 'recorder' and 'living' 'live'; 'systems' and 'moving' drop out because their lemmas (system, move) are in the stop-word list.", cap),
      P(f"The processing took {R['process_seconds']:.0f} seconds for all {n:,} articles. Total words fell from {R['tokens_before']:,} to {R['tokens_after']:,} ({(1 - R['tokens_after'] / R['tokens_before']) * 100:.0f}% fewer), and the number of distinct words from {R['vocab_raw']:,} (letters only, lower case) to {R['vocab_clean']:,}. About half of all running words were removed, most of them stop words."),
      P("3.2 What the cleaned text looks like", h2),
      KeepTogether([fig("figs/top_words.png"), P("Figure 2. The ten most frequent words per category after processing, and article length before and after (cut at 1,500 words).", cap)]),
      P("Each category already shows its own vocabulary: <i>film, award, star</i> in Entertainment; <i>labour, government, election</i> in Politics; <i>bn, company, market, bank</i> in Business; <i>win, game, player, match</i> in Sports; and <i>mobile, phone, technology, use</i> in Technology. "
        "The word <i>say</i> is the most frequent word in four of the five categories, because reporting verbs are common in news. It carries little information, which is exactly the case for TF-IDF weighting later. I did not add it to the stop list, because the brief asks for a standard stop-word step."),
      P("<b>Limits of the lemmatizer.</b> A dictionary lemmatizer works without sentence context, so it makes a few odd choices: 'united' becomes 'unite' (as in 'Leeds United'), and 'tvs' stays as it is. Names that are not in the dictionary (chelsea, athens) are kept unchanged on purpose, because an early version turned 'chelsea' into 'chelse'. These are rare and do not change the results in a visible way.", small)]

# ================================================================================================ 4 encode, transform, split
tf_tr, tf_te = R["shape_tfidf"]
S += [P("4. Encoding the target and transforming the text", h1),
      P("4.1 Target encoding", h2),
      P("The target is a text label, so I mapped it to numbers with a <b>label encoder</b> (the classes are in alphabetical order): " + ", ".join(f"{k} = {v}" for k, v in R["label_map"].items()) + ". There is no order between the categories, so the numbers are only names; none of the four models treats them as a scale."),
      P("4.2 Bag of Words or TF-IDF: a function that lets the user choose", h2),
      codeblock("def vectorize(train_texts, test_texts, method='tfidf'):\n    # method = 'bow' (word counts) or 'tfidf' (term frequency x inverse document frequency)\n    v = CountVectorizer(min_df=2) if method == 'bow' else TfidfVectorizer(min_df=2, sublinear_tf=True)\n    return v.fit_transform(train_texts), v.transform(test_texts), v     # fitted on training texts only\n\nle = LabelEncoder(); y = le.fit_transform(df['Category'])\nX_tr, X_te, y_tr, y_te = train_test_split(df['clean'].values, y, test_size=0.25, random_state=42, stratify=y)"),
      bullets(["<b>Bag of Words</b> counts how many times each word appears in an article. It is simple and fast, and long articles get bigger numbers.",
               "<b>TF-IDF</b> multiplies a word's frequency in the article by how rare it is across all articles, so words found everywhere (say, year, new) get little weight and distinctive words (labour, album, software) get much more. I used a log-scaled term frequency, and each row is normalised to length one.",
               f"Both use <i>min_df=2</i>, which drops words that appear in only one training article (typos and one-off names). The vocabulary is learned from the <b>training texts only</b>, then applied to the test texts, so no information from the test set leaks into the features."]),
      P("4.3 The 75:25 split", h2),
      table([["Set", "Articles", "Feature matrix (BoW and TF-IDF)", "Share of each class"],
             ["Train (75%)", f"{sp['train']:,}", f"{tf_tr[0]:,} x {tf_tr[1]:,}", "same as the full data (stratified)"],
             ["Test (25%)", f"{sp['test']:,}", f"{tf_te[0]:,} x {tf_te[1]:,}", "same as the full data (stratified)"]], colw=[3.2 * cm, 2.6 * cm, 5.8 * cm, W - 11.6 * cm]),
      P(f"Table 4. Shape of the training and test sets after a 75:25 split. The {tf_tr[1]:,} columns are the words that appear in at least two training articles.", cap)]

# ================================================================================================ 5 models
cmn = nbt["report"]
rows = [["Category", "Precision", "Recall", "F1-score", "Support"]] + [[c, f"{cmn[c]['precision']:.3f}", f"{cmn[c]['recall']:.3f}", f"{cmn[c]['f1-score']:.3f}", f"{int(cmn[c]['support'])}"] for c in CL] + \
       [["Accuracy", "", "", f"{cmn['accuracy']:.3f}", f"{int(cmn['macro avg']['support'])}"], ["Macro average", f"{cmn['macro avg']['precision']:.3f}", f"{cmn['macro avg']['recall']:.3f}", f"{cmn['macro avg']['f1-score']:.3f}", ""],
        ["Weighted average", f"{cmn['weighted avg']['precision']:.3f}", f"{cmn['weighted avg']['recall']:.3f}", f"{cmn['weighted avg']['f1-score']:.3f}", ""]]
cmm = nbt["cm"]; cmin = (cmm.sum(1) - np.diag(cmm))
S += [P("5. Model training and evaluation", h1),
      P("5.1 Baseline: Naive Bayes", h2),
      P(f"Multinomial Naive Bayes treats each word as an independent clue for the category and adds up the evidence. It is the usual first model for text because it is fast and works with sparse count data. With TF-IDF features it scored <b>{pc(nbt['accuracy'])}</b> on the test set (macro F1 {nbt['f1']:.3f}); with Bag of Words it scored {pc(nbb['accuracy'])}."),
      table(rows, colw=[4.2 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 2.4 * cm]),
      P("Table 5. Classification report for Naive Bayes with TF-IDF features, test set.", cap),
      P(f"The report shows <b>Sports as the easiest class</b> (recall {cmn['Sports']['recall']:.3f}), because its vocabulary (cup, match, coach, champion) is not shared with other topics. <b>Entertainment has perfect precision but the lowest recall ({cmn['Entertainment']['recall']:.3f})</b>: when the model says Entertainment it is right, but {int(cmin[1])} of the {int(cmn['Entertainment']['support'])} entertainment articles were put in another class, mostly Politics (the confusion matrix is in Figure 4, top left). Politics shows the opposite, with recall {cmn['Politics']['recall']:.3f} and lower precision, since it takes in those articles."),
      P("5.2 Functionalised training and evaluation, and the other three models", h2),
      P("A single function fits any model on the training features, predicts on the test features and returns the metrics, the confusion matrix and the timings, so every model and both vectorisers go through exactly the same steps."),
      codeblock("MODELS = {'Naive Bayes': MultinomialNB(), 'Decision Tree': DecisionTreeClassifier(random_state=42),\n          'Nearest Neighbors': KNeighborsClassifier(n_neighbors=5, metric='cosine', algorithm='brute'),\n          'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=2)}\n\ndef train_evaluate(model, Xa, ya, Xb, yb):\n    model.fit(Xa, ya); pred = model.predict(Xb)\n    return (accuracy_score(yb, pred), confusion_matrix(yb, pred),\n            classification_report(yb, pred, target_names=le.classes_))\n\nfor method in ['bow', 'tfidf']:\n    Xa, Xb, _ = vectorize(X_tr, X_te, method)\n    for name, model in MODELS.items(): print(name, method, train_evaluate(model, Xa, y_tr, Xb, y_te)[0])"),
      P("Nearest Neighbors uses cosine distance, which compares the direction of two articles' word vectors, not their length, and is the standard choice for text. All models use default settings first, so the comparison starts fair; tuning comes in 5.4."),
      P("5.3 Comparison of all models", h2),
      table([["Model", "BoW accuracy", "BoW macro F1", "TF-IDF accuracy", "TF-IDF macro F1", "CV BoW", "CV TF-IDF", "Fit time (TF-IDF)"]] +
            [[m, pc(D[(m, 'bow')]['accuracy']), f"{D[(m, 'bow')]['f1']:.3f}", pc(D[(m, 'tfidf')]['accuracy']), f"{D[(m, 'tfidf')]['f1']:.3f}", f"{CV[(m, 'bow')][0] * 100:.1f}%", f"{CV[(m, 'tfidf')][0] * 100:.1f}%", (f"{D[(m, 'tfidf')]['fit_s'] * 1000:.0f} ms" if D[(m, 'tfidf')]['fit_s'] < 0.1 else f"{D[(m, 'tfidf')]['fit_s']:.2f} s")] for m in M],
            colw=[3.2 * cm, 2.0 * cm, 2.0 * cm, 2.2 * cm, 2.2 * cm, 1.7 * cm, 1.9 * cm, 2.2 * cm], font=7.5),
      P("Table 6. Default models on both feature sets. 'CV' is 5-fold cross-validated accuracy on the training articles only (the test set was not used for it).", cap),
      KeepTogether([fig("figs/compare.png"), P("Figure 3. Test accuracy and macro F1 for each model, with Bag of Words and with TF-IDF.", cap)]),
      KeepTogether([fig("figs/confusion.png", 12.6), P("Figure 4. Confusion matrices of the four models on the test set (TF-IDF features). Rows are the actual category, columns the prediction.", cap)]),
      P("5.4 Tuning the models", h2),
      P("For each model I ran a small grid search with 5-fold cross-validation on the training set (TF-IDF features), then scored the best setting once on the test set."),
      table([["Model", "Settings searched", "Best setting", "CV accuracy", "Test accuracy", "Test macro F1"]] +
            [[m, {"Naive Bayes": "alpha 0.01 to 1", "Decision Tree": "max_depth None/20/50, min_samples_leaf 1/2/5", "Nearest Neighbors": "k = 1 to 15", "Random Forest": "200/400 trees, max_features sqrt/0.1"}[m],
              ", ".join(f"{k} = {v}" for k, v in T[m]['best_params'].items()), f"{T[m]['cv_accuracy'] * 100:.1f}%", pc(T[m]['test_accuracy']), f"{T[m]['f1']:.3f}"] for m in M],
            colw=[3.0 * cm, 4.6 * cm, 3.6 * cm, 2.0 * cm, 2.0 * cm, W - 15.2 * cm], left=(0, 1, 2), font=7.5),
      P("Table 7. Grid search results. Tuning raised Random Forest from 96.2% to 97.0%, Nearest Neighbors from 95.5% to 96.4% and Naive Bayes from 97.3% to 97.7%, and left the Decision Tree at 84.2%.", cap)]

# ---- errors, learning curve, dedup
wp = R["wrong_pairs"]
S += [P("5.5 Where the errors are, how much data is needed, and the duplicate check", h2),
      P(f"<b>Errors.</b> Naive Bayes (TF-IDF) misclassified {R['n_wrong_best']} of {sp['test']} test articles. The commonest mistakes were " + "; ".join(f"{a} read as {b} ({k})" for (a, b), k in wp[:4]) + ". The one misclassified Entertainment article I read in full is a TV programme that reunites Angolan families, and its text is full of war and independence vocabulary, so a word-count model reads it as Politics. Only "
        f"{R['n_all_wrong']} test article was misclassified by all four models."),
      P("The words that push Naive Bayes towards each class make sense: " + "; ".join(f"<b>{c}</b>: {', '.join(R['nb_top_words'][c][:6])}" for c in CL) + "."),
      table([["Training articles", "166 (10%)", "417 (25%)", "834 (50%)", "1,251 (75%)", "1,668 (100%)"], ["Naive Bayes accuracy"] + [pc(LC[f]['Naive Bayes']) for f in LC], ["Random Forest accuracy"] + [pc(LC[f]['Random Forest']) for f in LC]],
            colw=[4.2 * cm] + [(W - 4.2 * cm) / 5] * 5),
      P("Table 8. Test accuracy with TF-IDF features as the training set grows (tuned Naive Bayes alpha, default forest).", cap),
      P("Naive Bayes already reaches 94.4% with only 166 articles and flattens out near 97.5% from about 830 articles. The forest needs more data and is still climbing, which is why the gap shrinks as the training set grows."),
      P(f"<b>Duplicates.</b> {R['dups']} rows repeat an earlier row exactly, so a random split can put the same article in both sets: here <b>{R['dup_leak']} of the {sp['test']} test articles</b> ({R['dup_leak'] / sp['test'] * 100:.1f}%) also appear in the training set. This helps models that memorise (Nearest Neighbors, Random Forest, Decision Tree) more than Naive Bayes. "
        f"I therefore repeated the TF-IDF comparison after dropping duplicate articles ({R['dedup_n']:,} articles, split {R['dedup_split'][0]:,} / {R['dedup_split'][1]}; {R['dedup_leak']} test articles still match a training article after cleaning)."),
      table([["Model", "Accuracy (with duplicates, as in the brief)", "Accuracy (duplicates removed)", "Macro F1 (duplicates removed)"]] +
            [[m, pc(D[(m, 'tfidf')]['accuracy']), pc(DD[m]['accuracy']), f"{DD[m]['f1']:.3f}"] for m in M], colw=[3.8 * cm, 5.2 * cm, 4.2 * cm, W - 13.2 * cm]),
      P("Table 9. Effect of removing duplicate articles before the split (TF-IDF features, default settings).", cap),
      P(f"Without duplicates the ranking of the top three changes: Nearest Neighbors scores {pc(DD['Nearest Neighbors']['accuracy'])}, Naive Bayes {pc(DD['Naive Bayes']['accuracy'])} and Random Forest {pc(DD['Random Forest']['accuracy'])}. Those gaps are about 8 articles out of {R['dedup_split'][1]}, so I do not read it as a reversal, but it is a reason not to claim a big win for any of the three. The Decision Tree is last in both settings."),
      KeepTogether([fig("figs/learning_curve.png", 9.4), P("Figure 5. Accuracy against the number of training articles.", cap)])]

# ================================================================================================ 6 commentary
S += [P("6. Comments on the performance of all models", h1),
      bullets([f"<b>Naive Bayes</b> ({pc(nbt['accuracy'])} TF-IDF, {pc(nbb['accuracy'])} BoW): the strongest and the cheapest. News categories are separated by topic words, and Naive Bayes sums up such word-level evidence well, even with few training articles. Its weak point is that it cannot use word combinations, and in this test it did {abs(nbb['accuracy'] - nbt['accuracy']) * 100:.1f} points better with raw counts than with TF-IDF.",
               f"<b>Random Forest</b> ({pc(D[('Random Forest','tfidf')]['accuracy'])} TF-IDF, {pc(D[('Random Forest','bow')]['accuracy'])} BoW; {pc(T['Random Forest']['test_accuracy'])} tuned): a close second, stable across both feature sets and in cross-validation. Averaging 200 trees removes most of the single tree's variance. It is the slowest to train (about {D[('Random Forest','tfidf')]['fit_s']:.1f} seconds) and its trees are hard to read.",
               f"<b>Nearest Neighbors</b> ({pc(D[('Nearest Neighbors','tfidf')]['accuracy'])} TF-IDF, {pc(D[('Nearest Neighbors','bow')]['accuracy'])} BoW): the most sensitive to the choice of features. With raw counts, frequent but uninformative words such as say and year dominate the direction of each article's vector, and accuracy drops by {(D[('Nearest Neighbors','tfidf')]['accuracy'] - D[('Nearest Neighbors','bow')]['accuracy']) * 100:.1f} points; TF-IDF fixes much of this. It has no training step but must compare each new article with all stored ones.",
               f"<b>Decision Tree</b> ({pc(D[('Decision Tree','tfidf')]['accuracy'])} TF-IDF, {pc(D[('Decision Tree','bow')]['accuracy'])} BoW): clearly the weakest, about 12 to 14 points behind the others. A single tree with over 10,000 sparse features can chase small patterns in the training set and makes each decision from a few words, so it generalises worse; limiting its depth did not help (tuned: {pc(T['Decision Tree']['test_accuracy'])}).",
               "<b>Precision and recall</b> are close for every model here because the classes are balanced and the errors are spread over the categories, so accuracy, macro precision, macro recall and macro F1 tell the same story. The remaining mistakes are mostly articles that sit between two topics (a business story about a film studio, a TV story with political content), which a bag-of-words model cannot always settle."]),
      P("<b>Recommendation.</b> Use TF-IDF or Bag of Words features with Naive Bayes as the production model: it is accurate, trains in milliseconds and can be updated cheaply as new articles arrive. Keep Random Forest as a check and review any article where the two models disagree.")]

# ================================================================================================ 7 questionnaire
sdict = stem_ex
S += [P("7. Questionnaire", h1),
      P("<b>1. How many news articles are present in the dataset?</b>", h2),
      P(f"<b>{n:,}</b> articles in {ncol} columns (Category and Article), with no missing values. {R['dups']} of them are exact duplicates, so {R['dedup_n']:,} are unique."),
      P("<b>2. Most of the news articles are from ___ category.</b>", h2),
      P(f"<b>Sports</b>, with {cnt['Sports']} articles ({share['Sports']:.1f}%). Business is almost the same size ({cnt['Business']}), followed by Politics ({cnt['Politics']}), Technology ({cnt['Technology']}) and Entertainment ({cnt['Entertainment']})."),
      P("<b>3. Only ___ articles belong to the 'Technology' category.</b>", h2),
      P(f"<b>{cnt['Technology']}</b> articles are labelled Technology in the file ({share['Technology']:.1f}%). After removing duplicates, {cnt['Technology'] - 54} unique Technology articles remain."),
      P("<b>4. What are stop words and why should they be removed from the text data?</b>", h2),
      P("Stop words are very common words, such as <i>the, of, and, is, was, in, to</i>, that carry grammar and not topic. They appear in every category, so they do not help separate one category from another. Removing them (a) shrinks the text and the feature matrix "
        f"(here about half of all words were removed in the cleaning, mostly stop words), (b) cuts noise so the models focus on words like <i>election, goal, software</i>, and (c) saves training time and memory. One caution: for tasks where small words matter (sentiment with 'not', or phrase search) removing them can remove meaning."),
      P("<b>5. Explain the difference between stemming and lemmatization.</b>", h2),
      P("<b>Stemming</b> cuts the end off a word with fixed rules and does not check whether the result is a word. <b>Lemmatization</b> looks the word up in a dictionary, uses its part of speech, and returns a real base form (the lemma). Stemming is faster and cruder; lemmatization is slower and cleaner."),
      table([["Word", "Porter stemmer", "Lemmatizer (used here)"]] + [[w, sdict[w], lem_ex[w]] for w in sdict], colw=[4.5 * cm, 4.5 * cm, 4.5 * cm]),
      P("Table 10. The same words with a stemmer and with the lemmatizer used in this report. 'Studi' and 'compani' are not words; 'study' and 'company' are.", cap),
      P("I used lemmatization, as the brief asks, because it keeps readable words, which makes the top-words and feature checks above easier to read.")]
S += [P("<b>6. Which of the techniques, Bag of Words or TF-IDF, is more efficient and why?</b>", h2),
      P(f"<b>In principle TF-IDF is the more efficient representation</b>: it uses the same number of features as Bag of Words but weights each word by how much it tells the categories apart, so frequent, uninformative words (say, year, new) count for little and rare, distinctive ones count for more, and long and short articles are put on the same scale. Bag of Words is simpler and a little cheaper to compute. "
        f"<b>In my results the difference depends on the model</b>: TF-IDF gave Nearest Neighbors {(D[('Nearest Neighbors','tfidf')]['accuracy'] - D[('Nearest Neighbors','bow')]['accuracy']) * 100:.1f} more points, because a distance-based model suffers when frequent, uninformative words dominate the vectors, but Bag of Words was better for Naive Bayes (+{(nbb['accuracy'] - nbt['accuracy']) * 100:.1f}), Random Forest (+{(D[('Random Forest','bow')]['accuracy'] - D[('Random Forest','tfidf')]['accuracy']) * 100:.1f}) and Decision Tree (+{(D[('Decision Tree','bow')]['accuracy'] - D[('Decision Tree','tfidf')]['accuracy']) * 100:.1f}). "
        "Naive Bayes is built on word counts, so counts suit it. In short: TF-IDF is the safer default across models; Bag of Words with Naive Bayes was the best single combination on this test set, but the gap to the others is within the margin of error."),
      P("<b>7. What is the shape of the train and test sets after a 75:25 split?</b>", h2),
      P(f"Of the {n:,} articles, <b>{sp['train']:,} (75%) are used for training and {sp['test']} (25%) for testing</b>. After vectorising, the training matrix is <b>({tf_tr[0]:,}, {tf_tr[1]:,})</b> and the test matrix <b>({tf_te[0]:,}, {tf_te[1]:,})</b>, where {tf_tr[1]:,} is the number of distinct words that appear in at least two training articles. The label vectors have shapes ({sp['train']:,},) and ({sp['test']},). "
        f"(If the duplicates are dropped first, the split is {R['dedup_split'][0]:,} and {R['dedup_split'][1]}.)"),
      P("<b>8. Which of the Random Forest, Nearest Neighbors, and Naive Bayes models is the best for this problem?</b>", h2),
      P(f"<b>Naive Bayes.</b> It had the highest test accuracy on both feature sets ({pc(nbt['accuracy'])} with TF-IDF, {pc(nbb['accuracy'])} with Bag of Words, against {pc(D[('Random Forest','tfidf')]['accuracy'])} / {pc(D[('Random Forest','bow')]['accuracy'])} for Random Forest and {pc(D[('Nearest Neighbors','tfidf')]['accuracy'])} / {pc(D[('Nearest Neighbors','bow')]['accuracy'])} for Nearest Neighbors), the best cross-validated score with Bag of Words, and the best tuned score ({pc(T['Naive Bayes']['test_accuracy'])}). It is also the fastest and needs the least data. "
        f"Caveat: the three are within a couple of points, and on a split with duplicates removed Nearest Neighbors came out 1.5 points ahead, so the safe statement is that Naive Bayes is the best choice and the cheapest, not that it is far better."),
      P("<b>9. \"Both precision and recall are equally important for this problem.\" True or False?</b>", h2),
      P("<b>False</b> as a general rule: precision and recall answer different questions (precision: of the articles labelled X, how many really are X? recall: of the real X articles, how many did we find?), and which matters more depends on the cost of each mistake. "
        "For FlipItNews, a wrongly filed article is a mistake of about equal cost whichever way it goes, the classes are balanced, and the two scores are close for every model, so here a balanced measure such as macro F1 (which combines both) is a sensible choice. That is a feature of this problem, not a rule that the two are always equally important."),
      P("8. Limits and reproducibility", h1),
      bullets([f"<b>Small test set.</b> {sp['test']} articles means one article is {100 / sp['test']:.2f} points, so differences below about 1.5 points should not be over-read.",
               "<b>One dataset, one source style.</b> The articles are from a single news collection and the text was already lower-cased and cleaned. Other sources, other years, and categories with more overlap would score lower.",
               "<b>Substituted word lists.</b> I used scikit-learn's English stop-word list and the lemminflect dictionary because NLTK's corpora could not be downloaded in my environment. Results with NLTK's own list and WordNet lemmatizer may differ by a small amount.",
               "<b>Duplicates.</b> The main numbers keep the duplicates, as the brief's steps do, and Table 9 shows the effect of removing them.",
               "<b>Next steps.</b> Add word pairs (n-grams), try a linear model (logistic regression or a linear SVM) and sentence embeddings, and add a rule to send low-confidence articles for human review."]),
      P("<b>Reproducibility.</b> Python 3, pandas, scikit-learn, NLTK, lemminflect, matplotlib, seaborn and reportlab. Seed 42 for the split and the forest. The code in the accompanying repository runs in this order: flip_nlp.py, then build_pdf.py.", small)]

doc.build(S); print("built", OUT)
