import pickle
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Image, Table,
                                TableStyle, KeepTogether, ListFlowable, ListItem, PageBreak)
from PIL import Image as PILImage

OUT = "AdEase_TimeSeries_RujuwalGarg.pdf"
R = pickle.load(open("prep_results.pkl", "rb"))
ST = pickle.load(open("stationarity_results.pkl", "rb"))
FC = pickle.load(open("forecast_results.pkl", "rb"))
CE = pickle.load(open("campaign_effect.pkl", "rb"))
YC = pickle.load(open("yearly_check.pkl", "rb"))
RES, SC = FC["results"], FC["scores"]
tot = pd.read_pickle("lang_total.pkl")
LANGS = ["English", "Japanese", "German", "French", "Chinese", "Russian", "Spanish", "Media / other"]
MODELS = ["Seasonal naive", "ARIMA", "SARIMA", "SARIMAX", "Prophet"]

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
code = ParagraphStyle("code", parent=body, fontName="Courier", fontSize=7.4, leading=9.4, backColor=colors.HexColor("#f3f5f8"), borderPadding=4, spaceBefore=3, spaceAfter=8, leftIndent=4)


def P(t, s=body): return Paragraph(t, s)
def bullets(items, s=body):
    return ListFlowable([ListItem(Paragraph(i, s), leftIndent=12) for i in items], bulletType="bullet", bulletFontSize=6, leftIndent=12, bulletOffsetY=-1)
def fig(path, w_cm=16.6):
    im = PILImage.open(path); w, h = im.size
    return Image(path, width=w_cm * cm, height=w_cm * cm * h / w)
def pct(x, d=1): return f"{x * 100:.{d}f}%"
def n0(x): return f"{int(round(x)):,}"
def codeblock(txt): return Paragraph(txt.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace(" ", "&nbsp;").replace("\n", "<br/>"), code)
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
    canvas.drawString(1.8 * cm, 1.1 * cm, "AdEase | Wikipedia page-view forecasting")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"Page {doc.page}")
    canvas.setStrokeColor(colors.HexColor("#d5dbe5")); canvas.line(1.8 * cm, 1.5 * cm, A4[0] - 1.8 * cm, 1.5 * cm); canvas.restoreState()


doc = BaseDocTemplate(OUT, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.9 * cm,
                      title="AdEase: Wikipedia page-view time series forecasting", author="Rujuwal Garg")
doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)], onPage=footer)])
W = doc.width

# ------------------------------------------------------------------------------------------------ numbers
nP, nD = R["shape"][0], R["n_days"]
mean_m = SC.groupby(["Series", "Model"]).MAPE.mean().unstack()[MODELS]
last_m = SC[SC.Fold == 3].set_index(["Series", "Model"]).MAPE.unstack()[MODELS]
last_r = SC[SC.Fold == 3].set_index(["Series", "Model"]).RMSE.unstack()[MODELS]
best_model = {l: mean_m.loc[l].idxmin() for l in LANGS}
lang_share_pages = R["pages_by_lang"] / nP * 100
fmt = lambda v: "n/a" if pd.isna(v) else f"{v:.1f}"
orders = {l: RES[l]["folds"][-1]["orders"] for l in LANGS}
def ordstr(o):
    if o is None: return "-"
    if isinstance(o[0], str): return o[0].replace("cps=", "changepoint prior ")
    base = f"({o[0][0]},{o[0][1]},{o[0][2]})"
    return base if o[1] is None else base + f"({o[1][0]},{o[1][1]},{o[1][2]},{o[1][3]})"

S = []
# ================================================================================================ 1 summary
S += [P("Business Case: AdEase - Time Series Forecasting", title),
      P("Forecasting daily Wikipedia page views for ad-placement planning, by language | Rujuwal Garg", subtitle),
      P("1. Executive summary", h1),
      P(f"The data are daily views for {nP:,} Wikipedia pages over {nD} days (1 July 2015 to 31 December 2016). Each page name carries its language, access type (desktop, mobile-web, all-access) and agent (user or spider), "
        "so the pages can be grouped into seven languages plus a bucket of non-language sites (Wikimedia Commons and MediaWiki). A second file flags 54 days on which an ad campaign or event ran on the English site."),
      bullets([
          f"<b>Structure.</b> English is {lang_share_pages['English']:.0f}% of pages but {R['lang_share']['English']:.0f}% of all views; the top 10 pages alone carry {R['top10_share']:.0f}% of traffic. "
          "Every language grew over the 18 months, and every language has a weekly cycle, but the shape of the cycle differs (Spanish is 20% below its weekly average on Saturdays; Japanese and Chinese peak on Sunday).",
          f"<b>Missing values.</b> {R['null_pct']:.1f}% of cells are empty ({R['pages_with_null']:,} pages). Most are pages that did not yet have traffic when the data start (median {R['lead_median_days']:.0f} leading empty days), and these pages are small "
          f"(median mean views {R['mean_views_missing']:.0f} against {R['mean_views_complete']:.0f} for complete pages).",
          "<b>Stationarity.</b> Six of the eight series are clearly non-stationary in levels (trend), Russian and Spanish are borderline, and all eight become stationary after one ordinary difference of the log series (d = 1). Weekly seasonality (period 7) is strong, so the seasonal models use D = 1 with s = 7.",
          f"<b>Models.</b> For each language I fitted ARIMA, SARIMA (grid search on AIC), Prophet and a seasonal-naive baseline, and for English also SARIMAX with the campaign flag. All models work on log views. "
          f"Accuracy is measured with MAPE on three rolling 30-day test windows. Best mean MAPE: English {mean_m.loc['English','SARIMAX']:.1f}% (SARIMAX), Chinese {mean_m.loc['Chinese','Prophet']:.1f}%, Japanese {mean_m.loc['Japanese','SARIMA']:.1f}%, German {mean_m.loc['German','SARIMA']:.1f}%.",
          f"<b>Campaign.</b> The campaign flag lifts English views by about {pct(CE['model_uplift'], 0)} on flagged days in the SARIMAX model (95% interval {pct(CE['model_lo'], 0)} to {pct(CE['model_hi'], 0)}) and cuts English holdout error from {last_m.loc['English','SARIMA']:.1f}% to {last_m.loc['English','SARIMAX']:.1f}%.",
          f"<b>Limits.</b> Spanish ({mean_m.loc['Spanish','SARIMA']:.0f}%) and Media/other ({mean_m.loc['Media / other','ARIMA']:.0f}%) are the hardest series; Russian is disturbed by a one-month traffic surge in summer 2016. "
          "The brief mentions previous batches reaching 4 to 8% MAPE, and the best model reaches that range for 5 of 8 series (English, Chinese, Japanese, German, French)."]),
      Spacer(1, 4)]
rows = [["Series", "Share of views", "Best model (mean MAPE)", "Mean MAPE", "Dec 2016 holdout MAPE", "Residuals white? (Ljung-Box lag 14)"]]
for l in LANGS:
    b = best_model[l]
    rows.append([l, f"{R['lang_share'][l]:.1f}%", b, f"{mean_m.loc[l, b]:.1f}%", f"{last_m.loc[l, b]:.1f}%", "yes" if RES[l]["ljung_p"] > 0.05 else f"no (p = {RES[l]['ljung_p']:.3f})"])
S += [table(rows, colw=[2.7 * cm, 2.3 * cm, 3.6 * cm, 2.2 * cm, 3.0 * cm, 3.6 * cm], font=8),
      P("Table 1. Best model for each series, chosen by mean MAPE over three 30-day test windows. Differences of about 0.5 points between the best two models (Chinese, French) are within noise. Ljung-Box applies to the SARIMA(X) residuals of the last fold.", cap)]

# ================================================================================================ 2 problem
S += [P("2. Problem statement and approach", h1),
      P("AdEase helps clients place ads on web pages. To decide where to buy impressions, it needs to know how many views each page will receive in the coming weeks, and whether a campaign changes that. "
        "The task is to forecast the next 30 days of views for each page group, language by language, with and without an exogenous campaign signal, and to build a pipeline that can run on many series."),
      P("<b>Approach in six steps</b>"),
      bullets([
          "Import the file, check shape, types and duplicates, and parse each page name into title, language, access type and agent.",
          "Profile missing values, then explore the series by language (levels, weekly pattern, growth, spikes, campaign days).",
          "Test stationarity with ADF and KPSS, decompose each series, and read ACF and PACF to choose model orders.",
          "Fit ARIMA, SARIMA and SARIMAX by grid search on AIC, and Prophet with a small tuning grid, using a rolling 30-day test design.",
          "Compare models and languages, check residuals, and produce a 30-day forward forecast with 95% intervals.",
          "Wrap the model fitting and scoring into one function that runs for any series, so that adding a series needs no new code."]),
      P("<b>Design choices that shape every number below.</b> (1) The unit of analysis is the language-level daily total, because forecasting 145,063 noisy pages one by one is neither needed for the ask nor stable (most pages have tens of views a day). "
        "(2) All models are fitted on log(views): this makes the trend and weekly swing proportional, stabilises the variance, and in a quick test on English cut the December holdout MAPE of SARIMAX from 5.6% to 4.0%. "
        "(3) Evaluation uses three 30-day windows (training to day 460, 490 and 520), so one lucky or unlucky month cannot decide the ranking. The last window (2 to 31 December 2016) is the final holdout shown in the plots."),
      ]

# ================================================================================================ 3 data
S += [P("3. Data import and structure", h1),
      P(f"The file has {nP:,} rows (one per page) and {R['shape'][1]} columns: the page name and {nD} daily columns. The date columns are stored as float64 because of the missing values; the table takes about {R['mem_mb']:.0f} MB in memory. "
        f"There are no duplicate pages. A page name has the form <i>TITLE_language.wikipedia.org_access-type_agent</i>. Titles can contain underscores ({R['title_with_underscore']:,} of them do), so the name is split from the right with three splits, which parsed all {R['parse_ok']:,} names."),
      P(f"Two domains have no language: commons.wikimedia.org ({R['non_wikipedia_domains']['commons.wikimedia.org']:,} pages) and www.mediawiki.org ({R['non_wikipedia_domains']['www.mediawiki.org']:,} pages). "
        "They are kept together as \"Media / other\" instead of being dropped or forced into a language. Access type has three values (all-access, desktop, mobile-web) and agent has two (all-agents, spider). "
        "Spider rows exist only for the all-access type. The all-access, desktop and mobile-web rows of a title overlap (all-access appears to be desktop plus mobile-web, since its share of views is about 50% and the other two add to about 50%), so summing every row counts a real view up to twice. "
        "I keep all rows, as the brief groups by language only. This makes absolute levels about twice the true number of views, but it does not change the weekly pattern, the growth rates or any MAPE, because the three types move together.")]
rows = [["Language", "Pages", "Share of pages", "Share of views", "Mean daily views per page", "Pages with a null", "Spider share of views"]]
for l in LANGS:
    rows.append([l, n0(R["pages_by_lang"][l]), f"{lang_share_pages[l]:.1f}%", f"{R['lang_share'][l]:.1f}%", n0(R["lang_avg_page_mean"][l]), f"{R['null_by_lang'].loc[l, 'pct']:.1f}%", f"{R['views_lang_agent'].loc[l, 'spider']:.1f}%"])
S += [table(rows, colw=[2.7 * cm, 1.9 * cm, 2.2 * cm, 2.3 * cm, 3.3 * cm, 2.4 * cm, 2.6 * cm], font=8),
      P("Table 2. Page counts and traffic by language.", cap)]
S += [KeepTogether([fig("figs/lang_overview.png", 16.2), P("Figure 1. Pages, share of views and average views per page by language; page counts by access type and agent.", cap)])]
S += [P(f"Traffic is very concentrated. The top 10 pages hold {R['top10_share']:.1f}% of all views, and the top 1% of pages hold {R['top1pct_share']:.1f}%. The English Main Page alone has {R['top_pages'].iloc[0] / 1e9:.1f} billion views. "
        f"The median page averages {R['median_page_mean']:.0f} views a day while the mean is {R['mean_page_mean']:.0f}, a sign of a long right tail. Views on the all-access, desktop and mobile-web rows are {R['views_by_access']['all-access']:.0f}%, {R['views_by_access']['desktop']:.0f}% and {R['views_by_access']['mobile-web']:.0f}%; "
        f"spiders account for only {R['views_by_agent']['spider']:.1f}% of views, but {R['views_lang_agent'].loc['Media / other', 'spider']:.1f}% in the Media / other group.")]

# ================================================================================================ 4 nulls
npat = R["null_pattern"]
S += [P("4. Missing values: how many, where, and why", h1),
      P(f"<b>Extent.</b> {n0(R['null_cells'])} of the {n0(nP * nD)} cells are empty ({R['null_pct']:.2f}%), spread over {n0(R['pages_with_null'])} pages ({R['pages_with_null'] / nP * 100:.1f}% of pages). Another {R['zero_pct']:.2f}% of cells are explicit zeros, so empty and zero are different things in this file.")]
rows = [["Pattern of missing values", "Pages", "Reading"],
        ["No missing value", n0(npat["No missing"]), "Complete series"],
        ["Gaps inside the series", n0(npat["Gaps inside the series"]), "Page exists but some days have no record"],
        ["Leading only (page starts late)", n0(npat["Leading only (page starts late)"]), f"Page has no data at the start; median {R['lead_median_days']:.0f} empty days"],
        ["All missing", n0(npat["All missing"]), "No views recorded in the whole period"],
        ["Leading and trailing", n0(npat["Leading and trailing"]), "Starts late and stops early"],
        ["Trailing only (page stops)", n0(npat["Trailing only (page stops)"]), "Data end before 31 Dec 2016"]]
S += [table(rows, colw=[5.2 * cm, 2.2 * cm, 9.6 * cm], left=(0, 2)), P("Table 3. Missing-value patterns by page.", cap),
      KeepTogether([fig("figs/nulls.png", 16.2), P("Figure 2. Missing values by language and by day. The share of pages with no value falls steadily from 14.3% on 1 July 2015 to 2.4% on 31 December 2016.", cap)]),
      P("<b>Why they are missing.</b> The file does not document the cause, so this is an inference from the pattern, not a stated fact. Three things point the same way. "
        f"(1) The empty share of pages falls almost in a straight line from 14.3% to 2.4% over the period, as expected if pages join the tracked set over time (new articles, or pages that crossed a traffic threshold). "
        f"(2) Pages with a null are small: their mean views are {R['mean_views_missing']:.0f} against {R['mean_views_complete']:.0f} for complete pages, so low-traffic pages may simply have no record on days with very few visits. "
        f"(3) The Media / other group, with many small Commons and MediaWiki pages, has {R['null_by_lang'].loc['Media / other', 'pct']:.0f}% of pages with a null, against 9 to 13% for Spanish, Japanese, French, Russian and German."),
      P("<b>How they are treated.</b> For the language totals I sum the pages and let an empty cell count as zero. A page that did not exist yet, or had no visits, contributed no views, so zero is the right contribution; "
        "interpolating would invent traffic that nobody generated. Because the empty cells belong to small pages, the effect on the totals is minor. "
        "For page-level forecasting the rule would be: trim leading empties, fill short inner gaps (up to 7 days) by linear interpolation, and give all-empty pages the language average as a cold-start forecast.")]

# ================================================================================================ 5 EDA
S += [P("5. Exploratory analysis", h1),
      P("The seven languages and the Media group are plotted as daily sums. English dominates, so the second panel of Figure 3 rescales every series to its first-30-day average.")]
S += [KeepTogether([fig("figs/lang_series.png", 16.2), P("Figure 3. Daily page views by language (top) and growth relative to the first 30 days (bottom).", cap)])]
S += [P(f"<b>Growth.</b> Comparing the last 60 days with the first 60, views rose {R['lang_growth']['Chinese']:.0f}% (Chinese), {R['lang_growth']['French']:.0f}% (French), {R['lang_growth']['Russian']:.0f}% (Russian), "
        f"{R['lang_growth']['English']:.0f}% (English), {R['lang_growth']['Media / other']:.0f}% (Media / other), {R['lang_growth']['Japanese']:.0f}% (Japanese), {R['lang_growth']['German']:.0f}% (German) and {R['lang_growth']['Spanish']:.0f}% (Spanish). "
        "There is a visible step-up in early January 2016 across most languages."),
      P(f"<b>The summer 2016 surge.</b> From about 20 July to 16 August 2016, English views jump to roughly {CE['en_plateau_ratio']:.1f} times their June level and Russian views to {CE['russian_ratio']:.1f} times. "
        "Because it hits two unrelated languages in the same weeks, it looks like a traffic anomaly or a bulk effect on a few very large pages rather than organic growth. The English campaign flag covers part of this window (see Section 6), but Russian has no flag, which is one reason Russian is hard to forecast.")]
S += [KeepTogether([fig("figs/patterns.png", 16.2), P("Figure 4. Weekday pattern by language (average of each weekday = 1), spider share of views and mix of access types.", cap)])]
S += [P("<b>Weekday pattern.</b> English and German peak on Monday and are lowest on Friday (English) or Saturday (German), which fits office and school use. Japanese and Chinese peak on Sunday. Spanish has the strongest cycle: "
        "about 1.12 on Tuesday and Wednesday against 0.80 on Saturday, a drop of roughly 30% from the weekday level. "
        "<b>Spikes.</b> The biggest English spike after the summer surge is 9 November 2016 (49% above the surrounding level), the day after the US election; Spanish and Chinese also peak that day. Japanese peaks on 11 January 2016, and French on 21 to 24 April 2016."),
      P("<b>Spiders and access type.</b> Spider traffic is small everywhere (about 1 to 3%) except in the Media / other group (5.5%). About half of views come from the all-access rows, the rest being split between desktop and mobile-web. Mobile-web is highest for Japanese (30%), Spanish and German (27%), and desktop is highest for Media / other (38%) and for Russian, Chinese and English (about 30%).")]

# ================================================================================================ 6 exog
S += [P("6. The English campaign flag", h1),
      P(f"The exogenous file has {CE['n_flag']} flagged days out of {nD} (value 1). They are not spread evenly: 1 day in July 2015, 4 in January and February 2016, 12 in July, 24 in August, 6 in September and 7 in November and December 2016. "
        "Most flagged days sit in the summer 2016 surge, and a few sit on short spikes (11 and 12 January, 29 February and 9 November 2016).")]
S += [KeepTogether([fig("figs/english_exog.png", 15.0), P("Figure 5. English daily views with flagged days marked. Right: distribution of the average daily views per page on a log10 scale.", cap)])]
S += [P(f"<b>Size of the effect.</b> Comparing each flagged day with unflagged days of the same weekday within 10 days either side ({CE['n_compared']} flagged days have such a comparison) gives a median uplift of {pct(CE['median_uplift'], 0)} "
        f"(middle half of the days: {pct(CE['q25'], 0)} to {pct(CE['q75'], 0)}). The SARIMAX model, which also accounts for trend, weekday pattern and autocorrelation, estimates a coefficient of {CE['coef']:.3f} on the log scale, "
        f"that is {pct(CE['model_uplift'], 1)} higher views on flagged days (95% interval {pct(CE['model_lo'], 1)} to {pct(CE['model_hi'], 1)}). "
        "Two caveats: the flagged days come in a few clusters, so the effective number of independent campaigns is small, and several flagged days coincide with news-driven spikes, so the coefficient mixes the campaign effect with whatever else happened on those days. "
        "It is best read as \"flagged days are about 20% busier\" and not as a clean causal lift.")]

# ================================================================================================ 7 stationarity
S += [P("7. Stationarity", h1),
      P("The data are pivoted so that each language is a daily series indexed by date. A series is treated as stationary when the Augmented Dickey-Fuller test rejects a unit root (p &lt; 0.05) <i>and</i> the KPSS test does not reject stationarity (p &gt; 0.05). "
        "Using both tests guards against either one being fooled by trend or by a near-unit-root. (statsmodels reports KPSS p-values only between 0.01 and 0.10, so 0.01 means \"at most 0.01\" and 0.10 means \"at least 0.10\".)")]
tr = ST["en_transforms"]
rows = [["English transformation", "Observations", "ADF statistic", "ADF p-value", "KPSS p-value", "Verdict"]]
for _, r in tr.iterrows():
    rows.append([r["Transformation"], int(r["n"]), f"{r['ADF statistic']:.2f}", ("< 0.001" if r["ADF p"] < 0.001 else f"{r['ADF p']:.3f}"), f"{r['KPSS p']:.2f}", r["Verdict"]])
S += [table(rows, colw=[5.2 * cm, 2.5 * cm, 2.2 * cm, 2.3 * cm, 2.2 * cm, 2.6 * cm], font=8), P("Table 4. Stationarity tests on English views under different transformations.", cap),
      KeepTogether([fig("figs/transforms_en.png", 16.2), P("Figure 6. English views (log) before and after differencing and seasonal differencing.", cap)])]
at = ST["all_tests"]
rows = [["Series", "ADF p (log level)", "KPSS p (log level)", "Level verdict", "ADF p (d = 1)", "KPSS p (d = 1)", "d = 1 verdict"]]
for _, r in at.iterrows():
    rows.append([r["Series"], f"{r['ADF p (level)']:.3f}", f"{r['KPSS p (level)']:.3f}", r["V (level)"], ("< 0.001" if r["ADF p (d1)"] < 0.001 else f"{r['ADF p (d1)']:.3f}"), f"{r['KPSS p (d1)']:.3f}", r["V (d1)"]])
S += [table(rows, colw=[2.6 * cm, 2.3 * cm, 2.4 * cm, 2.6 * cm, 2.3 * cm, 2.3 * cm, 2.5 * cm], font=7.8), P("Table 5. Stationarity tests for all eight series on the log scale.", cap),
      P("<b>Reading the tests.</b> English, Japanese, German, French, Chinese and Media / other are non-stationary in levels (KPSS rejects, ADF does not) and become stationary after one difference of the log series. "
        "Russian has ADF and KPSS disagreeing (the usual signature of a series with a long, slowly moving level plus a large temporary shock, here the August 2016 surge). Spanish passes at levels by the 5% rule, but with a borderline KPSS value (0.087). "
        "Because the trend strength is high in every series (Section 8) and one rule is easier to defend and automate than eight, I set d = 1 for all series. After d = 1 every series passes both tests; German's KPSS p-value of 0.055 is the weakest case. "
        "Adding a lag-7 seasonal difference (D = 1) also yields stationarity for every series, which supports the weekly seasonal terms in SARIMA.")]

# ================================================================================================ 8 decomposition
sg = ST["strength"].set_index("Series")
S += [P("8. Decomposition", h1),
      P("Each series is split into trend, weekly seasonal and residual with STL (period 7, robust to outliers). For English the seasonal part is small next to the trend, and the residual holds the spikes. "
        "Trend strength and seasonal strength follow the usual definition, 1 minus the ratio of the residual variance to the variance of (residual + component), so values near 1 mean the component dominates.")]
S += [KeepTogether([fig("figs/decomp_en.png", 15.2), P("Figure 7. STL decomposition of English log views: observed, trend, weekly seasonal and residual.", cap)])]
rows = [["Series", "Trend strength", "Weekly seasonal strength", "Weekly swing, peak vs trough", "Residual SD (log)"]]
for l in LANGS:
    rows.append([l, f"{sg.loc[l, 'Trend strength']:.2f}", f"{sg.loc[l, 'Weekly seasonality strength']:.2f}", f"{sg.loc[l, 'Weekly swing (peak vs trough, %)']:.1f}%", f"{sg.loc[l, 'Residual SD (log)']:.3f}"])
S += [KeepTogether([table(rows, colw=[3.0 * cm, 2.8 * cm, 3.8 * cm, 4.0 * cm, 3.0 * cm], font=8), P("Table 6. Trend and seasonal strength from the STL decomposition.", cap)]),
      KeepTogether([fig("figs/decomp_trends.png", 16.2), P("Figure 8. STL trend of each series, indexed to its first value.", cap)]),
      P("<b>Findings.</b> Trend strength is between 0.76 and 0.90 for every series, which confirms the need for differencing. Weekly seasonality is strongest in Spanish (0.80, a 40% peak-to-trough swing), moderate in German, Chinese, Japanese and English (0.29 to 0.49), and weakest in Russian (0.15), whose weekly cycle is swamped by the summer surge. "
        "An additive and a multiplicative decomposition of English give nearly the same residual spread relative to level (5.1% against 4.4%), and the log transformation makes the additive model on logs a multiplicative model on views, so I model logs throughout. "
        f"The weekday index for English (Monday {ST['en_season_idx']['Monday']:.2f}, Friday {ST['en_season_idx']['Friday']:.2f}) matches the pattern in Figure 4.")]

# ================================================================================================ 9 ACF PACF
sl = ST["sig_lags"]
S += [P("9. ACF and PACF", h1),
      P("The autocorrelation (ACF) and partial autocorrelation (PACF) functions are computed on the differenced log series (d = 1). Significant lags at 7, 14 and 21 reveal the weekly cycle; significant low lags (1, 2) indicate the short-memory ARMA terms.")]
S += [KeepTogether([fig("figs/acf_pacf_en.png", 15.4), P("Figure 9. English: ACF and PACF of the differenced log series, 35 lags.", cap)])]
rows = [["Series", "Significant ACF lags (first 14)", "Significant PACF lags (first 14)"]]
for _, r in sl.iterrows(): rows.append([r["Series"], r["ACF significant lags"], r["PACF significant lags"]])
S += [table(rows, colw=[3.0 * cm, 6.8 * cm, 7.2 * cm], left=(0, 1, 2), font=8), P("Table 7. Lags outside the 95% band for every series.", cap),
      P("<b>How this informed the grids.</b> Every series has a significant lag 7 in the ACF or PACF, so a seasonal period of 7 is right everywhere. English shows a short ACF (lags 1 and 7) and a PACF that tails off with spikes at 1, 7, 12 and 14, "
        "which points to a low-order MA term plus a seasonal MA at lag 7. Other series show more significant lags, but at most 2 or 3 of them at the low end, so I limited the search to p up to 3 and q up to 2 for ARIMA, and p and q up to 2 with a small set of seasonal orders for SARIMA. "
        "The grid then decides between the candidates by AIC, which is a fairer judge than my reading of a noisy correlogram.")]

# ================================================================================================ 10 models
S += [P("10. Models and grid search", h1),
      bullets([
          "<b>Seasonal naive</b> (baseline): the forecast for each day is the value seven days earlier. Any model that cannot beat this is not worth its complexity.",
          "<b>ARIMA</b>: d = 1, grid p in {0, 1, 2, 3} by q in {0, 1, 2} (12 fits), best by AIC. It has no seasonal terms, so it can capture the weekly pattern only through high AR lags.",
          "<b>SARIMA</b>: d = 1, D = 1, s = 7, p and q in {0, 1, 2} with seasonal (P, Q) in {(0,1), (1,1), (1,0)} (27 fits), best by AIC.",
          "<b>SARIMAX</b> (English only): the same grid with the campaign flag as an exogenous regressor, so the model is a regression with SARIMA errors. For the future 30 days I assume no campaign (flag = 0).",
          "<b>Prophet</b>: weekly seasonality, no yearly seasonality (only 18 months of history), a linear trend, and the campaign flag as an extra regressor for English. The changepoint prior scale is tuned over {0.01, 0.05, 0.2, 0.5} on the last 30 days of each training window."]),
      P("<b>Evaluation.</b> Three training windows end at day 460, 490 and 520 and each is followed by 30 test days. Every model is refitted from scratch in each window, with the grid re-run, so there is no leakage from the test period. "
        "The last window (2 to 31 December 2016) is the final holdout. MAPE is reported as the main score because it is what the brief cites; RMSE (in views per day) is given for the final holdout.")]
rows = [["Series", "ARIMA order", "SARIMA order (p,d,q)(P,D,Q,s)", "SARIMAX order", "Prophet setting"]]
for l in LANGS:
    o = orders[l]
    rows.append([l, ordstr(o["ARIMA"]), ordstr(o["SARIMA"]), ordstr(o.get("SARIMAX")), ordstr(o["Prophet"])])
S += [table(rows, colw=[2.6 * cm, 2.6 * cm, 4.8 * cm, 4.0 * cm, 3.0 * cm], font=7.8), P("Table 8. Orders chosen by AIC in the final window (training to 1 December 2016).", cap),
      P("The chosen orders are stable across windows: English kept SARIMA (1,1,1)(0,1,1,7) in all three, Japanese kept (1,1,1)(1,1,1,7), and Spanish kept (1,1,2)(1,1,1,7). This stability matters for Section 13, because it means an order found once can be reused or warm-started for new data.")]

# ================================================================================================ 11 results
S += [P("11. Forecast accuracy", h1)]
rows = [["Series"] + MODELS + ["Best"]]
for l in LANGS:
    b = best_model[l]
    rows.append([l] + [f"<b>{fmt(mean_m.loc[l, m])}</b>" if m == b else fmt(mean_m.loc[l, m]) for m in MODELS] + [b])
cellc = ParagraphStyle("cellc", parent=cell, alignment=1)
tbl = []
for ri, r in enumerate(rows):
    tbl.append(r if ri == 0 else [Paragraph(str(c), cellc) if "<b>" in str(c) else c for c in r])
S += [table(tbl, colw=[2.7 * cm, 2.3 * cm, 2.0 * cm, 2.0 * cm, 2.2 * cm, 2.0 * cm, 3.0 * cm], font=8), P("Table 9. Mean MAPE (%) over the three 30-day test windows. Best model per series in bold.", cap),
      KeepTogether([fig("figs/mape_heatmap.png", 11.5), P("Figure 10. The same scores as a heatmap. SARIMAX exists only for English.", cap)])]
rows = [["Series"] + MODELS + ["Best model RMSE (views/day)"]]
for l in LANGS:
    b = best_model[l]
    rows.append([l] + [fmt(last_m.loc[l, m]) for m in MODELS] + [n0(last_r.loc[l, b])])
S += [KeepTogether([table(rows, colw=[2.7 * cm, 2.2 * cm, 1.9 * cm, 1.9 * cm, 2.1 * cm, 1.9 * cm, 4.3 * cm], font=8), P("Table 10. MAPE (%) on the final holdout, 2 to 31 December 2016, and RMSE of the model that was best on average.", cap)]),
      KeepTogether([fig("figs/holdout_english.png", 16.4), P("Figure 11. English: the five models against actual views in the December 2016 holdout.", cap)]),
      P(f"<b>English.</b> SARIMAX is the best model on average ({mean_m.loc['English','SARIMAX']:.1f}%) and on the final window ({last_m.loc['English','SARIMAX']:.1f}%), against {last_m.loc['English','Seasonal naive']:.1f}% for the seasonal naive and {last_m.loc['English','SARIMA']:.1f}% for SARIMA without the flag. "
        "The campaign flag is on 27 to 29 December, and the models that know it (SARIMAX and Prophet) catch the late-December rise (overshooting it slightly) while SARIMA and ARIMA miss it. "
        "Without the exogenous information, English SARIMA is no better than the naive baseline on average (7.9% against 7.3%), which shows how much of English error comes from campaign days."),
      KeepTogether([fig("figs/holdout_all.png", 16.6), P("Figure 12. All series: actual views against SARIMAX or SARIMA and Prophet in the December 2016 holdout.", cap)])]

# ================================================================================================ 12 reading results
S += [P("12. Reading the results by language", h1),
      bullets([
          f"<b>Chinese, Japanese, German (5.3 to 5.9%).</b> Clean trend and weekly pattern: SARIMA beats the naive baseline by 1.4 to 2.2 points for Japanese and German. Chinese is nearly tied between SARIMA ({mean_m.loc['Chinese','SARIMA']:.1f}%) and Prophet ({mean_m.loc['Chinese','Prophet']:.1f}%). "
          "Japanese ends December with a late rise (31 December) that no model predicted.",
          f"<b>French ({mean_m.loc['French','Prophet']:.1f}% Prophet, {mean_m.loc['French','SARIMA']:.1f}% SARIMA).</b> The April 2016 spike (peak on 24 April) lies in every training window, and the residuals of the SARIMA fit are not white (Ljung-Box p = {RES['French']['ljung_p']:.3f}), so the intervals are slightly too optimistic.",
          f"<b>Russian ({mean_m.loc['Russian','ARIMA']:.1f}% ARIMA).</b> The 3.3x surge in July and August 2016 lies inside all three training windows and distorts the fitted level and variance, and Prophet reacts differently in each window (mean {mean_m.loc['Russian','Prophet']:.0f}%, but {last_m.loc['Russian','Prophet']:.1f}% in the final window), so no model is trusted here. "
          "Prophet's 3.8% in the last window should be seen as luck, not skill.",
          f"<b>Spanish ({mean_m.loc['Spanish','SARIMA']:.1f}% SARIMA).</b> The weekly cycle is strong and was learned correctly, but in December the monthly average fell by 24 to 30% against November (December averaged 0.70 of November in 2015 and 0.76 in 2016, while the other languages stayed near 1.0). "
          "Every model forecasts the November level, so they all overshoot the Spanish December holdout (Figure 12). A model with yearly seasonality would need at least two years of data to learn this.",
          f"<b>Media / other ({mean_m.loc['Media / other','ARIMA']:.1f}% ARIMA).</b> Small, spiky, and 49% of its pages have empty cells; weekly structure is weak (strength 0.22), so ARIMA's simpler form wins over SARIMA.",
          "<b>Prophet.</b> It wins for Chinese and French by small margins but is unstable for Russian, Spanish and Media / other. It also needs the changepoint prior to be set per window; the SARIMA family was more consistent."]),
      P("<b>Residual checks.</b> The Ljung-Box test at lag 14 on the SARIMA(X) residuals does not reject white noise for English (p = 0.62), Japanese (0.23), German (0.98), Chinese (0.91), Russian (0.995) and Media / other (0.81), which means the weekly and short-term structure has been captured. "
        "It rejects for French and Spanish (p = 0.015 and 0.016), where some autocorrelation remains and the intervals should be widened.")]
rows = [["Check", "Prophet weekly only (mean MAPE)", "Prophet weekly + yearly (mean MAPE)"]]
yy = YC["prophet_yearly"].groupby("Series")[["weekly only", "weekly + yearly"]].mean()
for l in LANGS: rows.append([l, f"{yy.loc[l, 'weekly only']:.1f}", f"{yy.loc[l, 'weekly + yearly']:.1f}"])
S += [P("<b>Does yearly seasonality help Prophet?</b> I ran a side check with the same three windows, a fixed changepoint prior of 0.05 and no campaign regressor, with and without a yearly term. The result is mixed: yearly seasonality lowers error for six series and raises it for French and Spanish. "
        "With only 1.5 cycles of history, the yearly shape is learned from one observation per calendar day, so I kept the production model weekly-only. The numbers are for comparison inside this table only (they are not tuned and the English run has no campaign flag, which explains its higher error)."),
      table(rows, colw=[4.0 * cm, 5.5 * cm, 6.0 * cm], font=8), P("Table 11. Side check on yearly seasonality in Prophet.", cap)]

# ================================================================================================ 13 pipeline
S += [P("13. A pipeline for multiple series", h1),
      P("All work above is done by one function that takes a series (and an optional exogenous series) and returns, for every rolling window, the chosen orders, the forecasts with 95% intervals and the MAPE and RMSE of every model, plus a final forward forecast. "
        "Languages are processed in parallel, and any new series, whether a different language, a group of pages or a single page, is added by passing one more name and series. The English run took 112 seconds, and the whole run for eight series took about 5 minutes on two CPU cores."),
      codeblock("def run_pipeline(name, series, exog=None):\n"
                "    y_log = np.log(series)\n"
                "    for end in FOLD_ENDS:                          # 460, 490, 520 -> three 30-day windows\n"
                "        train, test = y_log[:end], series[end:end + H]\n"
                "        res = {'Seasonal naive': seasonal_naive(series[:end], H),\n"
                "               'ARIMA':   fit_arima_grid(train, H),                 # grid on AIC\n"
                "               'SARIMA':  fit_sarimax_grid(train, H),               # grid on AIC\n"
                "               'Prophet': fit_prophet(train, H)}                    # grid on changepoint prior\n"
                "        if exog is not None:\n"
                "            res['SARIMAX'] = fit_sarimax_grid(train, H, exog[:end], exog[end:end + H])\n"
                "        scores = {m: (mape(test, r['fc']), rmse(test, r['fc'])) for m, r in res.items()}\n"
                "    return folds, ljung_box_p, forward_forecast_30_days(y_log, exog)"),
      P("<b>Pipeline stages.</b> (1) Load and parse names. (2) Aggregate pages to the chosen grouping. (3) Test stationarity and set d. (4) Run the model grid per window. (5) Score against the baseline. (6) Run residual checks. (7) Fit the winner on all data and forecast the next 30 days with intervals. "
        "Because the same function is used for every series, results are comparable across languages, and the code can be reused for a page-level or access-type-level run.")]

# ================================================================================================ 14 forward
fw_rows = [["Series", "Forecast model", "Mean forecast, next 30 days", "Mean actual, last 30 days", "Change", "Average 95% interval half-width"]]
for l in LANGS:
    f = RES[l]["forward"]; a = np.mean(f["fc"]); b = tot[l].iloc[-30:].mean()
    fw_rows.append([l, f"{f['model']} {ordstr((f['order'], f['seasonal_order']))}", f"{a / 1e6:.2f} M", f"{b / 1e6:.2f} M", f"{(a / b - 1) * 100:+.1f}%", f"+/- {(np.mean(f['hi']) - np.mean(f['lo'])) / 2 / a * 100:.0f}%"])
S += [P("14. Forecast for the next 30 days (1 to 30 January 2017)", h1),
      P("Each series is refitted on all 550 days with the grid search and forecast 30 days ahead, with 95% intervals. For English the model is SARIMAX with no campaign assumed; add the expected flag days and uplift of about 20% to plan a campaign. "
        "Intervals widen with the horizon and are widest for Russian and Media / other, where the history contains large shocks. "
        "<b>Caution:</b> the Japanese (+17%) and German (+9%) forecasts start from December spikes (Japanese reached 24.5 M on 31 December against about 16 M on a normal day). A differenced model carries its last level forward, so these two are probably too high; "
        "averaging the level over the last week, or capping the last few days, before forecasting would fix this and is the first change I would make before using them for planning."),
      KeepTogether([fig("figs/forward.png", 16.6), P("Figure 13. Last 90 days and the 30-day forecast with 95% interval for each series.", cap)]),
      table(fw_rows, colw=[2.5 * cm, 4.6 * cm, 2.6 * cm, 2.6 * cm, 1.5 * cm, 3.2 * cm], font=7.6), P("Table 12. Forward forecast summary in millions of views per day.", cap)]

# ================================================================================================ 15 compare languages
S += [P("15. Comparing languages", h1)]
rows = [["Language", "Mean daily views", "Share of views", "Growth, last vs first 60 days", "Weekly peak / trough", "Volatility (CV of level)"]]
wd = R["dow_index"]
names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
for l in LANGS:
    s = wd[l]; rows.append([l, f"{R['lang_mean_daily'][l] / 1e6:.1f} M", f"{R['lang_share'][l]:.1f}%", f"+{R['lang_growth'][l]:.0f}%", f"{names[int(s.values.argmax())]} / {names[int(s.values.argmin())]}", f"{R['lang_cv'][l]:.1f}%"])
S += [table(rows, colw=[2.8 * cm, 2.8 * cm, 2.4 * cm, 3.6 * cm, 2.8 * cm, 2.8 * cm], font=8), P("Table 13. Language comparison. CV is the standard deviation of the daily views divided by their mean.", cap)]

# ================================================================================================ 16 questionnaire
S += [P("16. Questionnaire", h1),
      P("<b>1. Define the problem statement and where it can be used, and how modifications of it could be used.</b>", h2),
      P("<i>Problem.</i> Forecast daily page views for 145,063 Wikipedia pages (grouped by language) for the next period, so that AdEase can decide where and when to place ads, and measure how a campaign changes traffic. "
        "<i>Where it applies.</i> The same set-up fits any business that sells or plans against a daily count with trend and weekly rhythm: ad-impression inventory forecasting, web and server capacity planning, call-centre and store staffing, retail and e-commerce demand, ride and delivery demand, energy load, and hospital admissions. "
        "<i>Modifications.</i> (a) With an exogenous variable (price, promotion, holiday, campaign) it becomes an uplift or what-if tool, as in the English SARIMAX. (b) With prediction intervals it becomes a capacity or risk tool. "
        "(c) With the residuals it becomes an anomaly detector: days far outside the interval flag outages, viral events or bot traffic. (d) At page level with a global model it becomes a cold-start recommender for new pages."),
      P("<b>2. Write 3 inferences you made from the visualizations.</b>", h2),
      bullets([
          f"<b>Concentration and size.</b> English is {lang_share_pages['English']:.0f}% of pages but {R['lang_share']['English']:.0f}% of views, and 10 pages carry {R['top10_share']:.0f}% of traffic, so aggregate forecasts are driven by a few very large pages, mostly Main Pages and Search pages. Forecast accuracy at language level says little about a typical small page.",
          "<b>Different weekly rhythms by language.</b> English and German peak on Monday; Japanese and Chinese peak on Sunday; Spanish loses about 30% on Saturday. A single seasonal profile for all languages would be wrong, so each series needs its own seasonal terms.",
          f"<b>Growth plus shocks.</b> Every series grew by 19 to 49% from the first to the last 60 days, with a step-up in January 2016. Superimposed are shocks: an English and Russian surge in July and August 2016 ({CE['en_plateau_ratio']:.1f}x and {CE['russian_ratio']:.1f}x), the 9 November 2016 spike in English, Spanish and Chinese, and a French spike in late April 2016. These shocks, not the regular pattern, cause most forecast errors."]),
      P("<b>3. What does the decomposition of a series do?</b>", h2),
      P("It splits the series into a trend (slow-moving level), a seasonal component (the repeating weekly pattern) and a residual (what is left: noise, spikes). It can be additive (series = trend + seasonal + residual) or multiplicative (the product), "
        "and STL is a flexible version that lets the seasonal shape change over time. It shows which components matter (here trend strength 0.76 to 0.90 and weekly strength 0.15 to 0.80), tells us how to model them (differencing for the trend, seasonal terms for the weekly cycle), "
        "lets us deseasonalise before comparing months, and leaves a residual that should look like noise if the structure has been captured."),
      P("<b>4. What level of differencing gave a stationary series?</b>", h2),
      P("One ordinary difference (d = 1) of the log series made every one of the eight series stationary (ADF p &lt; 0.001 and KPSS p &gt; 0.05 for all; German is the weakest at KPSS 0.055). "
        "A lag-7 seasonal difference (D = 1) alone, or d = 1 together with D = 1, also gave stationary series. The final models therefore use d = 1 and, for the seasonal models, D = 1 with s = 7. "
        "Spanish was borderline stationary at levels, but I used d = 1 to keep one rule for all languages. A second ordinary difference (d = 2) was not needed and would over-difference the series."),
      P("<b>5. Difference between ARIMA, SARIMA and SARIMAX.</b>", h2),
      bullets([
          "<b>ARIMA(p,d,q)</b> models a non-seasonal series: p autoregressive lags, d differences to remove the trend, q moving-average terms on past errors. It has no explicit seasonal term.",
          "<b>SARIMA(p,d,q)(P,D,Q,s)</b> adds seasonal AR, differencing and MA terms at multiples of the season length s (here s = 7), so it models the weekly cycle directly.",
          "<b>SARIMAX</b> is SARIMA plus exogenous regressors (X): external variables such as the campaign flag enter as a regression, with SARIMA errors. It estimates the effect of those variables and can use their known future values to forecast. "
          f"In this case it cut English holdout MAPE from {last_m.loc['English','SARIMA']:.1f}% (SARIMA) to {last_m.loc['English','SARIMAX']:.1f}%."]),
      P("<b>6. Compare the number of views in different languages.</b>", h2),
      P(f"English is by far the largest: about {R['lang_mean_daily']['English'] / 1e6:.0f} million views a day, {R['lang_share']['English']:.0f}% of the total, and {R['lang_share']['English'] / R['lang_share']['Spanish']:.1f} times the next language by total views (Spanish {R['lang_share']['Spanish']:.1f}%). "
        f"After English the order is Spanish ({R['lang_share']['Spanish']:.1f}%), German ({R['lang_share']['German']:.1f}%), Japanese ({R['lang_share']['Japanese']:.1f}%), Russian ({R['lang_share']['Russian']:.1f}%), French ({R['lang_share']['French']:.1f}%), Chinese ({R['lang_share']['Chinese']:.1f}%) and Media / other ({R['lang_share']['Media / other']:.1f}%). "
        "Per page, the gap is even wider: an English page averages about 4,800 views a day, Spanish 1,300, Russian 1,000, German 900, Japanese 800, French 700, Chinese 370. "
        "Spanish has the fewest pages but many views per page, while Japanese has many pages with few views each. See Table 2 and Table 13 for the full comparison."),
      P("<b>7. What other methods than grid search would be suitable to find the best parameters for all languages?</b>", h2),
      bullets([
          "<b>Stepwise search (Hyndman-Khandakar, as in pmdarima's auto_arima).</b> Start from a sensible model, move one order at a time and keep what lowers AIC. It fits a small share of the grid and handles differencing tests automatically.",
          "<b>Random search or Bayesian optimisation</b> (for example Optuna) over the orders and the Prophet settings, scored on rolling-origin MAPE instead of AIC, which is cheaper than a full grid when the space grows.",
          "<b>Warm-starting from stable orders.</b> The chosen orders hardly changed between windows (Section 10), so a new run can test only the previous order and its neighbours, and run the full search only when accuracy degrades.",
          "<b>Cluster the series and share orders.</b> Group series by trend and seasonal strength (Table 6) and fit one order per cluster, then refine locally.",
          "<b>Global models.</b> One gradient-boosted tree or neural model (LightGBM on lag and calendar features, N-BEATS, DeepAR) trained across all pages with language as a feature, which avoids per-series tuning for 145,000 series and helps short or cold-start pages.",
          "<b>Information-criterion shortcuts and ensembling.</b> Pick by AICc, or average the forecasts of the best few models, which often beats any single choice. Hierarchical reconciliation can then make page, language and total forecasts add up."]),
      ]

# ================================================================================================ 17 recommendations
S += [P("17. Recommendations, limits and next steps", h1),
      bullets([
          "<b>Plan with the language-level SARIMA(X) forecasts and their intervals.</b> Expect 5 to 8% error for English, Chinese, Japanese, German and French, and 12 to 15% for Spanish, Russian and Media / other.",
          "<b>Use the campaign flag.</b> For English, flagged days run about 20% higher than comparable unflagged days in the model (about 29% in the raw comparison), and including the flag removes most of the error on campaign days. Keep logging campaigns with dates so the effect can be measured on more events.",
          "<b>Treat Spanish December and Russian summer 2016 as special.</b> More history (two or more years) would let models learn the holiday dip; a flag for the summer 2016 surge would stop it distorting Russian.",
          "<b>Limits.</b> Only 550 days are available, so yearly seasonality cannot be estimated properly. The campaign data cover English only. The 95% intervals are model-based and are too narrow where residuals are not white (French, Spanish). Forecasts are of language totals; a single page can behave very differently. The Japanese and German forward forecasts start from end-of-year spikes and are probably too high (Section 14).",
          "<b>Next steps.</b> Add holiday calendars per language, fit page-level or access-type-level models for the top pages, add a global model across pages, and monitor MAPE weekly to trigger refits."]),
      P("<b>Reproducibility.</b> Python 3 with pandas, statsmodels (ADF, KPSS, STL, SARIMAX, Ljung-Box), Prophet, matplotlib and reportlab. The code in the accompanying repository runs the steps in this order: prep, stationarity, forecast, figures, report.", small)]

doc.build(S)
print("built", OUT)
