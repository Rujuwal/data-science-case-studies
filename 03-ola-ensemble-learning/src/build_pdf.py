import pickle
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Image, Table,
                                TableStyle, PageBreak, KeepTogether, ListFlowable, ListItem)
from PIL import Image as PILImage

OUT = "OLA_EnsembleLearning_RujuwalGarg.pdf"
R = pickle.load(open("results.pkl", "rb"))
NAVY = colors.HexColor("#1f3a5f"); LIGHT = colors.HexColor("#eef3f9"); GREY = colors.HexColor("#8a94a3")
body = ParagraphStyle("body", fontName="Helvetica", fontSize=9.3, leading=13, spaceAfter=5, alignment=TA_LEFT)
small = ParagraphStyle("small", parent=body, fontSize=8, leading=10.5, textColor=colors.HexColor("#444444"))
cell = ParagraphStyle("cell", parent=body, fontSize=8, leading=10, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold", textColor=colors.white)
title = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=NAVY, spaceAfter=4)
subtitle = ParagraphStyle("sub", fontName="Helvetica", fontSize=10.5, leading=14, textColor=GREY, spaceAfter=10)
h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=14, leading=18, textColor=NAVY, spaceBefore=10, spaceAfter=6, keepWithNext=1)
h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11, leading=14, textColor=NAVY, spaceBefore=8, spaceAfter=4, keepWithNext=1)
cap = ParagraphStyle("cap", parent=small, fontName="Helvetica-Oblique", alignment=1, spaceAfter=8)
bodyk = ParagraphStyle("bodyk", parent=body, keepWithNext=1)


def P(t, s=body): return Paragraph(t, s)
def bullets(items, s=body):
    return ListFlowable([ListItem(Paragraph(i, s), leftIndent=12) for i in items], bulletType="bullet", bulletFontSize=6, leftIndent=12, bulletOffsetY=-1)
def fig(path, w_cm=15.5):
    im = PILImage.open(path); w, h = im.size
    return Image(path, width=w_cm * cm, height=w_cm * cm * h / w)
def pct(x, d=1): return f"{x * 100:.{d}f}%"
def table(rows, colw=None, hdr=True, left=(0,), font=8):
    data = []
    for ri, r in enumerate(rows):
        data.append([Paragraph(str(c), cellb if (hdr and ri == 0) else cell) if isinstance(c, str) and len(str(c)) > 28 else c for c in r])
    t = Table(data, colWidths=colw, repeatRows=1 if hdr else 0)
    st = [("FONTSIZE", (0, 0), (-1, -1), font), ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
          ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#c4ccd8")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5), ("ALIGN", (0, 0), (-1, -1), "CENTER")] + \
         [("ALIGN", (c, 0), (c, -1), "LEFT") for c in left]
    if hdr:
        st += [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
               ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT])]
    t.setStyle(TableStyle(st)); return t


def footer(canvas, doc):
    canvas.saveState(); canvas.setFont("Helvetica", 7.5); canvas.setFillColor(GREY)
    canvas.drawString(1.8 * cm, 1.1 * cm, "Ola | Driver attrition prediction with ensemble learning")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"Page {doc.page}")
    canvas.setStrokeColor(colors.HexColor("#d5dbe5")); canvas.line(1.8 * cm, 1.5 * cm, A4[0] - 1.8 * cm, 1.5 * cm); canvas.restoreState()


doc = BaseDocTemplate(OUT, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.9 * cm,
                      title="Ola: Driver Attrition with Ensemble Learning", author="Rujuwal Garg")
doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f", leftPadding=0, rightPadding=0,
                                                         topPadding=0, bottomPadding=0)], onPage=footer)])

# ------------------------------------------------------------ numbers
T = R["test"]; TU = R["tuning"]; CR = R["cr"]; DF = R["default"]; NS = R["nosmote"]
nraw, ncol = R["raw_shape"]; ndr = R["n_drivers"]
tc = R["target_counts"]; tp_ = R["target_pct"]
ntr, nte = R["split"][0], R["split"][1]
rt = R["rate_rating"]; ry = R["rate_year"]; cr_city = R["city_rate"]
mbt = R["med_by_target"]; meant = R["mean_by_target"]
assert R["n_feats"] == 45 and R["best_boost"] == "XGBoost"
B = "XGBoost"; G = "Gradient Boosting"; F = "Random Forest"; L = "Logistic Regression"
S = []

S += [P("Ola: Predicting Driver Attrition with Ensemble Learning", title),
      P("Business case study: aggregation, KNN imputation, class-imbalance treatment, bagging and boosting &nbsp;|&nbsp; Prepared by Rujuwal Garg", subtitle),
      P("1. Executive summary", h1),
      bullets([
          f"<b>Goal.</b> Predict whether an Ola driver will leave the company, so that retention effort goes to the drivers most likely to go.",
          f"<b>Data.</b> {nraw:,} monthly records of {ndr:,} drivers (January 2019 to December 2020). Records were collapsed to one row per driver. "
          f"<b>{tc[1]:,} drivers ({tp_[1]:.1f}%) have a last working date, i.e. have left</b>; {tc[0]:,} ({tp_[0]:.1f}%) are still working.",
          f"<b>What matters.</b> The latest quarterly rating is the clearest signal: {rt[1]:.0f}% of drivers with rating 1 left, against {rt[4]:.0f}% of those with rating 4. "
          f"Low monthly business, many months with no business, low income, a low grade and a recent joining year (2018-2019) also go with leaving.",
          f"<b>Models.</b> Random Forest (bagging), Gradient Boosting and XGBoost (boosting) were tuned by 5-fold cross-validated random search with SMOTE-NC applied "
          f"inside each training fold. Test ROC AUC is {T[F]['auc']:.3f} (Random Forest), {T[G]['auc']:.3f} (Gradient Boosting) and {T[B]['auc']:.3f} (XGBoost), against "
          f"{T[L]['auc']:.3f} for a logistic regression baseline. The three ensembles are statistically indistinguishable (95% intervals overlap), so the choice can rest on speed and simplicity.",
          f"<b>Test accuracy is about 80%.</b> For XGBoost: precision {pct(T[B]['precision'], 0)} and recall {pct(T[B]['recall'], 0)} for leavers, recall {pct(T[B]['rec_stay'], 0)} for stayers.",
          f"<b>A caution on leakage.</b> Adding the number of months a driver reported (which stops when the driver leaves) lifts AUC to {R['leak_eval']['auc']:.2f}, "
          f"but that feature is only known after the fact. It is therefore left out of the main models (section 4.6).",
          f"<b>Recommendation.</b> Score active drivers every month, call the high-risk ones first, and act on the two things the data says matter most: "
          f"low ratings and months without business."]),
      P("2. Problem statement and dataset", h1),
      P("Ola's analytics team wants to understand and predict <b>driver attrition</b>. Drivers can stop working on the platform at will or move to a rival depending on rates, "
        "and replacing a driver costs more than keeping one, so each avoided departure saves acquisition cost and protects morale. The task is to predict, from a driver's demographics, "
        "tenure and performance history, whether the driver has left (target = 1) or is still working (target = 0)."),
      P("The business cost is asymmetric in an interesting way: an unnoticed leaver is a lost driver, while a retention call to a driver who would have stayed costs only a little "
        "time. The model is therefore judged on ROC AUC (how well it ranks risk), together with precision and recall for both classes."),
      table([["Column", "Meaning"],
             ["MMM-YY", "Reporting month (one row per driver per month)"],
             ["Driver_ID, Age, Gender, City, Education_Level", "Driver identity and demographics (gender: 0 male, 1 female; education: 0 = 10+, 1 = 12+, 2 = graduate)"],
             ["Dateofjoining, LastWorkingDate", "Joining date; last working date (blank while the driver is still working)"],
             ["Joining Designation, Grade", "Designation at joining (1-5); grade at the time of reporting (1-5)"],
             ["Income", "Monthly average income"],
             ["Total Business Value", "Business acquired in the month (negative = cancellations, refunds or EMI adjustments)"],
             ["Quarterly Rating", "Quarterly rating, higher is better (values 1 to 4 occur in the data)"]],
            colw=[5.6 * cm, 11.4 * cm], left=(0, 1))]

# ------------------------------------------------------------ EDA
mp = R["missing"]
S += [PageBreak(), P("3. Exploratory data analysis", h1), P("3.1 Structure, data types and dates", h2),
      P(f"The file has <b>{nraw:,} rows and {ncol - 1} columns</b> (plus an unnamed index column, dropped) covering <b>{ndr:,} drivers</b>, with between 1 and 24 monthly rows each "
        f"(median 5, mean {R['rows_per_driver']['mean']:.1f}). There are <b>{R['dups']} duplicate rows</b>. Numeric columns are Driver_ID, Age, Gender, Education_Level, Income, "
        f"Joining Designation, Grade, Total Business Value and Quarterly Rating; MMM-YY, Dateofjoining and LastWorkingDate are text and City is a text code. "
        f"Gender, Education_Level, City and Joining Designation are categorical labels, not quantities."),
      P("<b>Date conversion.</b> The three date columns use different layouts. MMM-YY is month/day/year (always the 1st, e.g. 01/01/19 = January 2019), while Dateofjoining and "
        "LastWorkingDate are day/month/year (for example 24/12/18 and 27/04/20; 1,048 of the 1,616 last-working dates have a day above 12, which settles it). "
        "All three were converted to datetime with explicit formats."),
      table([["Date column", "Earliest", "Latest", "Comment"],
             ["MMM-YY (reporting month)", R["rep_range"][0].strftime("%b %Y"), R["rep_range"][1].strftime("%b %Y"), "24 monthly snapshots"],
             ["Dateofjoining", R["doj_range"][0].strftime("%d %b %Y"), R["doj_range"][1].strftime("%d %b %Y"), "Some drivers joined years before the window"],
             ["LastWorkingDate", R["lwd_range"][0].strftime("%d %b %Y"), R["lwd_range"][1].strftime("%d %b %Y"), f"Present for {tc[1]:,} drivers, blank for {tc[0]:,}"]],
            colw=[4.5 * cm, 3.0 * cm, 3.0 * cm, 6.5 * cm], left=(0, 3)),
      Spacer(1, 4),
      P(f"<b>Missing values.</b> Age is missing in {mp['Age']} rows and Gender in {mp['Gender']} rows (about 0.3% each); LastWorkingDate is blank in {mp['LastWorkingDate']:,} rows "
        f"(17,488 of 19,104), but that is information, not a gap: it marks drivers who have not left. Every other column is complete. "
        f"<b>Data oddities</b> worth knowing: {R['rows_before_join']} monthly rows are dated before the driver's joining month, Quarterly Rating only takes values 1 to 4 "
        f"(the brief says up to 5), and Total Business Value is zero in {R['tbv_zero_rows']:,} rows ({R['tbv_zero_rows'] / nraw * 100:.0f}%) and negative in {R['tbv_neg_rows']}."),
      P("3.2 Summary statistics (monthly records)", h2)]
d0 = R["describe_raw"]
rows = [["Variable", "Count", "Mean", "Std", "Min", "50%", "Max"]]
for v in ["Age", "Gender", "Education_Level", "Income", "Joining Designation", "Grade", "Total Business Value", "Quarterly Rating"]:
    r = d0.loc[v]; rows.append([v] + [f"{int(r['count']):,}"] + [f"{r[c]:,.2f}" if abs(r[c]) < 1000 else f"{r[c]:,.0f}" for c in ["mean", "std", "min", "50%", "max"]])
S += [table(rows, colw=[4.2 * cm, 1.9 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.0 * cm, 2.6 * cm], font=7.5), Spacer(1, 4),
      P("Drivers are aged 21 to 58 (median 34) and a little under 60% are men. Monthly income ranges from about 10,700 to 188,000 (median 60,000). Monthly business value is very uneven: "
        "the median month is 250,000, a third of months are zero, and the extremes run from -6.0 million to +33.7 million.")]

d1 = R["describe_agg"]
S += [P("3.3 One row per driver", h2),
      P(f"Because each driver appears several times, the data were aggregated to {ndr:,} rows (section 4). Summary of the driver-level data:"),
      ]
rows = [["Variable", "Mean", "Std", "Min", "25%", "50%", "75%", "Max"]]
for v, lab in [("Age", "Age"), ("Income", "Latest income"), ("TBV_sum", "Total business value (sum)"), ("TBV_mean", "Average monthly business"),
               ("months_reported", "Months reported"), ("zero_biz_share", "Share of months with no business"), ("Rating", "Latest quarterly rating"),
               ("Grade", "Latest grade"), ("join_year", "Joining year")]:
    r = d1.loc[v]; rows.append([lab] + [f"{r[c]:,.2f}" if abs(r[c]) < 1000 else f"{r[c]:,.0f}" for c in ["mean", "std", "min", "25%", "50%", "75%", "max"]])
S += [table(rows, colw=[4.6 * cm, 1.9 * cm, 1.9 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm, 1.9 * cm], font=7.2), Spacer(1, 4)]

o = R["outliers"]
S += [P("3.4 Outliers", h2),
      table([["Variable (per driver)", "IQR lower fence", "IQR upper fence", "# outside", "Max"],
             ["Age", f"{o['Age'][0]:.0f}", f"{o['Age'][1]:.0f}", f"{o['Age'][2]}", f"{o['Age'][3]:.0f}"],
             ["Latest income", f"{o['Income'][0]:,.0f}", f"{o['Income'][1]:,.0f}", f"{o['Income'][2]}", f"{o['Income'][3]:,.0f}"],
             ["Average monthly business", f"{o['TBV_mean'][0]:,.0f}", f"{o['TBV_mean'][1]:,.0f}", f"{o['TBV_mean'][2]}", f"{o['TBV_mean'][3]:,.0f}"],
             ["Months reported", f"{o['months_reported'][0]:.1f}", f"{o['months_reported'][1]:.1f}", f"{o['months_reported'][2]}", f"{o['months_reported'][3]:.0f}"]],
            colw=[4.6 * cm, 3.2 * cm, 3.2 * cm, 2.6 * cm, 3.0 * cm], font=7.8), Spacer(1, 3),
      P(f"Only a few drivers are outliers on age ({o['Age'][2]}, all older drivers) and income ({o['Income'][2]}, high earners). Business value has {o['TBV_mean'][2]} outliers on the high side and "
        f"{R['tbv_neg_drivers']} drivers have at least one month of negative business. These are real top performers and real refund months rather than errors, and tree-based models "
        f"are not sensitive to extreme values, so <b>no outliers were removed</b>. Months reported has 249 'outliers' simply because most drivers' history is short.")]

S += [P("3.5 Univariate analysis", h2), fig("figs/target.png", 7.6), P("Figure 1: The target variable.", cap),
      P(f"{tc[1]:,} of {ndr:,} drivers ({tp_[1]:.1f}%) have left and {tc[0]:,} ({tp_[0]:.1f}%) have not. The classes are therefore moderately imbalanced, and the "
        f"<i>minority</i> class is the stayers. This is a very high rate of attrition and is the business problem in one number."),
      fig("figs/uni_num.png", 15.6), P("Figure 2: Distributions of the numeric driver-level variables (business value trimmed at its 99th percentile for display).", cap),
      P(f"Age is bell-shaped around 33 (skew {R['skew']['Age']:.2f}). Latest income is mildly right-skewed (skew {R['skew']['Income']:.2f}) with most drivers between 39,000 and 76,000. "
        f"Average monthly business is strongly right-skewed (skew {R['skew']['TBV_mean']:.1f}) with a large block at zero. Months reported is concentrated at the low end: "
        f"a median of 5 months, because many drivers joined or left within the window. About half the drivers have no business in half or more of their months. "
        f"Joining year rises steeply towards 2018-2020: Ola was recruiting fast."),
      fig("figs/uni_cat.png", 15.6), P("Figure 3: Counts of the categorical and flag variables.", cap),
      P(f"The driver base is {R['gender_counts'][0.0] / ndr * 100:.0f}% male and {R['gender_counts'][1.0] / ndr * 100:.0f}% female, spread evenly across the three education levels. "
        f"Most drivers joined at designation 1 ({R['desig_counts'][1] / ndr * 100:.0f}%) and sit in grades 1 and 2. The latest rating is 1 for {R['rating_counts_driver'][1] / ndr * 100:.0f}% of drivers and 4 for only "
        f"{R['rating_counts_driver'][4] / ndr * 100:.0f}%. Only {R['flag_counts']['rating_up']} drivers ({R['flag_counts']['rating_up'] / ndr * 100:.0f}%) improved their rating, and just "
        f"<b>{R['flag_counts']['income_up']} drivers ({R['flag_counts']['income_up'] / ndr * 100:.1f}%) ever had an income increase</b>, all of whom were also promoted in grade (the two flags are identical)."),
      fig("figs/city_count.png", 14.2), P("Figure 4: Drivers per city code (29 cities, 64 to 152 drivers each).", cap)]

S += [P("3.6 Bivariate analysis: who leaves?", h2), fig("figs/bi_cat.png", 15.8),
      P("Figure 5: Share of drivers who left, by category (dashed line = overall 67.9%; joining years shown as '13 to '20).", cap),
      P(f"<b>Rating is the strongest pattern.</b> The share who left falls from {rt[1]:.0f}% (rating 1) to {rt[2]:.0f}%, {rt[3]:.0f}% and {rt[4]:.0f}% (rating 4). "
        f"<b>Grade</b> also matters: {R['rate_grade'][1]:.0f}% of grade-1 drivers left against {min(R['rate_grade'][g_] for g_ in (3, 4, 5)):.0f}% to {max(R['rate_grade'][g_] for g_ in (3, 4, 5)):.0f}% in grades 3-5. "
        f"Drivers whose <b>rating rose</b> left {R['flag_attr']['rating_up'][0]:.0f}% of the time versus {R['flag_attr']['rating_up'][1]:.0f}% for the rest, and the 43 whose <b>income rose</b> "
        f"left only {R['flag_attr']['income_up'][0]:.0f}% of the time versus {R['flag_attr']['income_up'][1]:.0f}%. "
        f"<b>Gender</b> ({R['rate_gender'][0.0]:.1f}% men, {R['rate_gender'][1.0]:.1f}% women) and <b>education</b> ({min(R['rate_edu'].values()):.0f}% to {max(R['rate_edu'].values()):.0f}%) make almost no difference. "
        f"<b>Joining year</b> matters: {ry[2018]:.0f}% of 2018 joiners and {ry[2019]:.0f}% of 2019 joiners have left, against {ry[2014]:.0f}% of 2014 joiners and {ry[2020]:.0f}% of 2020 joiners. "
        f"The 2020 figure is partly because those drivers have had little time to leave (they can only have left within the window)."),
      fig("figs/bi_city.png", 14.2), P("Figure 6: Share of drivers who left, by city code.", cap),
      P(f"Attrition varies from {R['city_rate_min'][1]:.0f}% ({R['city_rate_min'][0]}) to {R['city_rate_max'][1]:.0f}% ({R['city_rate_max'][0]}) across the cities, each of which has 64 or more drivers. "
        f"The highest are {cr_city.index[-1]} ({cr_city['mean'].iloc[-1]:.0f}%), {cr_city.index[-2]} ({cr_city['mean'].iloc[-2]:.0f}%) and {cr_city.index[-3]} ({cr_city['mean'].iloc[-3]:.0f}%); "
        f"the lowest are {cr_city.index[0]} ({cr_city['mean'].iloc[0]:.0f}%), {cr_city.index[1]} ({cr_city['mean'].iloc[1]:.0f}%) and {cr_city.index[2]} ({cr_city['mean'].iloc[2]:.0f}%). "
        f"With only 64 to 152 drivers per city, some of the spread is chance, but the gap is wide enough to be worth a local look."),
      fig("figs/bi_box.png", 15.8), P("Figure 7: Numeric variables by outcome.", cap),
      P(f"Drivers who left have lower incomes (median {mbt.loc[1, 'Income']:,.0f} vs {mbt.loc[0, 'Income']:,.0f}), far lower business (median monthly average {mbt.loc[1, 'TBV_mean']:,.0f} vs {mbt.loc[0, 'TBV_mean']:,.0f}), "
        f"more months with no business (a median {mbt.loc[1, 'zero_biz_share'] * 100:.0f}% vs {mbt.loc[0, 'zero_biz_share'] * 100:.0f}% of months) and shorter reported histories "
        f"({mbt.loc[1, 'months_reported']:.0f} vs {mbt.loc[0, 'months_reported']:.0f} months). Age differs little (median {mbt.loc[1, 'Age']:.0f} vs {mbt.loc[0, 'Age']:.0f}).")]

ib = R["income_bands"].values; tb = R["tbvmean_bands"].values
S += [table([["Quartile of ...", "Lowest", "2nd", "3rd", "Highest"],
             ["Latest income: share who left", f"{ib[0]:.0f}%", f"{ib[1]:.0f}%", f"{ib[2]:.0f}%", f"{ib[3]:.0f}%"],
             ["Average monthly business: share who left", f"{tb[0]:.0f}%", f"{tb[1]:.0f}%", f"{tb[2]:.0f}%", f"{tb[3]:.0f}%"]],
            colw=[7.4 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm]), Spacer(1, 4),
      P("Attrition falls steadily as income rises (78% to 55%). For business value the drop comes only in the top quartile (42% left), which suggests a threshold: "
        "drivers who earn the platform solid business tend to stay, while everyone below that line is at similar high risk."),
      P("3.7 Trends over time", h2), fig("figs/trend.png", 15.4), P("Figure 8: Drivers reporting each month (left); leavers and joiners per month (right).", cap),
      P(f"The number of drivers reporting falls from 1,022 in January 2019 to about 720-760 by mid-2019 as drivers leave, then recovers to about 820 by late 2020 as new drivers join. "
        f"Leavers are spread across 2019 ({R['lwd_by_year'][2019]}) and 2020 ({R['lwd_by_year'][2020]}), so the attrition is steady rather than a one-off event."),
      P("3.8 Correlation among variables", h2), fig("figs/corr.png", 12.6), P("Figure 9: Correlation matrix of the driver-level numeric variables and the target.", cap)]
tp = R["top_pairs"]; ct = R["corr_target"]
S += [P(f"Most variables are only weakly related, with a few exceptions. The income-increase and grade-increase flags are identical (r = 1.00). Total and average monthly business "
        f"correlate at {tp[1][2]:.2f}; total business and months reported at {tp[2][2]:.2f}, because a longer stay accumulates more business. Grade and income move together (r = {tp[3][2]:.2f}), "
        f"as do joining designation and grade ({tp[5][2]:.2f}). Months reported and the share of no-business months are negatively related ({tp[4][2]:.2f}). "
        f"Against the target, the strongest correlations are the latest rating ({ct['Rating']:.2f}), the rating-increase flag ({ct['rating_up']:.2f}), total business ({ct['TBV_sum']:.2f}), "
        f"months reported ({ct['months_reported']:.2f}) and average business ({ct['TBV_mean']:.2f}); gender, education and age are close to zero. "
        f"Total business and months reported are tied to how long a driver was observed, which matters in section 4.6.")]

# ------------------------------------------------------------ preprocessing
S += [P("4. Data preprocessing", h1), P("4.1 KNN imputation of missing values", h2),
      P(f"Only numeric columns were used, as the brief suggests: Age, Gender, Education_Level, Income, Joining Designation, Grade, Total Business Value and Quarterly Rating "
        f"(Driver_ID is an identifier and is excluded). The columns were standardised so that income and business value, which are in the thousands, do not swamp age and gender, then a "
        f"<b>KNNImputer</b> with 5 neighbours (distance-weighted) filled the {mp['Age']} missing ages and {mp['Gender']} missing genders at the monthly-record level; ages were rounded to whole years and gender to 0/1. "
        f"No missing values remain."),
      P("<b>How good is it?</b> To check, 600 known ages and 600 known genders were hidden and re-imputed:"),
      table([["Check", "KNN imputation", "Simple fill (median / mode)"],
             ["Age: mean absolute error (years)", f"{R['knn_val_age_mae']:.2f}", f"{R['knn_val_age_median_mae']:.2f}"],
             ["Gender: share correct", pct(R["knn_val_gender_acc"], 0), pct(R["knn_val_gender_mode_acc"], 0)]],
            colw=[7.2 * cm, 4.4 * cm, 5.4 * cm]), Spacer(1, 4),
      P(f"KNN halves the age error and gets gender right far more often than a simple fill. Every driver with a missing age also has other rows with the age filled in "
        f"({R['age_missing_with_other_rows'] * 100:.0f}% of cases), so the aggregation step takes each driver's <i>median</i> age, which means one imputed month barely changes the driver's final value."),
      P("4.2 Aggregating to one row per driver", h2),
      P(f"Each driver has many monthly rows, so one model row per driver would otherwise be counted many times (and rows of the same driver would sit on both sides of a train-test split). "
        f"Records were sorted by driver and month and grouped by Driver_ID:"),
      table([["Driver-level column", "How it is built"],
             ["Age, Gender", "Median age (rounded) and rounded mean gender across the driver's rows"],
             ["City, Education_Level, Joining_Designation", "Value on the driver's first row (these do not change)"],
             ["Grade, Income, Rating", "Latest value (last row); the first value is also kept to measure change"],
             ["TBV_mean, zero_biz_share", "Average monthly business value; share of months with zero or negative business"],
             ["join_year", "Year of Dateofjoining"],
             ["months_reported, TBV_sum", "Number of rows and total business value (used only in the sensitivity check, section 4.6)"],
             ["target", "1 if the driver has a LastWorkingDate, else 0"]],
            colw=[5.6 * cm, 11.4 * cm], left=(0, 1)),
      Spacer(1, 6),
      P("4.3 Feature engineering", h2),
      P("Three engineered columns were created as the brief asks, each comparing a driver's last value with the first:"),
      table([["Column", "Definition", "Drivers with 1", "Left if 1", "Left if 0"],
             ["rating_up", "Latest quarterly rating above the first one", f"{R['flag_counts']['rating_up']}", f"{R['flag_attr']['rating_up'][0]:.0f}%", f"{R['flag_attr']['rating_up'][1]:.0f}%"],
             ["income_up", "Latest monthly income above the first one", f"{R['flag_counts']['income_up']}", f"{R['flag_attr']['income_up'][0]:.0f}%", f"{R['flag_attr']['income_up'][1]:.0f}%"],
             ["grade_up", "Latest grade above the first one (extra)", f"{R['flag_counts']['grade_up']}", f"{R['flag_attr']['grade_up'][0]:.0f}%", f"{R['flag_attr']['grade_up'][1]:.0f}%"],
             ["target", "1 if LastWorkingDate is present (driver left)", f"{tc[1]:,}", "", ""]],
            colw=[2.6 * cm, 7.0 * cm, 2.6 * cm, 2.4 * cm, 2.4 * cm], left=(0, 1)),
      Spacer(1, 3),
      P(f"Income never went down for any driver; it changed for only {R['income_changers']} drivers. The rating changed for {R['rating_changers']} drivers, upward for {R['flag_counts']['rating_up']}. "
        f"The flag rates are striking, but partly because drivers who stay longer have more chances to be promoted (see section 7.3)."),
      P("4.4 Encoding, split, class imbalance and standardisation", h2),
      bullets([
          f"<b>One-hot encoding</b> of the categorical labels City (29 codes), Education_Level and Joining_Designation, dropping the first level of each. Gender and the three flags are already 0/1; Grade and Rating are ordered "
          f"and kept numeric. This gives <b>{R['n_feats']} model features</b>.",
          f"<b>Train-test split:</b> 80/20, stratified on the target with random_state = 42: {ntr:,} training drivers ({R['train_counts'][1]:,} left, {R['train_counts'][0]:,} stayed) and {nte:,} test drivers "
          f"({R['split'][3]:.1f}% left in both).",
          f"<b>Class imbalance:</b> the stayers are the minority (32%). They were oversampled with <b>SMOTE-NC</b> (synthetic minority oversampling for data with a mix of numeric and 0/1 columns), "
          f"which creates new synthetic stayers by interpolating between real neighbours, until both classes are the same size. It is applied <b>only to training data</b>, and inside each cross-validation fold, "
          f"so no synthetic row ever leaks into a validation set.",
          "<b>Standardisation:</b> the seven numeric features (age, income, average business, share of no-business months, rating, grade and joining year) are standardised with a StandardScaler "
          "fitted on the training data only. It does not matter to tree models but makes the logistic regression baseline fair.",
          "Scaling, oversampling and the model are chained in one pipeline, so each step is learned on the training portion of every fold."]),
      P("4.5 Features kept out of the model", h2),
      P("<b>LastWorkingDate</b> defines the target and is excluded. <b>Driver_ID</b> is an identifier. Date columns were turned into joining year only. "
        "<b>months_reported</b> and <b>TBV_sum</b> were deliberately left out of the main model for the reason below."),
      P("4.6 A note on data leakage", h2),
      P(f"A driver's monthly rows stop when the driver leaves. The number of months reported, and with it total business value, therefore encodes how long the driver was around, "
        f"which is partly the outcome we want to predict. As a check, XGBoost with the tuned settings was re-run with these two features added. Test ROC AUC jumped from {T[B]['auc']:.3f} to <b>{R['leak_eval']['auc']:.3f}</b> "
        f"(F1 for leavers {T[B]['f1']:.2f} to {R['leak_eval']['f1']:.2f}). That gain is not trustworthy for the practical task, which is to flag a driver <i>before</i> departure, when the full history is not yet known. "
        f"The headline models therefore exclude them. If Ola scores drivers only at the point of leaving, or wants a quick triage of historical data, the richer version is available. "
        f"Joining year is kept: it is a genuine cohort fact, although part of its strength reflects that recent joiners have had less time to leave.")]

# ------------------------------------------------------------ models
bp = {n: TU[n]["best_params"] for n in [F, G, B]}
S += [P("5. Model building", h1),
      P("Three ensemble models were built, all on the same pipeline (standardise, SMOTE-NC, model). Hyperparameters were tuned by <b>randomised search with 5-fold stratified cross-validation</b> (25 random "
        "combinations each, 125 fits per model) maximising ROC AUC. An untuned logistic regression was added as a reference point."),
      P("5.1 Bagging: Random Forest", h2),
      P("A Random Forest trains many deep decision trees on random bootstrap samples of the drivers and random subsets of the features, then averages their votes. Averaging many different "
        "noisy trees reduces variance, so it overfits less than a single tree. It is the bagging algorithm used here."),
      P("5.2 Boosting: Gradient Boosting and XGBoost", h2),
      P("Boosting builds shallow trees one after another, each one trained to correct the mistakes of the trees before it. It reduces bias and usually reaches the highest accuracy on tabular data, "
        "but is more sensitive to settings. Two implementations were used: scikit-learn's <b>GradientBoostingClassifier</b> and <b>XGBoost</b>, which adds regularisation, sub-sampling of rows and columns, and faster training."),
      P("5.3 Hyperparameter tuning", h2)]
rows = [["Model", "Settings searched", "Best settings", "CV AUC (mean ± sd)"]]
rows.append(["Random Forest", "n_estimators 150/250/400; max_depth 4/6/8/12/none; min_samples_leaf 1/2/5/10; max_features sqrt/0.3/0.5",
             f"{bp[F]['n_estimators']} trees; depth {bp[F]['max_depth']}; leaf {bp[F]['min_samples_leaf']}; features {bp[F]['max_features']}", f"{TU[F]['cv_auc']:.3f} ± {TU[F]['cv_std']:.3f}"])
rows.append(["Gradient Boosting", "n_estimators 100/200/300; learning_rate 0.03/0.05/0.1; max_depth 2/3/4; subsample 0.7/0.85/1; min_samples_leaf 1/5/10",
             f"{bp[G]['n_estimators']} trees; rate {bp[G]['learning_rate']}; depth {bp[G]['max_depth']}; subsample {bp[G]['subsample']}; leaf {bp[G]['min_samples_leaf']}", f"{TU[G]['cv_auc']:.3f} ± {TU[G]['cv_std']:.3f}"])
rows.append(["XGBoost", "n_estimators 100/200/300; learning_rate 0.03/0.05/0.1; max_depth 2/3/4/6; subsample 0.7/0.85/1; colsample 0.5/0.7/1; min_child_weight 1/3/5; reg_lambda 1/5/10",
             f"{bp[B]['n_estimators']} trees; rate {bp[B]['learning_rate']}; depth {bp[B]['max_depth']}; subsample {bp[B]['subsample']}; colsample {bp[B]['colsample_bytree']}; min child weight {bp[B]['min_child_weight']}; lambda {bp[B]['reg_lambda']}",
             f"{TU[B]['cv_auc']:.3f} ± {TU[B]['cv_std']:.3f}"])
rows.append(["Logistic regression (baseline)", "No tuning", "Default settings", f"{TU[L]['cv_auc']:.3f} ± {TU[L]['cv_std']:.3f}"])
S += [table(rows, colw=[2.9 * cm, 6.1 * cm, 5.4 * cm, 2.6 * cm], left=(0, 1, 2), font=7.2), Spacer(1, 4),
      P(f"All three ensembles reach a cross-validated AUC of about 0.895 with a fold-to-fold spread of 0.02-0.03, so they cannot be told apart on training data, and each is clearly better than the logistic regression "
        f"baseline ({TU[L]['cv_auc']:.3f}). That the extra tuning brings little over default settings (section 6.4) suggests the signal in these data is mostly captured by a handful of variables, and that what remains is noise.")]

# ------------------------------------------------------------ results
def cr_rows(cr):
    rows = [["Class", "Precision", "Recall", "F1-score", "Support"]]
    for k in ["Stayed", "Left"]:
        rows.append([k, f"{cr[k]['precision']:.2f}", f"{cr[k]['recall']:.2f}", f"{cr[k]['f1-score']:.2f}", f"{int(cr[k]['support'])}"])
    rows.append(["Accuracy", "", "", f"{cr['accuracy']:.2f}", f"{int(cr['macro avg']['support'])}"])
    rows.append(["Macro average", f"{cr['macro avg']['precision']:.2f}", f"{cr['macro avg']['recall']:.2f}", f"{cr['macro avg']['f1-score']:.2f}", f"{int(cr['macro avg']['support'])}"])
    rows.append(["Weighted average", f"{cr['weighted avg']['precision']:.2f}", f"{cr['weighted avg']['recall']:.2f}", f"{cr['weighted avg']['f1-score']:.2f}", f"{int(cr['weighted avg']['support'])}"])
    return rows

S += [PageBreak(), P("6. Results evaluation (test set)", h1), P("6.1 Classification reports and confusion matrices", h2),
      P(f"All results use the {nte:,} test drivers that the models never saw ({int(T[B]['tp'] + T[B]['fn'])} who left and {int(T[B]['tn'] + T[B]['fp'])} who stayed), at the standard 0.5 probability cut-off. "
        f"'Left' is the positive class. First, the boosting model that had the best cross-validated AUC, <b>XGBoost</b>:"),
      table(cr_rows(CR[B]), colw=[4.2 * cm, 2.8 * cm, 2.8 * cm, 2.8 * cm, 2.8 * cm]), Spacer(1, 5),
      P("The bagging model, <b>Random Forest</b>:", bodyk),
      table(cr_rows(CR[F]), colw=[4.2 * cm, 2.8 * cm, 2.8 * cm, 2.8 * cm, 2.8 * cm]), Spacer(1, 5),
      P("The other boosting model, <b>Gradient Boosting</b>:", bodyk),
      table(cr_rows(CR[G]), colw=[4.2 * cm, 2.8 * cm, 2.8 * cm, 2.8 * cm, 2.8 * cm]), Spacer(1, 5),
      fig("figs/confusion.png", 15.4), P("Figure 10: Confusion matrices on the test set (rows = actual, columns = predicted).", cap),
      P(f"XGBoost correctly identifies {int(T[B]['tp'])} of the {int(T[B]['tp'] + T[B]['fn'])} leavers (recall {pct(T[B]['recall'], 0)}) and {int(T[B]['tn'])} of the {int(T[B]['tn'] + T[B]['fp'])} stayers "
        f"(recall {pct(T[B]['rec_stay'], 0)}). When it says a driver will leave it is right {pct(T[B]['precision'], 0)} of the time; when it says a driver will stay it is right only {pct(T[B]['prec_stay'], 0)} of the time. "
        f"Random Forest leans the other way: it catches more leavers ({pct(T[F]['recall'], 0)}) but fewer stayers ({pct(T[F]['rec_stay'], 0)}). "
        f"All three ensembles land at about 80% accuracy, well above the 68% you would get by predicting 'left' for everyone.")]

S += [P("6.2 ROC AUC curve", h2),
      Table([[fig("figs/roc.png", 8.6), fig("figs/perm.png", 8.2)]], colWidths=[8.8 * cm, 8.4 * cm]),
      P("Figure 11: ROC curves of all models (left); permutation importance of the best model (right).", cap),
      P(f"The ROC curve shows how well each model ranks drivers by risk, whatever cut-off is chosen. The areas under the curves are <b>{T[G]['auc']:.3f}</b> (Gradient Boosting), <b>{T[B]['auc']:.3f}</b> (XGBoost) "
        f"and <b>{T[F]['auc']:.3f}</b> (Random Forest). An AUC of 0.90 means that if we pick one driver who left and one who stayed at random, the model gives the leaver the higher risk score about 90% of the time. "
        f"That is a strong result for a business problem with human behaviour at its core. The logistic regression baseline reaches {T[L]['auc']:.3f}, so the non-linear ensembles add about five points of AUC. "
        f"The three ensemble curves lie on top of each other and bow well above the diagonal; because the test set holds only {nte} drivers, the 95% bootstrap intervals are wide "
        f"(XGBoost {T[B]['auc_ci'][0]:.3f} to {T[B]['auc_ci'][1]:.3f}) and overlap, so no ensemble can be called a clear winner.")]

rows = [["Model", "CV AUC", "Test AUC (95% CI)", "Accuracy", "Left: precision", "Left: recall", "Stayed: recall"]]
for n in [F, G, B, L]:
    e = T[n]; rows.append([n, f"{TU[n]['cv_auc']:.3f}", f"{e['auc']:.3f} ({e['auc_ci'][0]:.2f}-{e['auc_ci'][1]:.2f})", f"{e['acc']:.3f}", f"{e['precision']:.3f}", f"{e['recall']:.3f}", f"{e['rec_stay']:.3f}"])
S += [P("6.3 Model comparison", h2),
      table(rows, colw=[3.8 * cm, 1.7 * cm, 3.4 * cm, 1.8 * cm, 2.2 * cm, 2.0 * cm, 2.1 * cm], font=7.4), Spacer(1, 4),
      P("Random Forest is the bagging model and Gradient Boosting and XGBoost are the boosting models. Gradient Boosting has the best test AUC and XGBoost the best cross-validated AUC; "
        "the differences (0.005 to 0.01) are far smaller than the uncertainty. <b>XGBoost is chosen as the headline model</b> because its cross-validated AUC is highest, it was the fastest to tune "
        "(about 16 seconds against 38 for the others) and and its settings are easy to adjust.")]

rows = [["Model", "Setting", "Test AUC", "Left: recall", "Stayed: recall", "F1 (Left)"]]
for n in [F, G, B]:
    for lab, e in [("Default settings, no SMOTE", DF[n]), ("Tuned, no SMOTE", NS[n]), ("Tuned + SMOTE-NC (final)", T[n])]:
        rows.append([n if lab.startswith("Default") else "", lab, f"{e['auc']:.3f}", f"{e['recall']:.3f}", f"{e['rec_stay']:.3f}", f"{e['f1']:.3f}"])
S += [P("6.4 What tuning and imbalance treatment achieved", h2), table(rows, colw=[3.3 * cm, 5.2 * cm, 2.1 * cm, 2.1 * cm, 2.4 * cm, 1.9 * cm], left=(0, 1), font=7.4), Spacer(1, 4),
      P("<b>Class imbalance.</b> Oversampling does what it should for the minority class: recall for stayers rises from about 0.67-0.72 without SMOTE to 0.80-0.86 with it, "
        "so the model is better at spotting drivers who will stay. The price is lower recall for leavers (0.91-0.94 down to 0.76-0.82), and since leavers are two thirds of the data, "
        "overall F1 for the 'left' class falls by 0.04 to 0.06 and AUC is unchanged (about 0.90 either way). This is not a failure: with a 68/32 split the imbalance is mild, and which setting is better depends on "
        "what matters more. If the goal is to avoid missing leavers, run without SMOTE or lower the decision cut-off; if the aim is a balanced view of both outcomes, keep SMOTE-NC. "
        "<b>Tuning</b> changes AUC by about 0.01 or less relative to default settings, a sign that these models were already close to the limit of what the data can say."),
      P("6.5 What drives the predictions", h2), fig("figs/importance.png", 15.4),
      P("Figure 12: Feature importances of the tuned Random Forest and XGBoost models.", cap)]
pi = R["perm_imp"]
S += [P(f"Both models agree on the leaders. For XGBoost the latest <b>quarterly rating</b> is the top feature, followed by <b>joining year</b>, the <b>share of months with no business</b> and <b>average monthly business</b>. "
        f"Random Forest ranks joining year first and rating second, then average business, no-business share, income and age. Permutation importance on the test set (right of Figure 11) tells the same story: shuffling joining year costs {pi.loc['join_year', 'mean']:.2f} of AUC, rating "
        f"{pi.loc['Rating', 'mean']:.2f}, share of no-business months {pi.loc['zero_biz_share', 'mean']:.2f} and average business {pi.loc['TBV_mean', 'mean']:.2f}, while every individual city dummy costs less than 0.01. "
        f"The engineered flags add almost nothing once the latest rating is known: without them the AUC is {R['noflag_eval']['auc']:.3f} versus {T[B]['auc']:.3f} with them. "
        f"Gender and education, which showed no pattern in the EDA, rank low, as expected.")]

# ------------------------------------------------------------ insights
S += [P("7. Actionable insights and recommendations", h1), P("7.1 What the analysis says", h2),
      bullets([
          f"<b>Attrition is very high:</b> {tp_[1]:.0f}% of drivers in the data have left, and leavers are spread evenly across 2019 and 2020. Churn is a steady leak, not a single event.",
          f"<b>Ratings are the early-warning signal.</b> {rt[1]:.0f}% of drivers with the lowest rating left, but only {rt[4]:.0f}% of those with rating 4, and the rating is the top feature in the XGBoost model. "
          f"{R['rating_counts_driver'][1] / ndr * 100:.0f}% of drivers sit at rating 1.",
          f"<b>Drivers who are not getting business leave.</b> Leavers had no business in a median {mbt.loc[1, 'zero_biz_share'] * 100:.0f}% of their months, versus {mbt.loc[0, 'zero_biz_share'] * 100:.0f}% for stayers. "
          f"Only the top quarter by average monthly business is relatively safe ({tb[3]:.0f}% left); the other three quarters leave at {min(tb[:3]):.0f}-{max(tb[:3]):.0f}%.",
          f"<b>Income and grade matter, and almost nobody gets a raise.</b> Attrition is {ib[0]:.0f}% in the lowest income quartile and {ib[3]:.0f}% in the highest. Only {R['flag_counts']['income_up']} of {ndr:,} drivers "
          f"({R['flag_counts']['income_up'] / ndr * 100:.1f}%) ever saw their income rise, and only {R['flag_attr']['income_up'][0]:.0f}% of them left.",
          f"<b>Recent cohorts are the least loyal.</b> {ry[2018]:.0f}% of 2018 joiners and {ry[2019]:.0f}% of 2019 joiners left, against {ry[2014]:.0f}% of 2014 joiners.",
          f"<b>Cities differ:</b> from {R['city_rate_min'][1]:.0f}% ({R['city_rate_min'][0]}) to {R['city_rate_max'][1]:.0f}% ({R['city_rate_max'][0]}).",
          "<b>Who the driver is hardly matters:</b> gender, education and age show little relation to leaving."]),
      P("7.2 Recommendations for Ola", h2),
      bullets([
          f"<b>Use the model as a monthly risk list.</b> Score every active driver (test AUC about 0.90) and send the top-risk group to the retention team first. At the 0.5 cut-off roughly nine in ten flagged drivers would in fact leave "
          f"(precision {pct(T[B]['precision'], 0)}); Ola can lower the cut-off to widen the net if the team has capacity.",
          "<b>Act on low ratings quickly.</b> Treat a rating of 1 (or a fall in rating) as a trigger for outreach: coaching, a conversation about earnings, or support for the driver's vehicle. "
          "Ratings are the most predictive and the most actionable of the signals.",
          "<b>Fix the zero-business months.</b> Flag drivers with two or more months of no business and help them get trips: better demand matching, allocation of rides to idle drivers, or a guaranteed minimum for the first months.",
          f"<b>Introduce earnings-linked incentives and visible promotion paths.</b> Income and grade are almost static for the vast majority of drivers, and the few who were promoted rarely left. "
          f"A pilot of milestone bonuses or faster grade progression, compared with a control group, would show whether this causes better retention.",
          "<b>Look after new joiners.</b> Add an onboarding plan and a check-in at 60 and 90 days for each new cohort, because recent joiners show the highest attrition.",
          f"<b>Look into the extreme cities.</b> Review local conditions (pricing, competitor activity, rider demand, incentives) in the cities with the highest attrition ({cr_city.index[-1]}, {cr_city.index[-2]}, {cr_city.index[-3]}) and learn from the best ones ({cr_city.index[0]}, {cr_city.index[1]}).",
          "<b>Do not use gender or age to decide who gets retention offers.</b> They carry no predictive value here, and using them would raise fairness concerns."]),
      P("7.3 Limits of this analysis and next steps", h2),
      bullets([
          "<b>Association is not causation.</b> A rising rating or a promotion may be the result of staying longer, not the cause of staying. The effect of incentives needs a controlled pilot.",
          "<b>Observation window.</b> Only 2019-2020 is visible, so joining-year effects mix real cohort differences with the fact that recent joiners have had less time to leave. A survival-analysis model (time to leaving) would handle this properly.",
          f"<b>Small samples.</b> There are {ndr:,} drivers and {nte} in the test set, so AUC differences below about 0.02 are noise. Re-validate on new months before deployment.",
          "<b>Data quality.</b> Rows before the joining date, a rating scale that stops at 4 and unexplained zero-business months should be checked with the data owners.",
          "<b>Richer data would help:</b> trip counts and hours online, cancellations and complaints, earnings per hour, rival-platform incentives, and fuel or vehicle costs. "
          "Monitor drift monthly and retrain every quarter."])]

S2, i = [], 0
while i < len(S):
    nxt = S[i + 1] if i + 1 < len(S) else None
    nn = S[i + 2] if i + 2 < len(S) else None
    if (isinstance(S[i], Paragraph) and S[i].style.name == "h2" and isinstance(nxt, (Image, Table)) and isinstance(nn, Paragraph) and nn.style.name == "cap"):
        S2.append(KeepTogether([S[i], nxt, nn])); i += 3
    elif isinstance(S[i], (Image, Table)) and isinstance(nxt, Paragraph) and nxt.style.name == "cap":
        S2.append(KeepTogether([S[i], nxt])); i += 2
    else:
        S2.append(S[i]); i += 1
doc.build(S2)
print("built", OUT)
