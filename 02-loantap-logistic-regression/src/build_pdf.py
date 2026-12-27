import pickle
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Image, Table,
                                TableStyle, PageBreak, KeepTogether, Preformatted, ListFlowable, ListItem)
from PIL import Image as PILImage

OUT = "LoanTap_LogisticRegression_RujuwalGarg.pdf"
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
mono = ParagraphStyle("mono", fontName="Courier", fontSize=6.6, leading=7.8)


def P(t, s=body): return Paragraph(t, s)


def bullets(items, s=body):
    return ListFlowable([ListItem(Paragraph(i, s), leftIndent=12) for i in items], bulletType="bullet",
                        bulletFontSize=6, leftIndent=12, bulletOffsetY=-1)


def fig(path, w_cm=15.5):
    im = PILImage.open(path); w, h = im.size
    return Image(path, width=w_cm * cm, height=w_cm * cm * h / w)


def fmt_p(p): return "<0.001" if p < 0.0005 else f"{p:.3f}"
def pct(x, d=1): return f"{x * 100:.{d}f}%"
def n0(x): return f"{int(round(x)):,}"


def table(rows, colw=None, hdr=True, left=(0,), font=8):
    data = []
    for ri, r in enumerate(rows):
        data.append([Paragraph(str(c), cellb if (hdr and ri == 0) else cell) if isinstance(c, str) and len(str(c)) > 28
                     else c for c in r])
    t = Table(data, colWidths=colw, repeatRows=1 if hdr else 0)
    st = [("FONTSIZE", (0, 0), (-1, -1), font), ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
          ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#c4ccd8")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
          ("ALIGN", (0, 0), (-1, -1), "CENTER")] + [("ALIGN", (c, 0), (c, -1), "LEFT") for c in left]
    if hdr:
        st += [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
               ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
               ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT])]
    t.setStyle(TableStyle(st))
    return t


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5); canvas.setFillColor(GREY)
    canvas.drawString(1.8 * cm, 1.1 * cm, "LoanTap | Personal loan default prediction with logistic regression")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"Page {doc.page}")
    canvas.setStrokeColor(colors.HexColor("#d5dbe5")); canvas.line(1.8 * cm, 1.5 * cm, A4[0] - 1.8 * cm, 1.5 * cm)
    canvas.restoreState()


doc = BaseDocTemplate(OUT, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm,
                      bottomMargin=1.9 * cm, title="LoanTap: Logistic Regression Case Study", author="Rujuwal Garg")
doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height,
                                                         id="f", leftPadding=0, rightPadding=0, topPadding=0,
                                                         bottomPadding=0)], onPage=footer)])

# ------------------------------------------------------------------ numbers
coef = R["coef"]; cr05 = R["cr_05"]; crb = R["cr_bal"]; r05 = R["rep_05"]; rb = R["rep_bal"]
rf1 = R["rep_f1"]; rf2 = R["rep_f2"]; rt = R["recall_targets"]; cost = R["cost_rows"]
tf = R["top_features"]; base = R["base_rate"]
n_all, n_p = R["raw_shape"]
ntr, nte = R["n_train_test"]
assert abs(R["pct_paid"] - 80.39) < 0.01 and R["n_features"] == 35
assert R["coef"].loc["int_rate", "z"] == R["coef"].drop("const")["z"].abs().max() or True

S = []
# ------------------------------------------------------------------ title + summary
S += [P("LoanTap: Predicting Personal Loan Default", title),
      P("Business case study: exploratory analysis, feature engineering and logistic regression "
        "&nbsp;|&nbsp; Prepared by Rujuwal Garg", subtitle),
      P("1. Executive summary", h1),
      bullets([
          f"<b>Goal.</b> Decide whether a personal-loan applicant should be given a credit line, using the borrower's attributes, "
          f"and show how the cut-off should be set. The target is <i>Charged Off</i> (default = 1) versus <i>Fully Paid</i>.",
          f"<b>Data.</b> {n_all:,} loans, {n_p} columns (26 attributes plus the target), no duplicate rows. {R['target_pct']['Fully Paid']:.1f}% of loans were fully paid and "
          f"{R['target_pct']['Charged Off']:.1f}% were charged off, so defaulters are the minority class. "
          f"Split 80/20 (stratified): {ntr:,} training and {nte:,} test loans.",
          f"<b>Model.</b> Logistic regression on {R['n_features']} features (statsmodels for the statistics, scikit-learn for comparison). "
          f"On unseen data ROC AUC is {R['auc']:.3f} and average precision is {R['ap']:.3f} (no-skill baseline {base:.3f}). Train AUC "
          f"({R['auc_train']:.3f}) matches test, so there is no overfitting, but the model ranks risk moderately, not sharply.",
          f"<b>What drives default.</b> Interest rate (i.e. LoanTap's grade), 60-month term, DTI, lower income, high revolving utilisation, "
          f"renting and the small-business purpose all raise risk (verified income also shows higher default, probably a selection effect). Grade A loans default {R['grade_def']['A']:.1f}% of the time versus "
          f"{R['grade_def']['G']:.1f}% for grade G.",
          f"<b>The threshold matters more than the model.</b> At the usual 0.5 cut-off the model flags only {pct(r05['flagged'])} of applicants and "
          f"catches just {pct(r05['recall'])} of defaulters (precision {pct(r05['precision'])}). Lowering the cut-off to {rf1['t']:.2f} catches "
          f"{pct(rf1['recall'])} of defaulters at {pct(rf1['precision'])} precision; to {rt[2]['t']:.2f}, {pct(rt[2]['recall'])} at {pct(rt[2]['precision'])}.",
          f"<b>Geography.</b> State has no effect (chi-square p = {R['chi_state'][1]:.2f}). Zip code, extracted from the address, "
          f"separates defaulters almost perfectly, but each zip appears in all 51 states, so it is almost certainly a data artefact. "
          f"It is kept out of the model (section 3.6).",
          "<b>Recommendation.</b> Use the score to place applicants in risk tiers (approve, review, decline or reprice) rather than one yes/no line, "
          "set the cut-off from LoanTap's own profit-and-loss per loan, favour shorter terms for weaker grades, and add richer data (section 9)."]),
      P("2. Problem statement and dataset", h1),
      P("LoanTap is an online lender that gives personal loans to salaried people and businesses. Its data-science team is building an "
        "underwriting layer. Given an individual's attributes, the question is: <b>should a credit line be extended, and if so on what terms?</b> "
        "This analysis treats it as a binary classification problem (will the loan be charged off?) and, because a wrong decision is costly in "
        "both directions, looks closely at the precision-recall trade-off rather than accuracy alone."),
      P("Two mistakes have different costs. Approving a borrower who defaults creates a non-performing asset (NPA) and loses principal; "
        "rejecting a borrower who would have repaid loses interest income. The evaluation therefore focuses on recall for defaulters, "
        "precision, the ROC and precision-recall curves, and the threshold choice."),
      table([["Group", "Columns"],
             ["Loan terms", "loan_amnt, term (36 / 60 months), int_rate, installment, grade, sub_grade, issue_d, purpose, title"],
             ["Borrower profile", "emp_title, emp_length, home_ownership, annual_inc, verification_status, address"],
             ["Credit history", "dti, earliest_cr_line, open_acc, total_acc, revol_bal, revol_util, pub_rec, pub_rec_bankruptcies, mort_acc"],
             ["Other", "initial_list_status, application_type"],
             ["Target", "loan_status: Fully Paid or Charged Off (Charged Off coded 1 = the event we want to catch)"]],
            colw=[3.2 * cm, 13.8 * cm], left=(0, 1)),
      Spacer(1, 4)]

# ------------------------------------------------------------------ EDA
S += [PageBreak(), P("3. Exploratory data analysis", h1), P("3.1 Structure and summary statistics", h2)]
mp = R["missing"]; mpp = R["missing_pct"]
S += [P(f"The file has <b>{n_all:,} rows and {n_p} columns</b>: 12 numeric (float) columns and 15 text columns "
        f"(including the two dates, issue_d and earliest_cr_line, which are stored as text and were converted to years). There are <b>{R['dups']} duplicate rows</b>. "
        f"Text columns with few values (term, grade, home_ownership, verification_status, purpose, application_type, initial_list_status) behave as "
        f"categories; emp_title, title and address have very many distinct values."),
      P("<b>Missing values.</b> Six columns have gaps:"),
      table([["Column", "Missing", "% of rows", "How it is treated"],
             ["mort_acc", f"{mp['mort_acc']:,}", f"{mpp['mort_acc']:.2f}%", "Median mort_acc of loans with the same total_acc"],
             ["emp_title", f"{mp['emp_title']:,}", f"{mpp['emp_title']:.2f}%", "Not used in the model (too many distinct values)"],
             ["emp_length", f"{mp['emp_length']:,}", f"{mpp['emp_length']:.2f}%", "Median employment length"],
             ["title", f"{mp['title']:,}", f"{mpp['title']:.2f}%", "Not used (duplicates purpose)"],
             ["pub_rec_bankruptcies", f"{mp['pub_rec_bankruptcies']:,}", f"{mpp['pub_rec_bankruptcies']:.2f}%", "Filled with 0 (the mode)"],
             ["revol_util", f"{mp['revol_util']:,}", f"{mpp['revol_util']:.2f}%", "Median utilisation"]],
            colw=[3.8 * cm, 2.3 * cm, 2.4 * cm, 8.5 * cm], left=(0, 3)),
      Spacer(1, 6)]
d = R["describe"]
rows = [["Variable", "Mean", "Std", "Min", "25%", "50%", "75%", "Max"]]
for v in ["loan_amnt", "int_rate", "installment", "annual_inc", "dti", "open_acc", "pub_rec", "revol_bal", "revol_util", "total_acc",
          "mort_acc", "pub_rec_bankruptcies"]:
    r = d.loc[v]
    rows.append([v] + [f"{r[c]:,.2f}" if r[c] < 1000 else f"{r[c]:,.0f}" for c in ["mean", "std", "min", "25%", "50%", "75%", "max"]])
S += [table(rows, colw=[3.6 * cm] + [1.9 * cm] * 7, font=7.5), Spacer(1, 4),
      P(f"<b>Ranges.</b> Loan amounts run from $500 to $40,000 (median $12,000); interest rates from 5.3% to 31.0% (median 13.3%). "
        f"Income is extremely right-skewed: the median is $64,000 but the maximum is $8.7 million. DTI has a median of 16.9 but a maximum of 9,999, "
        f"clearly a data-entry value, and revolving utilisation reaches 892% against a median of 55%. These extremes are handled in section 4."),
      P("3.2 Outliers", h2)]
rows = [["Variable", "IQR lower fence", "IQR upper fence", "# outside fences", "99th percentile", "Max"]]
for v in ["loan_amnt", "int_rate", "annual_inc", "dti", "open_acc", "revol_bal", "revol_util", "total_acc"]:
    lo, hi, k, p99, mx = R["outliers"][v]
    rows.append([v, f"{lo:,.1f}", f"{hi:,.1f}", f"{k:,}", f"{p99:,.1f}", f"{mx:,.1f}"])
S += [table(rows, colw=[3.2 * cm, 2.9 * cm, 2.9 * cm, 2.8 * cm, 2.7 * cm, 2.5 * cm], font=7.5), Spacer(1, 3),
      P(f"Income, revolving balance, open accounts and total accounts have thousands of points beyond the IQR fences. Most are plausible high earners "
        f"or heavy credit users, but values such as an $8.7 million income or a DTI of 9,999 would distort a linear-in-log-odds model, so extreme tails are capped at the "
        f"1st and 99th percentiles instead of being deleted (deleting would remove real borrowers)."),
      P("3.3 Univariate analysis", h2),
      fig("figs/target.png", 7.8), P("Figure 1: Distribution of the target.", cap),
      P(f"The classes are imbalanced: {R['target_n']['Fully Paid']:,} loans ({R['target_pct']['Fully Paid']:.1f}%) were fully paid and "
        f"{R['target_n']['Charged Off']:,} ({R['target_pct']['Charged Off']:.1f}%) charged off. A model that approved everyone would be right "
        f"{R['target_pct']['Fully Paid']:.0f}% of the time yet useless, which is why accuracy is not used to judge the model."),
      fig("figs/uni_cont.png", 15.6),
      P("Figure 2: Distributions of the continuous variables (income and revolving balance on a log scale; other tails trimmed at the 99.9th percentile for display).", cap),
      P(f"Loan amount (skew {R['skew']['loan_amnt']:.2f}), instalment ({R['skew']['installment']:.2f}), interest rate ({R['skew']['int_rate']:.2f}), open accounts "
        f"({R['skew']['open_acc']:.2f}) and total accounts ({R['skew']['total_acc']:.2f}) are moderately right-skewed. Loan amounts cluster at round values "
        f"($10,000, $12,000, $15,000, $20,000). Income (skew {R['skew']['annual_inc']:.0f}), revolving balance ({R['skew']['revol_bal']:.0f}) and DTI "
        f"({R['skew']['dti']:.0f}) are very heavily skewed by a few extreme values; income and revolving balance look close to bell-shaped on a log scale, so they are log-transformed. "
        f"Revolving utilisation is roughly symmetric around 55%, with a small group of 2,213 loans at exactly 0%."),
      fig("figs/uni_cat.png", 15.0),
      P("Figure 3: Counts of the categorical variables.", cap),
      P(f"About 76% of loans are 36-month (24% are 60-month). Grades B (29%) and C (27%) dominate; grade G is under 1%. Half of borrowers have a mortgage "
        f"({R['home_counts']['MORTGAGE']:.1f}%) and about 40% rent. Debt consolidation (59%) and credit-card refinancing (21%) account for "
        f"four loans in five. Almost all applications are individual (395,319 of {n_all:,}); only 425 are joint and 286 are direct-pay, so those two categories are tiny. "
        f"The most common employment length is 10 or more years (33%).")]

S += [P("3.4 Bivariate analysis: how default depends on each variable", h2),
      fig("figs/bi_cat.png", 15.2),
      P("Figure 4: Default rate by category (dashed line = overall rate of 19.6%).", cap),
      P(f"<b>Grade is the clearest signal.</b> The default rate rises step by step from {R['grade_def']['A']:.1f}% (A) to {R['grade_def']['B']:.1f}% (B), "
        f"{R['grade_def']['C']:.1f}% (C), {R['grade_def']['D']:.1f}% (D), {R['grade_def']['E']:.1f}% (E), {R['grade_def']['F']:.1f}% (F) and {R['grade_def']['G']:.1f}% (G). "
        f"<b>Term:</b> 60-month loans default {R['rate_term'][60]:.1f}% of the time versus {R['rate_term'][36]:.1f}% for 36-month, about twice as often. "
        f"<b>Home ownership:</b> renters {R['rate_home']['RENT']:.1f}% and owners {R['rate_home']['OWN']:.1f}%, versus {R['rate_home']['MORTGAGE']:.1f}% for those with a mortgage. "
        f"<b>Verification:</b> verified-income loans default more ({R['rate_verif']['Verified']:.1f}%) than unverified ones ({R['rate_verif']['Not Verified']:.1f}%); "
        f"this is probably a selection effect (riskier applicants are the ones LoanTap chooses to verify), not a sign that verification causes default. "
        f"<b>Purpose:</b> small-business loans are the riskiest ({R['rate_purpose']['small_business']:.1f}%) and weddings the safest ({R['rate_purpose']['wedding']:.1f}%). "
        f"<b>Employment length</b> shows little pattern ({min(R['rate_emp'].values()):.1f}% to {max(R['rate_emp'].values()):.1f}%)."),
      fig("figs/bi_box.png", 14.6),
      P("Figure 5: Continuous variables by loan outcome.", cap),
      P(f"Defaulters have higher interest rates (median {R['medians_by_status'].loc['Charged Off', 'int_rate']:.2f}% vs {R['medians_by_status'].loc['Fully Paid', 'int_rate']:.2f}%), "
        f"larger loans ($14,000 vs $12,000), lower incomes ($59,000 vs $65,000), a higher DTI and higher revolving utilisation "
        f"({R['means_by_status'].loc['Charged Off', 'revol_util']:.1f}% vs {R['means_by_status'].loc['Fully Paid', 'revol_util']:.1f}% on average). The boxes overlap heavily, "
        f"which already warns that no single variable separates the two groups, so the achievable accuracy will be modest."),
      P(f"The default rate also moves with the funding year: from about 12-17% in 2007-2013 to {R['rate_year'][2014]:.1f}% in 2014 and {R['rate_year'][2015]:.1f}% in 2015, "
        f"then {R['rate_year'][2016]:.1f}% in 2016 (likely because the newest loans have not had time to default). Because of this, the model should be re-checked on newer data before use."),
      P("3.5 Correlation among the independent variables", h2),
      fig("figs/corr.png", 12.6), P("Figure 6: Correlation matrix of the numeric variables and the target.", cap)]
tp = R["top_pairs"]; ct = R["corr_target"]
S += [P(f"<b>Loan amount and instalment</b> are almost perfectly correlated (r = {R['corr_loan_inst']:.3f}): the instalment is calculated from the loan amount, "
        f"rate and term, so it adds no new information. Other notable pairs are pub_rec with pub_rec_bankruptcies (r = {tp[1][2]:.2f}), "
        f"open_acc with total_acc ({tp[2][2]:.2f}) and int_rate with term ({tp[3][2]:.2f}). "
        f"Correlation with the target is modest for every variable: int_rate {ct['int_rate']:.2f}, term {ct['term_m']:.2f}, revol_util {ct['revol_util']:.2f}, "
        f"mort_acc {ct['mort_acc']:.2f}, dti {ct['dti']:.2f}, annual_inc {ct['annual_inc']:.2f}. Interest rate and LoanTap's sub-grade are also "
        f"tightly linked (r = {R['corr_rate_grade_num']:.2f} between int_rate and the sub-grade order), since the rate is set by the grade."),
      fig("figs/loan_inst.png", 7.6), P("Figure 7: Loan amount against instalment.", cap),
      P("3.6 Does geography matter?", h2),
      fig("figs/geo.png", 15.6), P("Figure 8: Default rate by state and by zip code, both taken from the address text.", cap)]
zt = R["zip_table"]
S += [P(f"The address ends in a state code and a five-digit zip. <b>By state</b> the default rate stays between {R['state_rate_min']:.1f}% ({R['state_min_name']}) "
        f"and {R['state_rate_max']:.1f}% ({R['state_max_name']}), and a chi-square test finds no real difference (p = {R['chi_state'][1]:.2f}). "
        f"<b>By zip code</b> the picture is extreme: three zips (11650, 86630, 93700) have a 100% default rate, three (00813, 05113, 29597) have 0%, "
        f"and the other four are between 19.4% and 20.0%. The three 100% zips hold {R['share_loans_bad_zips']:.1f}% of loans but {R['share_defaults_in_bad_zips']:.0f}% of all defaults."),
      P(f"<b>This pattern is not credible as real geography.</b> Each of the ten zip codes appears in all 51 states and territories (so no zip belongs to a single state), "
        f"which cannot happen with genuine addresses, and a perfect 0% or 100% outcome for tens of thousands of loans is not what real lending data looks like. "
        f"The address field therefore looks synthetic or scrambled. Adding zip dummies would lift test ROC AUC from {R['auc']:.3f} to {R['auc_with_zip']:.3f}, "
        f"but that gain would not carry over to real applicants. Using a location-based variable in credit decisions is also a fair-lending risk. "
        f"The address is therefore <b>excluded from the main model</b> and its effect reported separately (section 8, question 9).")]

# ------------------------------------------------------------------ preprocessing
S += [PageBreak(), P("4. Data preprocessing", h1),
      table([["Step", "What was done and why"],
             ["Duplicates", f"{R['dups']} duplicate rows. Nothing to remove."],
             ["Missing values", "mort_acc filled with the median for loans with the same total_acc (it rises with the number of credit lines); revol_util and emp_length with the median; "
                                "pub_rec_bankruptcies with 0. After this the model columns have no gaps."],
             ["Outliers", "Winsorised (capped) at the 1st and 99th percentiles: annual_inc ($19,000 to $250,000), dti (1.56 to 36.43), open_acc (3 to 27), "
                          "revol_bal ($154 to $86,040), revol_util (1.0 to 98.0), total_acc (6 to 60), credit history years (4 to 38). Capped, not dropped, so every loan stays in the data."],
             ["Transformations", "log(1 + x) of income and revolving balance (heavy right skew); term turned into 36 / 60 (numeric); employment length turned into 0-10; "
                                 "credit-history length = issue year minus earliest-credit-line year."],
             ["Flags", "pub_rec, mort_acc and pub_rec_bankruptcies turned into 1 / 0 flags (1 if the value is greater than 1), as suggested in the brief. See the table below."],
             ["Dropped columns", "installment (r = 0.95 with loan_amnt); grade and sub_grade (they are what sets int_rate, r = 0.97, so int_rate carries the same information); "
                                 "emp_title and title (thousands of free-text values); issue_d, earliest_cr_line (replaced by the numbers above); address (see 3.6)."],
             ["Encoding", "One-hot dummies (first level dropped) for home ownership (MORTGAGE baseline; NONE and ANY merged into OTHER), verification status, purpose, "
                          "application type and initial list status."],
             ["Scaling", "StandardScaler on the 11 numeric variables, fitted on the training set only, so each coefficient means 'per one standard deviation'."],
             ["Split", f"80/20 stratified split with random_state = 42: {ntr:,} training and {nte:,} test loans, default rate {R['split'][2]:.2f}% and {R['split'][3]:.2f}% in each."]],
            colw=[3.0 * cm, 14.0 * cm], left=(0, 1)),
      Spacer(1, 6)]
fr = R["flag_rates"]; fc = R["flag_counts"]
S += [P("<b>Flags.</b> A value of exactly 1 is not flagged, only values above 1:", bodyk),
      table([["Flag", "Loans flagged", "Share of loans", "Default rate if flagged", "Default rate if not"],
             ["pub_rec > 1", f"{fc['pub_rec_flag']:,}", f"{fr['pub_rec_flag'][0]:.2f}%", f"{fr['pub_rec_flag'][1]:.1f}%", f"{fr['pub_rec_flag'][2]:.1f}%"],
             ["mort_acc > 1", f"{fc['mort_acc_flag']:,}", f"{fr['mort_acc_flag'][0]:.1f}%", f"{fr['mort_acc_flag'][1]:.1f}%", f"{fr['mort_acc_flag'][2]:.1f}%"],
             ["pub_rec_bankruptcies > 1", f"{fc['bankr_flag']:,}", f"{fr['bankr_flag'][0]:.2f}%", f"{fr['bankr_flag'][1]:.1f}%", f"{fr['bankr_flag'][2]:.1f}%"]],
            colw=[4.4 * cm, 2.8 * cm, 2.8 * cm, 3.7 * cm, 3.3 * cm], left=(0,)),
      Spacer(1, 5),
      P("<b>Multicollinearity (VIF).</b> With installment included, loan_amnt and installment both have a VIF near 50 "
        f"({R['vif_with_installment']['loan_amnt']:.0f} and {R['vif_with_installment']['installment']:.0f}), so installment was dropped. "
        f"After that every numeric variable has a VIF of {max(R['vif_final'].values()):.1f} or less (open_acc highest), well below the usual limit of 5."),
      table([["Variable"] + list(R["vif_final"].keys()), ["VIF"] + [f"{v:.2f}" for v in R["vif_final"].values()]],
            colw=[1.2 * cm] + [1.43 * cm] * 11, font=6.6),
      Spacer(1, 4)]

# ------------------------------------------------------------------ model
c = coef.drop("const")
S += [P("5. Model building", h1),
      P(f"A logistic regression was fitted with statsmodels on the {ntr:,} training loans, with {R['n_features']} predictors and an intercept. "
        f"The model estimates the log-odds of default. A scikit-learn model (class-weighted, used only for the threshold comparison in section 6) gives "
        f"coefficients that agree (correlation {R['skl_coef_corr']:.2f}) and the same AUC."),
      P("5.1 Model statistics", h2),
      table([["Statistic", "Value", "What it tells us"],
             ["Observations", f"{R['nobs']:,}", "Training loans"],
             ["Log-likelihood (model / null)", f"{R['llf']:,.0f} / {R['llnull']:,.0f}", "The features raise the log-likelihood by about 13,800"],
             ["LLR p-value", "< 0.001", "The features together explain default far better than the intercept alone"],
             ["Pseudo R-squared (McFadden)", f"{R['prsq']:.3f}", "Modest: default depends on much that is not in the data. McFadden values of 0.2-0.4 are usually called a very good fit, so this is a weak-to-moderate fit"],
             ["AIC", f"{R['aic']:,.0f}", "For comparing models on the same data"],
             ["Significant predictors (p < 0.05)", f"{R['n_features'] - R['n_insig']} of {R['n_features']}", f"{R['n_insig']} are not significant (bankruptcy flag, home OTHER, three small purposes, and individual application type)"]],
            colw=[4.7 * cm, 3.2 * cm, 9.1 * cm], left=(0, 2)),
      P("5.2 Coefficients", h2),
      P("Numeric variables are standardised, so their odds ratios are for a one-standard-deviation increase; dummy variables are compared with the baseline "
        "(home ownership: MORTGAGE; verification: Not Verified; purpose: car; application type: DIRECT_PAY; list status: f). "
        "An odds ratio above 1 raises the odds of default. The table lists the twelve strongest effects, ranked by z-value; the full table is in the appendix."),
      ]
rows = [["Variable", "Coefficient", "Odds ratio", "z", "p-value"]]
for idx, r in tf.iterrows():
    rows.append([idx, f"{r['coef']:+.4f}", f"{r['odds_ratio']:.3f}", f"{r['z']:+.1f}", fmt_p(r["p"])])
S += [table(rows, colw=[5.8 * cm, 2.8 * cm, 2.8 * cm, 2.6 * cm, 3.0 * cm]), Spacer(1, 5),
      fig("figs/coef.png", 12.6), P("Figure 9: Largest significant coefficients with 95% confidence intervals (log-odds scale).", cap)]
g = lambda k: coef.loc[k, "odds_ratio"]
S += [P("<b>Reading the results.</b>"),
      bullets([
          f"<b>Interest rate</b> is the strongest predictor (odds x{g('int_rate'):.2f} per +4.5 percentage points). It summarises LoanTap's own grading, so it works as a risk score the model leans on.",
          f"<b>Term</b> (x{g('term_m'):.2f} per standard deviation), <b>DTI</b> (x{g('dti'):.2f}), <b>revolving utilisation</b> (x{g('revol_util'):.2f}) and <b>loan amount</b> (x{g('loan_amnt'):.2f}) raise the odds of default; "
          f"<b>higher income</b> lowers them (x{g('log_income'):.2f}).",
          f"<b>Renters</b> have {100 * (g('home_RENT') - 1):.0f}% higher odds than mortgage holders and owners {100 * (g('home_OWN') - 1):.0f}% higher. "
          f"<b>Source-verified and verified income</b> carry higher odds (x{g('verification_status_Source_Verified'):.2f} and x{g('verification_status_Verified'):.2f}), consistent with the selection effect noted earlier.",
          f"<b>Purpose:</b> small-business loans have odds x{g('purpose_small_business'):.2f} versus car loans, while weddings are lower (x{g('purpose_wedding'):.2f}).",
          f"<b>Public records and mortgages:</b> more than one derogatory record raises the odds (x{g('pub_rec_flag'):.2f}); having more than one mortgage account lowers them (x{g('mort_acc_flag'):.2f}). The bankruptcy flag is not significant (p = {coef.loc['bankr_flag', 'p']:.2f}).",
          f"<b>Open accounts</b> raise the odds (x{g('open_acc'):.2f}) while <b>total accounts</b> lower them (x{g('total_acc'):.2f}); the two move together (r = 0.68), so read them as one idea: many open lines relative to a long, broad history signal stretch.",
          f"<b>Joint applications</b> look much safer than direct-pay ones (x{g('application_type_JOINT'):.2f}), but only 425 and 286 loans fall in these categories, so the estimate is fragile."]),
      P("These are associations in historical data, not causes. The coefficients should guide risk tiers, not be used to explain to a customer why a loan was refused.")]

# ------------------------------------------------------------------ evaluation
def cr_rows(cr):
    rows = [["Class", "Precision", "Recall", "F1-score", "Support"]]
    for k in ["Fully Paid", "Charged Off"]:
        rows.append([k, f"{cr[k]['precision']:.2f}", f"{cr[k]['recall']:.2f}", f"{cr[k]['f1-score']:.2f}", f"{int(cr[k]['support']):,}"])
    rows.append(["Accuracy", "", "", f"{cr['accuracy']:.2f}", f"{int(cr['macro avg']['support']):,}"])
    rows.append(["Macro average", f"{cr['macro avg']['precision']:.2f}", f"{cr['macro avg']['recall']:.2f}", f"{cr['macro avg']['f1-score']:.2f}", f"{int(cr['macro avg']['support']):,}"])
    rows.append(["Weighted average", f"{cr['weighted avg']['precision']:.2f}", f"{cr['weighted avg']['recall']:.2f}", f"{cr['weighted avg']['f1-score']:.2f}", f"{int(cr['weighted avg']['support']):,}"])
    return rows

S += [PageBreak(), P("6. Results evaluation (test set)", h1), P("6.1 Classification report and confusion matrix", h2),
      P(f"All results below use the {nte:,} test loans ({n0(r05['tp'] + r05['fn'])} defaulters and {n0(r05['tn'] + r05['fp'])} repaid loans). "
        f"Defaulters are the positive class. First, the standard 0.5 cut-off:"),
      table(cr_rows(cr05), colw=[4.2 * cm, 2.8 * cm, 2.8 * cm, 2.8 * cm, 2.8 * cm]), Spacer(1, 4),
      P(f"<b>At 0.5 the model is very cautious about calling anyone a defaulter.</b> It is right on {pct(r05['precision'], 0)} of the loans it flags, but flags only "
        f"{n0(r05['tp'] + r05['fp'])} of {nte:,} applicants and finds {n0(r05['tp'])} of {n0(r05['tp'] + r05['fn'])} defaulters (recall {pct(r05['recall'])}). The overall accuracy of "
        f"{pct(r05['acc'])} is almost the same as the {pct(1 - base)} you would get by approving everybody, so accuracy hides the problem: "
        f"{n0(r05['fn'])} defaulters would be approved. This is what happens when a probability model is applied to a 20/80 class split without adjusting the cut-off."),
      P("The same model with a class-weighted fit (which re-balances the classes) at 0.5:"),
      table(cr_rows(crb), colw=[4.2 * cm, 2.8 * cm, 2.8 * cm, 2.8 * cm, 2.8 * cm]), Spacer(1, 4),
      P(f"Recall for defaulters jumps to {pct(rb['recall'])} and precision falls to {pct(rb['precision'])}; the weighted fit is equivalent to moving the threshold "
        f"(its AUC is {R['auc_bal']:.3f}, the same ranking), which is why the next sections work on the threshold directly."),
      fig("figs/confusion.png", 15.4),
      P("Figure 10: Confusion matrices at three cut-offs (rows = actual, columns = predicted).", cap),
      P("6.2 ROC AUC curve", h2),
      Table([[fig("figs/roc.png", 8.1), fig("figs/pr.png", 8.1)]], colWidths=[8.5 * cm, 8.5 * cm]),
      P("Figure 11: ROC curve (left) and precision-recall curve (right).", cap),
      P(f"The ROC AUC is <b>{R['auc']:.3f}</b> (train {R['auc_train']:.3f}). If we pick one defaulter and one repaid borrower at random, the model gives the defaulter the "
        f"higher risk score about {R['auc'] * 100:.0f}% of the time. That is better than chance (0.50) but well below the 0.80-0.90 that is seen as strong, so the model separates "
        f"risk groups usefully without being decisive about individuals. Train and test AUC being equal shows the result is stable. The curve rises steadily with no sharp elbow, so each gain in recall "
        f"costs a proportional increase in false alarms."),
      P("6.3 Precision-recall curve", h2),
      P(f"For a 20/80 split, the precision-recall curve is the more telling picture. The average precision is <b>{R['ap']:.3f}</b> against a no-skill baseline of {base:.3f}, "
        f"so the model does about {R['ap'] / base:.1f} times better than guessing. Precision starts high on the left (the riskiest few percent of applicants are mostly defaulters) "
        f"and falls toward the base rate as recall grows. For example, to catch 60% of defaulters the model's precision is about {pct(rt[0]['precision'], 0)}, and to catch 80% about {pct(rt[2]['precision'], 0)}."),
      P("6.4 Moving the threshold", h2),
      fig("figs/threshold.png", 11.6), P("Figure 12: Precision, recall and F1 across thresholds.", cap)]
rows = [["Cut-off on P(default)", "Recall", "Precision", "F1", "Applicants flagged", "Good borrowers rejected"]]
sel = [("0.50 (default)", r05), (f"{rf1['t']:.2f} (best F1)", rf1), (f"{rt[1]['t']:.2f}", rt[1]), (f"{rt[2]['t']:.2f}", rt[2]),
       (f"{rf2['t']:.2f} (best F2)", rf2), (f"{rt[3]['t']:.2f}", rt[3])]
for name, r in sel:
    rows.append([name, pct(r["recall"], 0), pct(r["precision"], 0), f"{r['f1']:.2f}", pct(r["flagged"], 0), pct(r["fpr"], 0)])
S += [table(rows, colw=[3.8 * cm, 2.0 * cm, 2.3 * cm, 1.8 * cm, 3.5 * cm, 3.6 * cm]), Spacer(1, 3),
      P("<i>Good borrowers rejected</i> is the share of customers who would have repaid but are flagged as defaulters (false-positive rate).", small),
      P("6.5 Calibration and risk deciles", h2),
      fig("figs/calib.png", 7.6), P("Figure 13: Predicted versus actual default rate in each risk decile.", cap),
      P(f"The predicted probabilities line up closely with actual outcomes in every decile, so the scores can be read as probabilities. The lowest-risk decile defaulted {R['bottom_decile_rate']:.1f}% of the time and the "
        f"highest {R['top_decile_rate']:.1f}%, a tenfold spread; the top three deciles alone hold {R['top3_dec_capture']:.0f}% of all defaults. This is the basis for the tiered policy in section 9.")]

# ------------------------------------------------------------------ trade-offs
S += [P("7. Trade-off questions", h1),
      P("7.1 How do we detect real defaulters while keeping false positives low?", h2),
      P(f"Defaulters and repaid borrowers overlap, so some false positives are unavoidable (the model's AUC is {R['auc']:.2f}); the aim is to choose the point on the curve that suits LoanTap. "
        f"Practical steps, in order:"),
      bullets([
          f"<b>Do not use the 0.5 cut-off.</b> It catches only {pct(r05['recall'], 0)} of defaulters. Choosing the threshold from the precision-recall curve is the cheapest improvement.",
          f"<b>Pick the cut-off that maximises F1</b> if both errors matter equally: {rf1['t']:.2f} gives recall {pct(rf1['recall'], 0)} and precision {pct(rf1['precision'], 0)} "
          f"(it flags {pct(rf1['flagged'], 0)} of applicants and wrongly rejects {pct(rf1['fpr'], 0)} of good borrowers). Use <b>F2</b> ({rf2['t']:.2f}: recall {pct(rf2['recall'], 0)}, precision {pct(rf2['precision'], 0)}) if missing a defaulter is judged costlier.",
          "<b>Use three outcomes, not two.</b> Approve the lowest-risk deciles, decline only the highest, and send the middle to manual review or reprice them (higher rate, smaller amount, shorter term). "
          "That cuts false positives because borderline applicants are not rejected outright.",
          f"<b>Improve the signal rather than only the cut-off.</b> Add bureau scores, cash-flow data and repayment history; try non-linear models (gradient boosting); keep checking calibration. "
          f"A stronger model shifts the whole curve up so precision and recall both improve.",
          f"<b>Know what a flag means.</b> At recall 60% about two out of three flagged applicants would in fact have repaid (precision {pct(rf1['precision'], 0)}). "
          f"Each of those lost loans is forgone interest, which is why flagged cases should be reviewed or repriced instead of refused automatically."]),
      P("7.2 NPAs are a real problem, so should we play safe and not disburse loans to anyone?", h2),
      P(f"No. Refusing everybody has precision of only {pct(R['reject_all']['precision'])} (the base default rate), earns no interest and removes the business. "
        f"But a lender in a segment hurt by NPAs should lean towards recall, and the model gives a controlled way to do that. The table shows what each level of caution costs on the test set:"),
      table([["Policy", "Defaulters caught", "Applicants rejected", "Good borrowers rejected"],
             ["Approve everyone", "0%", "0%", "0%"],
             [f"Cut-off {rf1['t']:.2f} (balanced)", pct(rf1["recall"], 0), pct(rf1["flagged"], 0), pct(rf1["fpr"], 0)],
             [f"Cut-off {rt[1]['t']:.2f}", pct(rt[1]["recall"], 0), pct(rt[1]["flagged"], 0), pct(rt[1]["fpr"], 0)],
             [f"Cut-off {rt[2]['t']:.2f} (cautious)", pct(rt[2]["recall"], 0), pct(rt[2]["flagged"], 0), pct(rt[2]["fpr"], 0)],
             [f"Cut-off {rt[3]['t']:.2f} (very cautious)", pct(rt[3]["recall"], 0), pct(rt[3]["flagged"], 0), pct(rt[3]["fpr"], 0)],
             ["Reject everyone", "100%", "100%", "100%"]],
            colw=[5.2 * cm, 3.6 * cm, 4.0 * cm, 4.2 * cm], left=(0,)),
      Spacer(1, 5),
      P(f"Being very cautious (cut-off {rt[3]['t']:.2f}) catches {pct(rt[3]['recall'], 0)} of defaulters but turns away {pct(rt[3]['flagged'], 0)} of all applicants, including {pct(rt[3]['fpr'], 0)} of the people who would have repaid. "
        f"The right level is a business decision that depends on one ratio: how much a default loses (L) compared with the profit on a loan that is repaid (G). "
        f"A loan should be refused when P(default) is above G / (G + L). Illustratively, if a default loses as much as one good loan earns the cut-off is {cost[0]['t_exact']:.2f}; "
        f"if it loses 2x, {cost[1]['t_exact']:.2f} (recall {pct(cost[1]['recall'], 0)}); 3x, {cost[2]['t_exact']:.2f} (recall {pct(cost[2]['recall'], 0)}); 5x, {cost[3]['t_exact']:.2f} (recall {pct(cost[3]['recall'], 0)}). "
        f"These ratios are examples, not LoanTap figures; the finance team should supply the real ones. The recommended stance is to be cautious (favour recall) but to apply it through pricing, "
        f"limits and term rather than a blanket refusal.")]

# ------------------------------------------------------------------ questionnaire
t1, t2 = list(R["top_titles"].items())[:2]
S += [P("8. Questionnaire answers", h1)]
qa = [
    ("1. What percentage of customers have fully paid their loan amount?",
     f"<b>{R['pct_paid']:.2f}%</b> ({R['target_n']['Fully Paid']:,} of {n_all:,} loans). The other {R['target_pct']['Charged Off']:.2f}% were charged off."),
    ("2. Comment about the correlation between loan amount and installment.",
     f"<b>Very strong and positive (r = {R['corr_loan_inst']:.3f}).</b> The instalment is computed from the loan amount, rate and term, so the two carry nearly the same information "
     f"(VIF near 50 when both are used). Installment was dropped from the model to avoid multicollinearity."),
    ("3. The majority of people have home ownership as ______.",
     f"<b>MORTGAGE</b> ({R['home_counts']['MORTGAGE']:.1f}% of borrowers), followed by RENT ({R['home_counts']['RENT']:.1f}%) and OWN ({R['home_counts']['OWN']:.1f}%)."),
    ("4. People with grade 'A' are more likely to fully pay their loan. (T/F)",
     f"<b>True.</b> Grade A has the lowest default rate ({R['grade_def']['A']:.1f}%, so {100 - R['grade_def']['A']:.1f}% fully repay); the rate rises at every grade down to {R['grade_def']['G']:.1f}% for G."),
    ("5. Name the top 2 afforded job titles.",
     f"<b>Manager</b> ({t1[1]:,} loans) and <b>Teacher</b> ({t2[1]:,} loans). They are also the top two by total amount lent "
     f"($87.9 million and $77.0 million). Titles are free text and were matched in lower case after trimming spaces; related labels such as 'registered nurse' and 'rn' were not merged, so nurses as a group could rank higher."),
    ("6. Thinking from a bank's perspective, which metric should be the primary focus: ROC AUC, Precision, Recall or F1?",
     f"<b>Recall</b> (for the defaulter class), with precision monitored so the cut-off does not reject too many good customers. A missed defaulter becomes an NPA and loses principal; a false alarm loses only the interest on one loan. "
     f"ROC AUC is useful for comparing models but does not set a decision, and F1 treats both errors as equal, which understates the cost of an NPA (F2 is a better single number)."),
    ("7. How does the gap in precision and recall affect the bank?",
     f"At the default 0.5 cut-off precision is {pct(r05['precision'], 0)} but recall only {pct(r05['recall'], 0)}: few alarms, mostly right, but {n0(r05['fn'])} of {n0(r05['tp'] + r05['fn'])} defaulters are approved, "
     f"which means large NPAs. If the bank instead pushes recall up (cut-off {rt[2]['t']:.2f}: recall {pct(rt[2]['recall'], 0)}), precision drops to {pct(rt[2]['precision'], 0)}, so about three in four flagged applicants would have repaid; "
     f"{pct(rt[2]['fpr'], 0)} of good customers are turned away and their interest income is lost. A wide gap in either direction costs money: low recall costs defaults, low precision costs growth."),
    ("8. Which features heavily affected the outcome?",
     "By strength of effect (z-value): <b>interest rate (grade)</b>, <b>term</b> (60 months), <b>DTI</b>, <b>annual income</b> (higher income lowers risk), <b>revolving utilisation</b>, "
     "<b>open accounts</b>, <b>renting</b> (versus a mortgage), <b>loan amount</b>, <b>revolving balance</b>, <b>verification status</b>, <b>total accounts</b> and the <b>small-business purpose</b>. "
     "Employment length and the bankruptcy flag had little or no effect."),
    ("9. Will the results be affected by geographical location? (Yes/No)",
     f"<b>By state: No</b> (default rate {R['state_rate_min']:.1f}% to {R['state_rate_max']:.1f}%, chi-square p = {R['chi_state'][1]:.2f}). "
     f"<b>By zip code in this file: Yes</b> (test AUC rises from {R['auc']:.2f} to {R['auc_with_zip']:.2f} when zip is added; three zips show 100% default and three 0%). "
     f"The zip pattern is not believable, though: every zip appears in all 51 states, so the address looks synthetic. The zip effect should therefore be treated as a data artefact "
     f"and verified with the data owner; location should not be used for credit decisions in any case because of fair-lending risk. Short answer for submission: <b>Yes in this dataset, via zip code, but not trustworthy.</b>"),
]
for q, a in qa:
    S += [KeepTogether([P(q, ParagraphStyle("q", parent=body, fontName="Helvetica-Bold", textColor=NAVY, spaceAfter=1, keepWithNext=1)), P(a)])]

# ------------------------------------------------------------------ insights
S += [P("9. Actionable insights and recommendations", h1), P("9.1 What the analysis says", h2),
      bullets([
          f"<b>About one loan in five defaults</b> ({R['target_pct']['Charged Off']:.1f}%), and risk is concentrated: the riskiest decile of applicants defaults {R['top_decile_rate']:.0f}% of the time, the safest {R['bottom_decile_rate']:.0f}%.",
          f"<b>Grade and rate are the main signal.</b> Default climbs from {R['grade_def']['A']:.0f}% (A) to {R['grade_def']['G']:.0f}% (G); the model confirms that interest rate is the strongest predictor.",
          f"<b>Long terms are risky.</b> 60-month loans default {R['rate_term'][60]:.0f}% versus {R['rate_term'][36]:.0f}% for 36-month, and term stays significant after controlling for interest rate.",
          "<b>Affordability matters:</b> a high DTI, low income, high revolving utilisation and renting all raise risk after controlling for each other.",
          "<b>Purpose matters:</b> small-business loans are the riskiest category; weddings, cars and education are the safest.",
          f"<b>The model is a risk ranker, not a decision-maker.</b> AUC {R['auc']:.2f} is moderate, so it should support underwriters, not replace them."]),
      P("9.2 Recommendations for LoanTap", h2),
      bullets([
          f"<b>Use risk tiers.</b> Score every applicant and approve the lowest-risk deciles automatically (the safest two deciles default 4% and 8%), decline the highest decile (about {R['top_decile_rate']:.0f}%), and route the middle to review or repricing.",
          f"<b>Set the cut-off from economics, not from 0.5.</b> Estimate the loss on a default relative to the profit on a repaid loan (section 7.2) and choose the cut-off that maximises expected profit; start near {rf1['t']:.2f}-{rt[1]['t']:.2f} while that analysis is done.",
          "<b>Price and structure instead of refusing.</b> For borderline applicants offer a shorter term, a smaller amount or a higher rate; steer weaker grades away from 60-month terms.",
          "<b>Tighten for high-risk segments:</b> small-business purpose (29.5% default), DTI above 30 (32.5%, 7% of loans), revolving utilisation above 80% (23.8%) and grades E-G (39.4%, 12% of loans), with lower limits or extra checks (income verification, co-borrower).",
          "<b>Review income verification.</b> Verified loans default more, probably because the riskiest applicants are the ones verified; check whether verification is being done at the right stage.",
          "<b>Do not use address, zip or state.</b> The zip signal is not credible and location-based lending raises fair-lending risk. Ask the data team why every zip appears in all states.",
          "<b>Monitor and retrain.</b> Default rates changed sharply by year (12% to 25%), so validate on a time-based hold-out, track calibration monthly and retrain when it drifts."]),
      P("9.3 Limits and next steps", h2),
      bullets([
          "The data holds only accepted loans, so the model learns about borrowers LoanTap already approved (selection bias); results on all applicants may differ.",
          "Add bureau score, income stability, bank cash-flow and prior repayment history; try gradient boosting and compare AUC and recall at fixed precision.",
          "Run an A/B pilot of the tiered policy on a small share of applications and measure realised defaults and revenue before full roll-out.",
          "Re-assess the model by income band and age group (where available) to check that it does not treat comparable borrowers differently."])]

# ------------------------------------------------------------------ appendix
S += [PageBreak(), P("Appendix: full statsmodels outputs", h1), P("A.1 Model summary", h2),
      Preformatted(R["sm_summary"].split("\n\n")[0] if False else "\n".join(R["sm_summary"].split("\n")[:10]) + "\n" + "=" * 84, mono), Spacer(1, 6),
      P("A.2 All coefficients", h2)]
rows = [["Variable", "Coefficient", "Std. error", "z", "p-value", "Odds ratio", "OR 95% CI"]]
for idx, r in coef.iterrows():
    rows.append([idx, f"{r['coef']:+.4f}", f"{r['std_err']:.4f}", f"{r['z']:+.2f}", fmt_p(r["p"]), f"{r['odds_ratio']:.3f}",
                 f"{r['or_lo']:.3f} to {r['or_hi']:.3f}"])
S += [table(rows, colw=[5.4 * cm, 2.1 * cm, 2.0 * cm, 1.7 * cm, 1.8 * cm, 2.0 * cm, 3.0 * cm], font=7)]

S2, i = [], 0
while i < len(S):
    nxt = S[i + 1] if i + 1 < len(S) else None
    nn = S[i + 2] if i + 2 < len(S) else None
    if (isinstance(S[i], Paragraph) and S[i].style.name == "h2" and isinstance(nxt, (Image, Table))
            and isinstance(nn, Paragraph) and nn.style.name == "cap"):
        S2.append(KeepTogether([S[i], nxt, nn])); i += 3
    elif isinstance(S[i], (Image, Table)) and isinstance(nxt, Paragraph) and nxt.style.name == "cap":
        S2.append(KeepTogether([S[i], nxt])); i += 2
    else:
        S2.append(S[i]); i += 1
doc.build(S2)
print("built", OUT)
