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

OUT = "Jamboree_LinearRegression_RujuwalGarg.pdf"
R = pickle.load(open("results.pkl", "rb"))
raw = pd.read_csv("Jamboree_Admission.csv")
df = raw.copy(); df.columns = df.columns.str.strip()
df = df.rename(columns={"GRE Score": "GRE", "TOEFL Score": "TOEFL", "University Rating": "UnivRating",
                        "Chance of Admit": "Chance"}).drop(columns="Serial No.")

NAVY = colors.HexColor("#1f3a5f"); LIGHT = colors.HexColor("#eef3f9"); GREY = colors.HexColor("#8a94a3")

# ------------------------------------------------------------------ styles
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


def peq(p): return "p &lt; 0.001" if p < 0.0005 else f"p = {p:.3f}"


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


def df_rows(d, index_name="", f=lambda v: f"{v:.4f}", fmts=None):
    rows = [[index_name] + [str(c) for c in d.columns]]
    for idx, r in d.iterrows():
        row = [str(idx)]
        for c in d.columns:
            v = r[c]
            if fmts and c in fmts: row.append(fmts[c](v))
            elif isinstance(v, (int, np.integer)): row.append(str(v))
            else: row.append(f(v))
        rows.append(row)
    return rows


def coef_table(c):
    d = c.copy()
    rows = [["Variable", "Coefficient", "Std. error", "t", "p-value", "95% CI low", "95% CI high"]]
    for idx, r in d.iterrows():
        rows.append([idx, f"{r['coef']:.4f}", f"{r['std err']:.4f}", f"{r['t']:.2f}", fmt_p(r['P>|t|']),
                     f"{r['CI low']:.4f}", f"{r['CI high']:.4f}"])
    return KeepTogether([table(rows, colw=[3.2 * cm, 2.4 * cm, 2.3 * cm, 1.8 * cm, 2.1 * cm, 2.6 * cm, 2.6 * cm])])


# ------------------------------------------------------------------ page template
def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5); canvas.setFillColor(GREY)
    canvas.drawString(1.8 * cm, 1.1 * cm, "Jamboree Education | Graduate admission prediction with linear regression")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"Page {doc.page}")
    canvas.setStrokeColor(colors.HexColor("#d5dbe5")); canvas.line(1.8 * cm, 1.5 * cm, A4[0] - 1.8 * cm, 1.5 * cm)
    canvas.restoreState()


doc = BaseDocTemplate(OUT, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm,
                      bottomMargin=1.9 * cm, title="Jamboree Education: Linear Regression Case Study",
                      author="Rujuwal Garg")
doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height,
                                                         id="f", leftPadding=0, rightPadding=0, topPadding=0,
                                                         bottomPadding=0)], onPage=footer)])

# ------------------------------------------------------------------ numbers used in the text
A = R["assump"]; M = R["metrics"]; cf = R["coef_final"]; cfull = R["coef_full"]
fcols = R["final_cols"]
mt_tr = M.loc[("OLS reduced", "Train")]; mt_te = M.loc[("OLS reduced", "Test")]
mf_tr = M.loc[("OLS full", "Train")]; mf_te = M.loc[("OLS full", "Test")]
corr = R["corr"]
b = cf["coef"]
std_f = R["std_eff_final"]
rt = R["resid_by_tercile"]
lg = R["logit_metrics"]; lgd = R["logit_diag"]
assert R["final"] == "reduced" and fcols == ["GRE", "TOEFL", "LOR", "CGPA", "Research"]
assert R["insignificant"] == ["UnivRating", "SOP"] and max(R["vif_first"]) < 5

S = []  # story

# ================================================================== TITLE + EXEC SUMMARY
S += [P("Jamboree Education: Predicting Graduate Admission Chances", title),
      P("Business case study: exploratory analysis and linear regression &nbsp;|&nbsp; Prepared by Rujuwal Garg", subtitle),
      P("1. Executive summary", h1),
      bullets([
          "<b>Goal.</b> Show Jamboree which applicant attributes drive the <i>Chance of Admit</i> and build a model that "
          "predicts it, so the website feature gives learners credible, explainable estimates.",
          f"<b>Data.</b> 500 applicants, 7 predictors (GRE, TOEFL, University Rating, SOP, LOR, CGPA, Research) and the "
          f"target. No missing values and no duplicate rows. Split 80/20 into {R['split'][0]} training and {R['split'][1]} test rows.",
          f"<b>Final model.</b> OLS regression on GRE, TOEFL, LOR, CGPA and Research. Training R² = {mt_tr['R2']:.3f} "
          f"(Adj. R² {mt_tr['AdjR2']:.3f}); on unseen test data R² = {mt_te['R2']:.3f} (Adj. R² {mt_te['AdjR2']:.3f}), "
          f"MAE = {mt_te['MAE']:.3f} (about {mt_te['MAE']*100:.1f} percentage points) and RMSE = {mt_te['RMSE']:.3f}. "
          "Train and test scores are close, so the model is not overfitted.",
          f"<b>What matters.</b> CGPA is by far the strongest driver (+{b['CGPA']:.3f} chance per CGPA point; "
          f"+{std_f['CGPA']:.3f} per standard deviation), followed by GRE, TOEFL, LOR and Research experience. "
          "University Rating and SOP are not statistically significant once the other variables are in the model.",
          "<b>Assumption checks.</b> No multicollinearity (all VIF &lt; 5), residual mean is zero and there is no sign of "
          f"non-linearity. Two assumptions are only partly met: residual variance is not constant (Breusch-Pagan {peq(A['bp_p'])}) "
          f"and residuals are left-skewed (Shapiro-Wilk p &lt; 0.001). Robust (HC3) standard errors leave all five "
          "predictors significant, so the conclusions about drivers hold; prediction ranges should not assume normal errors.",
          "<b>Recommendations.</b> Use the model in a what-if estimator that shows learners which levers (GRE, TOEFL, "
          "research, LOR) move their chance and by how much; show a prediction range, not a single number; and collect actual "
          "admit/reject outcomes and richer profile data to improve the next version (section 8).",
      ])]

# ================================================================== 2 PROBLEM
S += [P("2. Problem statement and dataset", h1),
      P("Jamboree helps students reach top colleges abroad through GMAT, GRE and SAT preparation. It has launched a tool where "
        "learners enter their profile and see their probability of getting into an Ivy League college, from an Indian "
        "applicant's perspective. This analysis has two linked aims: (1) an <b>explanatory</b> aim, which is to identify which "
        "factors matter for admission and how they relate to each other; and (2) a <b>predictive</b> aim, which is to estimate "
        "an applicant's chance of admission from the remaining variables. Because the target is a continuous value between "
        "0 and 1, multiple linear regression is the natural starting point and is easy to explain to learners and counsellors."),
      table([["Column", "Description", "Type"],
             ["GRE", "GRE score (out of 340)", "Integer, continuous-like"],
             ["TOEFL", "TOEFL score (out of 120)", "Integer, continuous-like"],
             ["UnivRating", "University rating (1 to 5)", "Ordinal (1-5)"],
             ["SOP", "Statement of Purpose strength (1 to 5, steps of 0.5)", "Ordinal"],
             ["LOR", "Letter of Recommendation strength (1 to 5, steps of 0.5)", "Ordinal"],
             ["CGPA", "Undergraduate GPA (out of 10)", "Continuous"],
             ["Research", "Research experience (0 = no, 1 = yes)", "Binary"],
             ["Chance", "Chance of Admit, from 0 to 1 (target)", "Continuous"],
             ["Serial No.", "Unique row ID (dropped before modelling)", "Identifier"]],
            colw=[3.0 * cm, 9.6 * cm, 4.4 * cm], left=(0, 1)),
      Spacer(1, 4)]

# ================================================================== 3 EDA
nrows, ncols = R["shape"]
desc = R["describe"]
sk = df.skew()
S += [P("3. Exploratory data analysis", h1), P("3.1 Structure and summary statistics", h2),
      P(f"The raw file has 500 rows and 9 columns (8 after removing the row ID, which would otherwise let a model learn from "
        f"row numbers). Two column names carried trailing spaces in the file (<font face='Courier'>'LOR '</font> and "
        f"<font face='Courier'>'Chance of Admit '</font>), so names were stripped and shortened. All columns are numeric "
        f"(five integer and four float, counting the row ID). There are <b>{R['n_missing']} missing values</b> and <b>{R['n_dupes']} duplicate rows</b>."),
      table([["Variable", "Mean", "Std", "Min", "25%", "50%", "75%", "Max"]] +
            [[i, f"{r['mean']:.3f}", f"{r['std']:.3f}", f"{r['min']:g}", f"{r['25%']:g}", f"{r['50%']:g}", f"{r['75%']:g}",
              f"{r['max']:g}"] for i, r in desc.iterrows()],
            colw=[3.0 * cm] + [1.99 * cm] * 7),
      Spacer(1, 4),
      P(f"<b>Ranges.</b> All values sit inside the valid score ranges. GRE runs from {desc.loc['GRE','min']:g} to "
        f"{desc.loc['GRE','max']:g} (mean {desc.loc['GRE','mean']:.1f}), TOEFL from {desc.loc['TOEFL','min']:g} to "
        f"{desc.loc['TOEFL','max']:g} (mean {desc.loc['TOEFL','mean']:.1f}) and CGPA from {desc.loc['CGPA','min']:g} to "
        f"{desc.loc['CGPA','max']:g} (mean {desc.loc['CGPA','mean']:.2f}). Chance of Admit ranges from {desc.loc['Chance','min']:g} "
        f"to {desc.loc['Chance','max']:g} with mean {desc.loc['Chance','mean']:.3f}, so the sample contains both weak and "
        f"very strong applicants, which is what a model of admission chances needs."),
      P("3.2 Outliers", h2)]
oo = R["outliers"]
S += [table([list(oo.columns)] + [[r["Variable"], f"{r['Lower fence']:g}", f"{r['Upper fence']:g}", str(r["# outliers"])]
                                   for _, r in oo.iterrows()], colw=[3.4 * cm, 3.4 * cm, 3.4 * cm, 3.4 * cm]),
      P("Table: IQR rule (1.5 x IQR beyond the quartiles) applied to each variable.", cap),
      fig("figs/box.png", 14.5),
      P("Figure 1: Box plots of all variables.", cap),
      P(f"Only three points fall outside the IQR fences: one LOR value ({df['LOR'].min():g}) and two Chance of Admit values "
        f"({df['Chance'].min():g}). They are genuine, in-range values for weak applicants rather than data errors, and "
        "they are exactly the cases the tool must handle, so they are <b>retained</b>. Removing them would make the model "
        "look better than it is for low-chance learners.")]

S += [P("3.3 Univariate analysis", h2), fig("figs/uni_cont.png", 14.2),
      P("Figure 2: Distributions of the continuous variables.", cap),
      P(f"GRE, TOEFL and CGPA are roughly bell-shaped and centred on the middle of their ranges (skewness "
        f"{sk['GRE']:.2f}, {sk['TOEFL']:.2f} and {sk['CGPA']:.2f}), so the applicant pool has varied merit rather than being limited to "
        f"toppers. Chance of Admit is mildly left-skewed (skewness {sk['Chance']:.2f}), with a longer tail of low-chance "
        f"applicants and a pile-up near 0.9 to 0.97. None of the predictors is strongly skewed, so no transformation is needed."),
      fig("figs/uni_cat.png", 14.2), P("Figure 3: Counts of the discrete variables.", cap)]
vc = df["UnivRating"].value_counts().sort_index()
rs = df["Research"].mean()
S += [P(f"University Rating is concentrated at the middle (rating 3 is the most common, {vc[3]} applicants) and rating 1 is rare "
        f"({vc[1]}). SOP and LOR are similar, with most applicants between 3 and 4.5. {rs*100:.0f}% of applicants have research "
        f"experience ({int(df['Research'].sum())} of 500), so the two groups are balanced enough to estimate a Research effect.")]

med_r = df.groupby("Research")["Chance"].median(); med_u = df.groupby("UnivRating")["Chance"].median()
S += [P("3.4 Bivariate analysis", h2), fig("figs/bi_scatter.png", 15.5),
      P("Figure 4: Continuous predictors against Chance of Admit (with fitted line).", cap),
      P(f"GRE, TOEFL and CGPA each show a strong, positive and roughly linear relationship with Chance of Admit "
        f"(correlations {corr.loc['GRE','Chance']:.2f}, {corr.loc['TOEFL','Chance']:.2f} and {corr.loc['CGPA','Chance']:.2f}). "
        "CGPA has the tightest scatter around its line, which already suggests it will be the strongest single predictor."),
      fig("figs/bi_cat.png", 14.2), P("Figure 5: Chance of Admit across the ordinal and binary predictors.", cap),
      P(f"Median chance rises steadily with University Rating (from {med_u[1]:.2f} at rating 1 to {med_u[5]:.2f} at rating 5) "
        f"and with SOP and LOR strength. Applicants with research experience have a clearly higher median chance "
        f"({med_r[1]:.2f} versus {med_r[0]:.2f}). These are raw associations: part of each is shared with academic scores, "
        "which the regression separates out in section 5.")]

S += [P("3.5 Correlations between variables", h2), fig("figs/corr.png", 11.6), P("Figure 6: Correlation matrix.", cap),
      P(f"Every predictor is positively correlated with Chance of Admit, led by CGPA ({corr.loc['CGPA','Chance']:.2f}), GRE "
        f"({corr.loc['GRE','Chance']:.2f}) and TOEFL ({corr.loc['TOEFL','Chance']:.2f}); Research is the weakest "
        f"({corr.loc['Research','Chance']:.2f}). The predictors are also strongly correlated with one another: GRE-TOEFL "
        f"{corr.loc['GRE','TOEFL']:.2f}, GRE-CGPA {corr.loc['GRE','CGPA']:.2f}, TOEFL-CGPA {corr.loc['TOEFL','CGPA']:.2f} and "
        f"University Rating-SOP {corr.loc['UnivRating','SOP']:.2f}. This is sensible (strong students score well on "
        "everything), but it means the effect of one variable can be hard to separate from the others, so multicollinearity "
        "is checked explicitly with VIF.")]

# ================================================================== 4 PREPROCESSING
S += [P("4. Data preprocessing", h1),
      table([["Step", "What was done and why"],
             ["Duplicate check", f"{R['n_dupes']} duplicate rows (checked after removing the row ID). Nothing to remove."],
             ["Missing values", f"{R['n_missing']} missing values in any column. No imputation needed."],
             ["Outliers", "3 mild IQR outliers (1 LOR, 2 Chance of Admit) are valid values for weak applicants and were kept."],
             ["Feature engineering",
              "None added. UnivRating, SOP and LOR are ordinal scores and were kept numeric: dummy-encoding them would replace 3 columns with about "
              "20 dummy columns on a 400-row training set and lose the ordering. Research is already 0/1. The row ID was dropped."],
             ["Scaling", "Not needed for OLS (it only changes the units of coefficients). Features were standardised for Ridge/Lasso "
                         "and for the importance comparison, using statistics from the training set only."],
             ["Train/test split", f"80/20 random split (random_state = 42): {R['split'][0]} training rows, {R['split'][1]} test rows. "
                                  "All fitting and tests use the training set; the test set is used only for evaluation."]],
            colw=[3.4 * cm, 13.6 * cm], left=(0, 1)), Spacer(1, 4)]

# ================================================================== 5 MODEL BUILDING
st = R["ols_full_stats"]
S += [P("5. Model building", h1), P("5.1 Linear regression with all predictors (statsmodels OLS)", h2),
      P(f"The first model uses all seven predictors with an intercept. It explains <b>{st['R2']*100:.1f}%</b> of the variance "
        f"in the training data (R² = {st['R2']:.3f}, Adj. R² = {st['AdjR2']:.3f}). The overall F-test is highly significant "
        f"(F = {st['F']:.1f}, p &lt; 0.001), so the predictors jointly explain admission chances far better than the mean alone."),
      coef_table(cfull), Spacer(1, 4),
      P(f"<b>Reading the coefficients</b> (holding the other variables fixed): +1 CGPA point is associated with "
        f"+{cfull.loc['CGPA','coef']:.3f} in chance of admit; +1 LOR point with +{cfull.loc['LOR','coef']:.3f}; having research "
        f"experience with +{cfull.loc['Research','coef']:.3f}; +1 GRE point with +{cfull.loc['GRE','coef']:.4f} and +1 TOEFL point "
        f"with +{cfull.loc['TOEFL','coef']:.4f}. The intercept ({cfull.loc['const','coef']:.2f}) has no practical meaning on its own "
        "because no applicant has all scores at zero. <b>University Rating</b> "
        f"({peq(cfull.loc['UnivRating','P>|t|'])}) and <b>SOP</b> ({peq(cfull.loc['SOP','P>|t|'])}) are not significant: "
        "their confidence intervals include zero.")]

S += [P("5.2 Multicollinearity check (VIF)", h2),
      P("Given the high correlations between predictors, VIF was computed on the training set. The rule applied was to drop "
        "variables one at a time until none has VIF above 5."),
      table([["Variable"] + list(R["vif_first"].index), ],
            colw=[2.2 * cm] + [2.1 * cm] * 7, hdr=True),
      ]
S.pop()  # replace with a cleaner one-row table below
vf = R["vif_first"]
S += [table([["Variable"] + list(vf.index), ["VIF"] + [f"{v:.2f}" for v in vf.values]],
            colw=[2.0 * cm] + [2.14 * cm] * 7), Spacer(1, 4),
      P(f"All VIFs are below 5 (highest: CGPA {vf['CGPA']:.2f}, GRE {vf['GRE']:.2f}), so <b>no variable had to be dropped</b> "
        "for multicollinearity. The 'large condition number' note in the statsmodels output is caused by the very different "
        "units of the variables (GRE is about 316, Research is 0 or 1), not by harmful collinearity; the VIFs are the "
        "reliable check.")]

S += [P("5.3 Which predictors matter most", h2), fig("figs/coef.png", 12.6),
      P("Figure 7: Effect of a one-standard-deviation increase in each predictor on Chance of Admit (full model, 95% CI).", cap),
      P("Putting the predictors on the same scale makes the ranking clear: <b>CGPA</b> has about 2.5 times the effect of the "
        "next variable (GRE). TOEFL, LOR and Research have smaller but clearly non-zero effects. University Rating and SOP "
        "are close to zero with intervals that cross zero. They are correlated with CGPA, GRE and TOEFL (section 3.5), so once "
        "those are known they add almost nothing new.")]

cr = R["coef_red"]
S += [P("5.4 Reduced model (insignificant variables removed)", h2),
      P("Removing UnivRating and SOP gives a simpler model with five predictors:", bodyk), coef_table(cr), Spacer(1, 4),
      P(f"The reduced model fits just as well (training Adj. R² {mt_tr['AdjR2']:.4f} versus {mf_tr['AdjR2']:.4f} for the full "
        f"model; test Adj. R² {mt_te['AdjR2']:.4f} versus {mf_te['AdjR2']:.4f}) and all coefficients are significant. Because it "
        "performs the same with fewer inputs (a shorter form on the website), the reduced model is taken as the "
        "<b>final model</b>. Its equation is:"),
      P(f"<b>Chance of Admit = {b['const']:.4f} + {b['GRE']:.4f} x GRE + {b['TOEFL']:.4f} x TOEFL + {b['LOR']:.4f} x LOR + "
        f"{b['CGPA']:.4f} x CGPA + {b['Research']:.4f} x Research</b>")]

rc = R["reg_compare"]
S += [P("5.5 Ridge and Lasso regression", h2),
      P(f"Ridge and Lasso were fitted on the standardised training data, with the penalty strength chosen by 5-fold cross-validation "
        f"(Ridge alpha = {R['alphas']['ridge']:.2f}; Lasso alpha = {R['alphas']['lasso']:.5f}). The table compares coefficients "
        "(change in chance per one-SD increase of each feature)."),
      table([["Variable", "OLS", "Ridge", "Lasso"]] + [[i, f"{r['OLS']:.4f}", f"{r['Ridge']:.4f}", f"{r['Lasso']:.4f}"]
                                                         for i, r in rc.iterrows()],
            colw=[3.4 * cm, 3.0 * cm, 3.0 * cm, 3.0 * cm]), Spacer(1, 4),
      P(f"The three methods give almost identical coefficients, and Lasso keeps all {R['lasso_nz']} variables (it only shrinks "
        "UnivRating and SOP slightly towards zero). Regularisation brings no gain in test performance (section 7). That is "
        "good news: with 400 rows, 7 predictors and moderate correlations, plain OLS is not overfitting, so the simple "
        "model is preferable because it is easier to explain.")]

# ================================================================== 6 ASSUMPTIONS
vfin = R["vif_final"]
S += [P("6. Testing the assumptions of linear regression (final model)", h1),
      P("All diagnostics use the residuals of the final five-variable model on the training set."),
      P("6.1 Multicollinearity (VIF)", h2),
      table([["Variable"] + list(vfin.index), ["VIF"] + [f"{v:.2f}" for v in vfin.values]],
            colw=[2.4 * cm] + [2.9 * cm] * 5), Spacer(1, 4),
      P(f"Every VIF is below 5 (maximum {vfin.max():.2f}, for {vfin.idxmax()}), so the assumption holds. Coefficient estimates "
        "are not being destabilised by overlap between predictors. <b>Verdict: satisfied.</b>"),
      P("6.2 Mean of residuals", h2),
      P(f"The mean training residual is {A['resid_mean_train']:.1e}, which is zero for practical purposes (OLS with an intercept "
        f"forces this). On the test set it is {A['resid_mean_test']:.4f}, a very small average over-prediction of about half a "
        f"percentage point. <b>Verdict: satisfied.</b>"),
      P("6.3 Linearity", h2), fig("figs/resid_fit.png", 15.2),
      P("Figure 8: Residuals vs fitted values (left) and scale-location plot (right).", cap),
      P(f"The residuals scatter around zero with no strong pattern; the LOWESS line shows only a faint arc "
        f"(about +/-0.02, small next to the residual standard deviation of {A['resid_std']:.3f}). The Rainbow test finds no "
        f"evidence of non-linearity (statistic {A['rainbow_stat']:.2f}, p = {A['rainbow_p']:.2f}). <b>Verdict: satisfied.</b>"),
      P("6.4 Homoscedasticity (constant error variance)", h2),
      P(f"The scale-location plot slopes downwards: errors are larger for applicants with low predicted chances and smaller "
        f"for high ones. Splitting the fitted values into thirds, the residual standard deviation is {rt['Low fitted']:.3f} "
        f"(low), {rt['Mid fitted']:.3f} (middle) and {rt['High fitted']:.3f} (high). Both formal tests reject constant "
        f"variance: Breusch-Pagan LM = {A['bp_lm']:.1f} ({peq(A['bp_p'])}) and Goldfeld-Quandt F = {A['gq_f']:.2f} "
        f"(p &lt; 0.001; the variance of the top part of the sample is about {A['gq_f']*100:.0f}% of the bottom part). "
        "This is plausible because the target is bounded at 1, leaving less room for error near the top. "
        "<b>Verdict: violated (mildly).</b> Impact: the coefficient estimates remain unbiased, but classic standard errors "
        "can be off. To check this, the model was re-estimated with heteroscedasticity-robust (HC3) standard errors:"),
      table([["Variable", "Coefficient", "HC3 std. error", "p-value"]] +
            [[i, f"{r['coef']:.4f}", f"{r['HC3 std err']:.4f}", fmt_p(r['P>|z|'])] for i, r in R["hc3"].iterrows()],
            colw=[3.4 * cm, 3.0 * cm, 3.4 * cm, 3.0 * cm]), Spacer(1, 4),
      P("All five predictors stay significant under robust errors (the smallest effect, Research, has "
        f"{peq(R['hc3'].loc['Research','P>|z|'])}), so the conclusions about which factors matter are not affected."),
      P("6.5 Normality of residuals", h2), fig("figs/resid_norm.png", 15.2),
      P("Figure 9: Histogram of residuals (left) and normal Q-Q plot (right).", cap),
      P(f"The residuals are centred on zero but are <b>left-skewed with a heavy lower tail</b> (skewness {A['skew']:.2f}, "
        f"excess kurtosis {A['kurt']:.2f}); the Q-Q plot departs from the line at the low end. Shapiro-Wilk "
        f"(W = {A['sw_stat']:.3f}) and Jarque-Bera ({A['jb_stat']:.0f}) both reject normality at p &lt; 0.001. "
        "<b>Verdict: violated.</b> The long tail is made up of applicants whose actual chance is well below what their scores "
        "predict (for example, strong scores but a weak profile elsewhere). With 400 observations the coefficient tests are "
        "still approximately valid (and the robust check above agrees), but prediction intervals should be built from the "
        "empirical errors rather than assuming a normal distribution."),
      P("6.6 Independence and influential points", h2),
      P(f"The Durbin-Watson statistic is {A['dw']:.2f} (close to 2), so there is no sign of correlation between errors. "
        f"No observation is unduly influential: the largest Cook's distance is {A['cook_max']:.3f}, far below 1.")]

summary = [["Assumption", "Test / evidence", "Result", "Verdict"],
           ["No multicollinearity", "VIF", f"max {vfin.max():.2f} (&lt; 5)", "Satisfied"],
           ["Mean of residuals = 0", "Mean residual", f"{A['resid_mean_train']:.0e} (train)", "Satisfied"],
           ["Linearity", "Residual plot, Rainbow test", f"p = {A['rainbow_p']:.2f}", "Satisfied"],
           ["Homoscedasticity", "Breusch-Pagan, Goldfeld-Quandt", f"BP: {peq(A['bp_p'])}; GQ: p &lt; 0.001", "Violated (mild)"],
           ["Normal residuals", "Q-Q plot, Shapiro-Wilk, Jarque-Bera", f"skew {A['skew']:.2f}; p &lt; 0.001", "Violated"],
           ["Independent errors", "Durbin-Watson", f"{A['dw']:.2f}", "Satisfied"]]
summary = [[Paragraph(c, cell) if i > 0 else c for c in r] if i > 0 else r for i, r in enumerate(summary)]
S += [P("6.7 Summary of assumption checks", h2),
      KeepTogether([table(summary, colw=[4.0 * cm, 5.6 * cm, 4.2 * cm, 3.2 * cm], left=(0, 1, 2))]), Spacer(1, 4)]

# ================================================================== 7 PERFORMANCE
mrows = [["Model", "Set", "MAE", "RMSE", "R²", "Adj. R²"]]
for (mname, sname), r in M.iterrows():
    mrows.append([mname, sname, f"{r['MAE']:.4f}", f"{r['RMSE']:.4f}", f"{r['R2']:.4f}", f"{r['AdjR2']:.4f}"])
S += [P("7. Model performance evaluation", h1),
      table(mrows, colw=[3.6 * cm, 2.2 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm]),
      P("Table: MAE, RMSE, R² and Adjusted R² on training and test sets (Adjusted R² uses the number of predictors in each model).", cap),
      bullets([
          f"<b>No overfitting.</b> For the final model, MAE is {mt_tr['MAE']:.4f} on training and {mt_te['MAE']:.4f} on test; "
          f"R² is {mt_tr['R2']:.3f} versus {mt_te['R2']:.3f}. The small drop is what we expect from a model fitted on 400 rows.",
          f"<b>Practical accuracy.</b> The model is off by about {mt_te['MAE']*100:.1f} percentage points on average "
          f"(RMSE {mt_te['RMSE']*100:.1f}), against a standard deviation of {df['Chance'].std()*100:.1f} points in the target itself. "
          f"The largest test prediction is {R['max_pred_test']:.3f} and none exceed 1, so out-of-range predictions are not an issue here.",
          "<b>Regularisation does not help.</b> Ridge and Lasso land within 0.001 of OLS on the test set "
          f"(test R² {M.loc[('Ridge','Test'),'R2']:.3f} and {M.loc[('Lasso','Test'),'R2']:.3f} versus {mf_te['R2']:.3f}), "
          "which confirms there is no need for a more complex fit.",
          "<b>Need to improve?</b> Not for the headline use. The remaining variance (about 18%) comes mainly from information "
          "that is not in the data. The next gains will come from better data, not from a different regression technique."]),
      Spacer(1, 4), fig("figs/pred_actual.png", 8.2),
      P("Figure 10: Predicted vs actual Chance of Admit on the test set.", cap)]

S += [P("Alternative tried: logit-transformed target", h2),
      P("Because the target is a probability-like value in [0, 1] and the residuals show heteroscedasticity and skew, a variant "
        "was fitted on log(p / (1 - p)) with the same five predictors, and predictions were transformed back to the 0-1 scale."),
      table([["Model", "Set", "MAE", "RMSE", "R²", "Adj. R²"],
             ["Final linear model", "Test", f"{mt_te['MAE']:.4f}", f"{mt_te['RMSE']:.4f}", f"{mt_te['R2']:.4f}", f"{mt_te['AdjR2']:.4f}"],
             ["Logit-target model", "Test", f"{lg.loc['Test','MAE']:.4f}", f"{lg.loc['Test','RMSE']:.4f}", f"{lg.loc['Test','R2']:.4f}",
              f"{lg.loc['Test','AdjR2']:.4f}"]],
            colw=[4.4 * cm, 2.2 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm]), Spacer(1, 4),
      P(f"The transformation fixes the variance problem (Breusch-Pagan p = {lgd['bp_p']:.2f}) and reduces the skew "
        f"({lgd['skew']:.2f}), but its residuals still fail the Shapiro-Wilk test (p &lt; 0.001), and accuracy on the test set "
        f"is clearly worse (R² {lg.loc['Test','R2']:.3f} versus {mt_te['R2']:.3f}). The plain linear model is therefore kept as the "
        "final model; the logit version is a reasonable option if well-calibrated ranges near the 0 and 1 limits become important.")]

# ================================================================== 8 INSIGHTS
lev = {k: v for k, v in dict(GRE=b['GRE'] * 10, TOEFL=b['TOEFL'] * 5, LOR=b['LOR'] * 1, CGPA=b['CGPA'] * 0.5,
                              Research=b['Research']).items()}
S += [P("8. Actionable insights and recommendations", h1), P("8.1 What the model says about the drivers", h2),
      bullets([
          f"<b>CGPA is the dominant factor.</b> Each extra CGPA point is associated with about +{b['CGPA']*100:.1f} percentage points "
          f"of admission chance (a +0.5 gain is worth about +{lev['CGPA']*100:.1f} points), and a one-SD difference moves the chance by "
          f"{std_f['CGPA']*100:.1f} points, about 2.5 times the next factor.",
          f"<b>Standardised tests and profile strength add independent value.</b> +10 GRE points is worth about "
          f"+{lev['GRE']*100:.1f} points; +5 TOEFL points about +{lev['TOEFL']*100:.1f}; +1 LOR point about +{lev['LOR']*100:.1f}; and "
          f"research experience about +{lev['Research']*100:.1f} points. All five effects are significant, including under robust standard errors.",
          "<b>University Rating and SOP add little on their own.</b> They correlate with academic scores, so once CGPA, GRE and TOEFL "
          "are known they are not significant. This does not mean a SOP is unimportant to universities; it means this "
          "dataset's SOP score carries no extra information about the predicted chance.",
          "<b>These are associations, not guarantees.</b> The model describes patterns in this sample of 500 applicants. Raising "
          "one score will not necessarily raise a particular learner's chance by the stated amount."]),
      P("8.2 Recommendations for Jamboree", h2),
      bullets([
          "<b>Build a what-if estimator.</b> CGPA is hard to change late in the cycle, so highlight the levers a learner can still "
          "move: a GRE or TOEFL retake, research exposure and a stronger LOR. Show the estimated gain for each, using the "
          "coefficients above. This links the prediction tool directly to Jamboree's GRE/TOEFL coaching products.",
          "<b>Show a range, not a single number.</b> Errors are larger for low-chance profiles. In the training data, about 2 residual "
          f"standard deviations is roughly +/-{2*rt['Low fitted']*100:.0f} points for the lowest third of predictions and "
          f"+/-{2*rt['High fitted']*100:.0f} points for the highest third. Because errors are skewed, use empirical error quantiles.",
          "<b>Keep the input form short.</b> Five inputs (GRE, TOEFL, CGPA, LOR strength, research yes/no) give the same accuracy "
          "as seven, which reduces drop-off. University Rating and SOP can stay optional or be removed from the model inputs.",
          "<b>Clamp and sanity-check outputs.</b> Cap predictions to the 0-1 range and warn when inputs fall outside the "
          "training ranges (GRE 290-340, TOEFL 92-120, CGPA 6.8-9.92)."]),
      P("8.3 Additional data to improve the model", h2),
      bullets([
          "<b>Actual outcomes.</b> We do not know whether 'Chance of Admit' is an observed result or an estimate. Real admit/reject "
          "decisions would allow a logistic regression with properly calibrated probabilities.",
          "<b>Richer applicant profile.</b> Work experience, publications and projects, internships, undergraduate major, "
          "backlogs, gap years, and a quality score for essays and recommendation letters; the 0-5 SOP/LOR scores are coarse.",
          "<b>Target-programme context.</b> Which university and programme the learner is applying to, the application round "
          "and funding or scholarship requests. The meaning of 'University Rating' (the applicant's university or the target "
          "university) should also be clarified, as it affects how the tool is used.",
          "<b>More data and recent cycles.</b> 500 rows is small; more rows and regular refreshes will improve stability and "
          "capture changes in admission standards."]),
      P("8.4 Implementation and expected business benefit", h2),
      bullets([
          "<b>Deployment.</b> Serve the final equation behind the website feature, log inputs and outputs, and monitor drift in "
          "the score distributions and in the error against any outcomes learners report back. Retrain each admission cycle.",
          "<b>Validation before launch.</b> A/B test the estimator against the current experience on engagement and "
          "enquiry-to-enrolment conversion, and review results for fairness across applicant groups.",
          "<b>Benefits.</b> More engaging, personalised guidance; better lead quality (learners see exactly which test or "
          "profile improvement matters); a data-led way for counsellors to prioritise sessions; and a clear route to "
          "cross-sell GRE/TOEFL preparation and research mentoring to learners whose estimates would gain most.",
          "<b>Limits to communicate.</b> It is an estimate with an error range, built on a small sample and unchecked for how "
          "the target was produced, and should be presented as guidance, not a promise of admission."])]

# ================================================================== APPENDIX
S += [PageBreak(), P("Appendix: full statsmodels outputs", h1), P("A.1 OLS with all seven predictors", h2),
      Preformatted(R["ols_full_summary"], mono), Spacer(1, 8), P("A.2 Final OLS model (five predictors)", h2),
      Preformatted(R["ols_red_summary"], mono)]

# keep each figure/table together with its caption
S2, i = [], 0
while i < len(S):
    nxt = S[i + 1] if i + 1 < len(S) else None
    if isinstance(S[i], (Image, Table)) and isinstance(nxt, Paragraph) and nxt.style.name == "cap":
        S2.append(KeepTogether([S[i], nxt])); i += 2
    else:
        S2.append(S[i]); i += 1
doc.build(S2)
print("built", OUT)
