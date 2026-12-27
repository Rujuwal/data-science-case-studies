import pickle, re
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

OUT = "Scaler_Clustering_RujuwalGarg.pdf"
R = pickle.load(open("prep_results.pkl", "rb"))
M = pickle.load(open("manual_results.pkl", "rb"))
C = pickle.load(open("cluster_results.pkl", "rb"))
df = pd.read_pickle("clustered.pkl")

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
cap = ParagraphStyle("cap", parent=small, fontName="Helvetica-Oblique", alignment=1, spaceAfter=8)


def P(t, s=body): return Paragraph(t, s)
def bullets(items, s=body):
    return ListFlowable([ListItem(Paragraph(i, s), leftIndent=12) for i in items], bulletType="bullet", bulletFontSize=6, leftIndent=12, bulletOffsetY=-1)
def fig(path, w_cm=15.5):
    im = PILImage.open(path); w, h = im.size
    return Image(path, width=w_cm * cm, height=w_cm * cm * h / w)
def pct(x, d=1): return f"{x * 100:.{d}f}%"
def n0(x): return f"{int(round(x)):,}"
def lk(x): return f"{x / 1e5:.1f}"
def table(rows, colw=None, hdr=True, left=(0,), font=8, spans=None):
    data = []
    for ri, r in enumerate(rows):
        if hdr and ri == 0:
            data.append([Paragraph(str(c), cellb if ci in left else cellbc) for ci, c in enumerate(r)])
        else:
            data.append([Paragraph(str(c), cell) if isinstance(c, str) and len(str(c)) > 26 else c for c in r])
    t = Table(data, colWidths=colw, repeatRows=1 if hdr else 0)
    st = [("FONTSIZE", (0, 0), (-1, -1), font), ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
          ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#c4ccd8")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5), ("ALIGN", (0, 0), (-1, -1), "CENTER")] + \
         [("ALIGN", (c, 0), (c, -1), "LEFT") for c in left]
    if hdr:
        st += [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
               ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT])]
    if spans: st += spans
    t.setStyle(TableStyle(st)); return t
def dfrows(d, cols=None, fmt=None):
    cols = cols or list(d.columns)
    rows = [cols]
    for _, r in d[cols].iterrows():
        rows.append([str(r[c]) if not isinstance(r[c], float) else (fmt or {}).get(c, "{:.1f}").format(r[c]) for c in cols])
    return rows


def footer(canvas, doc):
    canvas.saveState(); canvas.setFont("Helvetica", 7.5); canvas.setFillColor(GREY)
    canvas.drawString(1.8 * cm, 1.1 * cm, "Scaler | Learner profiling with manual and unsupervised clustering")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"Page {doc.page}")
    canvas.setStrokeColor(colors.HexColor("#d5dbe5")); canvas.line(1.8 * cm, 1.5 * cm, A4[0] - 1.8 * cm, 1.5 * cm); canvas.restoreState()


doc = BaseDocTemplate(OUT, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.9 * cm,
                      title="Scaler: Learner Clustering", author="Rujuwal Garg")
doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f", leftPadding=0, rightPadding=0,
                                                         topPadding=0, bottomPadding=0)], onPage=footer)])
W = doc.width

# ---------------------------------------------------------------- numbers used in the text
raw_n = R["raw_shape"][0]; fin = R["rows_final"]
lev = M["levels"]
mb = M["median_by_tier"]
ncomp = R["n_companies"]; nlearn = R["n_learners"]
csz = R["company_size_desc"]
top10_share = R["top_companies_n"].sum() / fin
fam = R["family_counts"]
dc = R["describe_clean"]
mean_ctc, med_ctc = dc.loc["ctc", "mean"], dc.loc["ctc", "50%"]
km_prof, centers = C["km_profile"], C["centroids_std"]
i_senior, i_stale = centers["yoe"].idxmax(), centers["ctc_age"].idxmax()
i_large, i_small = centers["company_size"].idxmax(), centers["company_size"].idxmin()
i_rest = [i for i in centers.index if i not in (i_senior, i_stale, i_large, i_small)][0]
NAMES = {i_senior: "Senior high earners", i_stale: "Stale-record mid-career", i_large: "Juniors at very large employers",
         i_small: "Small-company, lower pay", i_rest: "Well paid at high-paying firms"}
DESC = {i_senior: "Experienced (about 14 years), highest CTC, mostly Tier 1; includes the leadership roles",
        i_stale: "CTC last updated years ago (about 2.3 SD older than average); mid-career",
        i_large: "Junior, lowest pay, working at the largest employers whose learners are paid the least",
        i_small: "Very small employers (median 2 learners), low company pay level and CTC",
        i_rest: "Early to mid career at companies with the highest peer pay; second highest CTC"}
ELB = C["elbow"]

S = []
# ================================================================= title + summary
S += [P("Business Case: Scaler - Clustering", title),
      P("Profiling learners by company, job position and experience | Rujuwal Garg", subtitle),
      P("1. Executive summary", h1),
      P(f"The data hold {raw_n:,} records of learners at {R['nunique_raw']['company_hash']:,} anonymised companies. After cleaning, {fin:,} records ({nlearn:,} learners, {ncomp:,} companies) remain. "
        "CTC is assumed to be annual pay in INR; 1 lakh = 100,000."),
      bullets([
          f"<b>Pay rises with experience, but role and employer also matter a great deal.</b> Median CTC is {R['med_by_yoe'][0]:.0f} lakh at 0-2 years, {R['med_by_yoe'][10]:.0f} lakh at 10 years and {R['med_by_yoe'][20]:.0f} lakh at 20 years. "
          f"Leadership, architect and management roles earn about {R['med_by_family']['Leadership / Mgmt'] / R['med_by_family']['Software Dev']:.1f} times the median software developer ({R['med_by_family']['Leadership / Mgmt']:.0f} vs {R['med_by_family']['Software Dev']:.0f} lakh).",
          f"<b>Manual clustering:</b> each learner was compared with the pay quartiles of peers in the same company (<b>Tier</b>), company and job position (<b>Class</b>), and company, job position and experience (<b>Designation</b>). "
          f"Tier 1 learners (top quartile of their company) have a median CTC of {lk(mb[1.0])} lakh against {lk(mb[3.0])} lakh for Tier 3. "
          f"Flags could be set for {pct(lev['Tier']['coverage'], 0)}, {pct(lev['Class']['coverage'], 0)} and {pct(lev['Designation']['coverage'], 0)} of records, because most companies have very few learners.",
          f"<b>Top employers by median CTC</b> are {M['top_companies']['Company'].iloc[0]}, {M['top_companies']['Company'].iloc[1]} and {M['top_companies']['Company'].iloc[2]} "
          f"(median {M['top_companies']['Median (lakh)'].iloc[0]}, {M['top_companies']['Median (lakh)'].iloc[1]} and {M['top_companies']['Median (lakh)'].iloc[2]} lakh), among the {M['n_big_companies']} companies with at least 30 records.",
          f"<b>Unsupervised clustering:</b> K-means with k = {C['K']} (elbow and best silhouette) and Ward hierarchical clustering give five readable segments: "
          f"{', '.join(NAMES[i].lower() for i in km_prof.sort_values('median_ctc_lakh').index)}. The structure is real (Hopkins statistic {C['hopkins_marg'][0]:.2f} against {C['hopkins_noise_marg'][0]:.2f} for structure-free data) but overlapping (silhouette {C['km_sil']:.2f}).",
          "<b>Recommendation in one line:</b> use the flags as peer benchmarks for learners, aim advanced and leadership programmes at the senior and high-paying segments, target the juniors at very large employers with upskilling, "
          "and fix data capture (a quarter of job positions are blank)."]),
      Spacer(1, 4)]

# ================================================================= 2. problem and data
S += [P("2. Problem statement and data", h1),
      P("Scaler wants to know which companies and positions are the best places to work, using the learners it already has. The task is to group learners with similar profiles: first by hand (company, job position and years of experience), "
        "then with K-means and hierarchical clustering, and to turn the groups into advice for the business."),
      P("2.1 Data dictionary", h2)]
dd = [["Column", "Meaning", "Type", "Missing", "Unique values"],
      ["company_hash", "Anonymised current employer", "text", f"{R['missing_raw']['company_hash']} ({R['missing_pct']['company_hash']}%)", f"{R['nunique_raw']['company_hash']:,}"],
      ["email_hash", "Anonymised learner id", "text", "0", f"{R['nunique_raw']['email_hash']:,}"],
      ["orgyear", "Year employment started", "float", f"{R['missing_raw']['orgyear']} ({R['missing_pct']['orgyear']}%)", f"{R['nunique_raw']['orgyear']}"],
      ["ctc", "Current CTC (assumed annual, INR)", "int", "0", f"{R['nunique_raw']['ctc']:,}"],
      ["job_position", "Job profile in the company", "text", f"{R['missing_raw']['job_position']:,} ({R['missing_pct']['job_position']}%)", f"{R['nunique_raw']['job_position']:,}"],
      ["ctc_updated_year", "Year the CTC was last updated", "float", "0", f"{R['nunique_raw']['ctc_updated_year']}"]]
S += [table(dd, colw=[3.2 * cm, 6 * cm, 1.4 * cm, 3 * cm, 3.4 * cm], left=(0, 1), font=7.8),
      P("Table 1: The dataset has 7 columns, including an unnamed index that was dropped, and 205,843 rows.", cap),
      P("<b>Assumptions.</b> (1) A row is one learner-job record, so one learner (email) can appear more than once. "
        "(2) Years of experience = 2021 - orgyear, because 2021 is the latest year in the data (the snapshot year). Using the calendar year instead would add the same constant to every learner and would not change any group or ranking, only the labels "
        "('5-7 years' would mean a later start year). (3) CTC is in INR per year; the data dictionary does not state the unit.")]

# ================================================================= 3. EDA
S += [P("3. Exploratory data analysis", h1), P("3.1 Structure and characteristics", h2),
      P(f"The file has {raw_n:,} rows and 7 columns (6 once the index is removed): three numeric (orgyear, ctc, ctc_updated_year) and three text columns. "
        f"orgyear and ctc_updated_year are stored as decimals but are whole years, so they were converted to integers after cleaning. job_position, company_hash and email_hash are text; "
        "job_position has the most values (1,016 distinct), which signals free-text entry with inconsistent spelling (for example 'Fullstack Engineer', 'FullStack Engineer' and 'Fullstack devloper')."),
      P("3.2 Unique emails and how often an email repeats", h2)]
ef = R["email_freq"]; nu = R["n_unique_email"]
ef_rows = [["Records per email", "1", "2", "3", "4", "5 or more"],
           ["Emails", f"{ef[1]:,}", f"{ef[2]:,}", f"{ef[3]:,}", f"{ef[4]:,}", f"{ef[ef.index >= 5].sum():,}"],
           ["Share of emails", pct(ef[1] / nu), pct(ef[2] / nu), pct(ef[3] / nu), pct(ef[4] / nu), pct(ef[ef.index >= 5].sum() / nu)]]
S += [table(ef_rows, colw=[4 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm]), P("Table 2: Frequency of email hashes.", cap),
      P(f"There are {nu:,} unique emails in {raw_n:,} rows. {pct(ef[1] / nu, 0)} of learners appear once and {pct(1 - ef[1] / nu, 0)} appear two or more times (maximum {R['email_max']}). "
        "<b>Observation.</b> Repeated emails are mostly different records of the same learner: a new employer, a new CTC in a later year or both. Some are the same record twice, where one copy has a blank job position "
        f"and the other has it filled ({R['near_dups']:,} such rows, removed in section 4.2). <b>Inference.</b> Counting rows as learners would overstate the numbers, so the lists of top and bottom employees below keep one row (the best matching one) per email.")]

S += [P("3.3 Missing values, duplicates and impossible values (raw data)", h2)]
mv = [["Check", "Result", "What it means"],
      ["Missing company_hash", f"{R['missing_raw']['company_hash']} rows ({R['missing_pct']['company_hash']}%)", "Cannot be placed in any company group, so dropped"],
      ["Missing orgyear", f"{R['missing_raw']['orgyear']} rows ({R['missing_pct']['orgyear']}%)", "Imputed (section 4.4)"],
      ["Missing job_position", f"{R['missing_raw']['job_position']:,} rows ({R['missing_pct']['job_position']}%)", "Large share; partly resolved from twin rows, the rest labelled 'unknown'"],
      ["Exact duplicate rows (ignoring the index)", f"{R['dups_exact']}", "Dropped"],
      ["orgyear outside 1970-2021", f"{R['orgyear_invalid']:,} rows after cleaning duplicates", f"Values such as 0, 1, 38, 2106 and 20165; set to missing and imputed"],
      ["orgyear later than ctc_updated_year", f"{R['orgyear_gt_update']:,} rows", "Kept; the learner joined after the year of the last update on file, so the pay may relate to a previous job"],
      ["CTC", f"min {R['describe_raw'].loc['ctc', 'min']:.0f}, 99th pct {lk(R['describe_raw'].loc['ctc', '99%'])} lakh, max {R['describe_raw'].loc['ctc', 'max'] / 1e7:.0f} crore", "Impossible extremes; see section 4.3"]]
S += [table(mv, colw=[5 * cm, 4.6 * cm, 7.4 * cm], left=(0, 1, 2), font=7.6), P("Table 3: Data quality checks on the raw file.", cap)]

S += [P("3.4 Univariate analysis", h2), fig("figs/uni_num.png", 16), P("Figure 1: Distribution of CTC (original and log scale) and years of experience, after cleaning.", cap),
      P(f"<b>CTC</b> is strongly right-skewed (skewness {R['skew_ctc']:.1f} on the original scale): the median is {lk(med_ctc)} lakh and the mean {lk(mean_ctc)} lakh, with a long tail of high earners. "
        f"On the log scale the distribution is close to symmetric (skewness {R['skew_logctc']:.2f}), which is why log CTC is used for clustering. Round numbers (4, 5, 6, 8, 10 lakh) are over-represented: CTC is self-reported and rounded. "
        f"<b>Experience</b> has a median of {dc.loc['yoe', '50%']:.0f} years, a mean of {dc.loc['yoe', 'mean']:.1f} and is skewed to juniors (75% have 8 years or fewer; maximum {dc.loc['yoe', 'max']:.0f})."),
      fig("figs/uni_cat.png", 16), P("Figure 2: Most common job positions, role families and the year of the last CTC update.", cap),
      P(f"Backend and full-stack engineers dominate. Grouping the {R['job_mapped_unique']} cleaned job titles into role families, <b>software development makes up {fam['Software Dev'] / fin * 100:.0f}%</b> of records, 'unknown' {fam['Unknown'] / fin * 100:.0f}%, "
        f"other roles {fam['Other'] / fin * 100:.0f}%, leadership and management {fam['Leadership / Mgmt'] / fin * 100:.0f}%, data and ML {fam['Data / ML'] / fin * 100:.0f}%, DevOps and support {fam['DevOps / Support'] / fin * 100:.0f}% and QA {fam['QA / Test'] / fin * 100:.0f}%. "
        f"About {(df['ctc_updated_year'] >= 2019).mean() * 100:.0f}% of records had their CTC updated in 2019 or later, with a spike in 2019, so the data mostly describe recent pay."),
      fig("figs/uni_company.png", 16), P("Figure 3: The 12 largest companies and the spread of company sizes.", cap),
      P(f"Company representation is extremely uneven: the median company has {csz['50%']:.0f} record, only {R['company_ge3']:,} of {ncomp:,} companies have 3 or more and {R['company_ge30']} have 30 or more. "
        f"The largest company has {csz['max']:,.0f} records and the ten largest account for {top10_share * 100:.0f}% of all records. This matters for the manual clustering: peer comparisons are only reliable inside the larger companies.")]

S += [P("3.5 Bivariate analysis", h2), fig("figs/bi_ctc.png", 16), P("Figure 4: CTC against experience, role family and CTC update year.", cap),
      P(f"<b>CTC and experience</b> rise together (median {R['med_by_yoe'][0]:.0f}, {R['med_by_yoe'][5]:.1f}, {R['med_by_yoe'][10]:.0f}, {R['med_by_yoe'][15]:.0f} and {R['med_by_yoe'][20]:.0f} lakh at 0, 5, 10, 15 and 20 years) but the band widens with seniority; "
        f"the correlation between log CTC and experience is only {R['corr'].loc['log_ctc', 'yoe']:.2f}, so experience explains a modest part of pay. "
        f"<b>Role family</b> separates pay more than anything else: leadership and management has a median of {R['med_by_family']['Leadership / Mgmt']:.0f} lakh; data/ML and software development are about 10; QA and 'other' roles about 7. "
        f"The <b>update year</b> pattern (median {R['med_by_year'][2015]:.0f} lakh for 2015 updates and {R['med_by_year'][2021]:.0f} for 2021) is a mix effect, not a pay cut: records updated long ago belong to more experienced learners "
        f"(correlation between experience and years since the update {R['corr'].loc['yoe', 'ctc_age']:.2f})."),
      fig("figs/bi_box.png", 15.5), P("Figure 5: CTC distribution (log scale) for the 10 most common job positions.", cap),
      P(f"Among common positions, engineering leadership has the highest median ({R['med_top_jobs']['engineering leadership']:.0f} lakh), then backend engineer and data scientist ({R['med_top_jobs']['backend engineer']:.0f} lakh each), "
        f"DevOps ({R['med_top_jobs']['devops engineer']:.0f}), full-stack ({R['med_top_jobs']['fullstack developer']:.1f}) and QA ({R['med_top_jobs']['qa engineer']:.0f}). Spreads within every position are wide (whiskers cover more than a factor of 10), "
        "which means company and experience matter alongside role."),
      fig("figs/bi_hex.png", 15.5), P("Figure 6: Density of CTC against experience (left) and correlation of the numeric variables (right).", cap),
      P("The hexbin shows one dense band that climbs gently with experience, plus a spread of very high earners at every level. "
        "The update year and years since update are perfectly negatively correlated (they carry the same information), so only one is used later.")]

S += [P("3.6 Outliers and ranges", h2), fig("figs/outliers.png", 15.5), P("Figure 7: Raw log CTC with the outlier fences (left) and orgyear values (right).", cap),
      P(f"Raw CTC ranges from {R['describe_raw'].loc['ctc', 'min']:.0f} to {R['describe_raw'].loc['ctc', 'max']:,.0f} (100 crore). Values like 2 or 1 billion are typing errors, not salaries. "
        f"Outliers were found on the log scale with fences at 2 times the interquartile range, which is INR {R['ctc_fences'][0] / 1e5:.2f} lakh to INR {R['ctc_fences'][1] / 1e5:.0f} lakh. "
        f"That removes {R['ctc_out_low']:,} low and {R['ctc_out_high']:,} high rows ({(R['ctc_out_low'] + R['ctc_out_high']) / R['rows_after_dedup'] * 100:.1f}% of rows). "
        f"The orgyear histogram shows most start years between {R['describe_raw'].loc['orgyear', '1%']:.0f} and 2021 (1st to 99th percentile) and a small cluster of impossible values (0 to 6, 38, and years from 2022 to 20165) which cannot be real start years.")]

# ================================================================= 4. preprocessing
S += [P("4. Data preprocessing", h1), P("4.1 Cleaning text with regex", h2),
      P("The brief's regex <font face='Courier'>re.sub('[^A-Za-z0-9 ]+', '', text)</font> was applied to company and job names, followed by collapsing repeated spaces, trimming and lower-casing."),
      bullets([
          f"<b>Company names:</b> no special characters were present, but {R['company_changed_by_regex']:,} rows had double spaces inside the name. Cleaning merged {R['company_unique_before_rx'] - R['company_unique_after_rx']} names that were really the same company "
          f"({R['company_unique_before_rx']:,} to {R['company_unique_after_rx']:,} distinct values). Without this step, one company would be split into two groups and its peer statistics would be wrong.",
          f"<b>Job positions:</b> {R['job_changed_by_regex']:,} rows changed (for example 'Co-founder' to 'cofounder', 'Software Engineer (Android)' to 'software engineer android', 'Sr.' to 'sr'). "
          f"Distinct values fell from {R['job_raw_unique']:,} to {R['job_rx_unique']}. The provided mapping file (<i>scaler_job_positions_mapping</i>) was then applied; it covers {R['job_mapping_cover'] * 100:.1f}% of the cleaned titles and "
          f"collapses rare or garbage entries into 'others', leaving {R['job_mapped_unique']} job positions."]),
      P("4.2 Duplicates", h2),
      P(f"{R['dups_exact']} rows were exact duplicates once the index was ignored and were dropped. A further <b>{R['near_dups']:,} rows</b> were near-duplicates: same email, company, start year, CTC and update year as another row, "
        "but with the job position blank while its twin had it filled. Dropping the blank twin both removes a duplicate and recovers a missing job position. "
        f"After this the data have {R['rows_after_dedup']:,} rows."),
      P("4.3 Missing, invalid and extreme values", h2)]
pp = [["Issue", "Rule", "Rows affected"],
      ["company missing", "dropped (cannot be grouped)", f"{R['company_missing_dropped']}"],
      ["orgyear missing or impossible (outside 1970-2021)", "set to missing, then KNN-imputed", f"{R['orgyear_missing_total']:,}"],
      ["CTC below the lower fence", f"dropped (below {R['ctc_fences'][0] / 1e5:.2f} lakh)", f"{R['ctc_out_low']:,}"],
      ["CTC above the upper fence", f"dropped (above {R['ctc_fences'][1] / 1e5:.0f} lakh)", f"{R['ctc_out_high']:,}"],
      ["job_position still missing", "kept and labelled 'unknown' (not guessed)", f"{R['job_missing_final']:,}"]]
S += [table(pp, colw=[6.8 * cm, 6.2 * cm, 3.4 * cm], left=(0, 1), font=7.8), P(f"Table 4: Rules applied. Final data: {fin:,} rows, {nlearn:,} learners, {ncomp:,} companies.", cap),
      P("<b>Why job position is not imputed.</b> KNN and mean imputation suit numbers. Predicting a job title from pay and experience would invent categories and pollute the position-level analysis, "
        "so rows without a title stay in company-level analysis (Tier) and are excluded from position-level analysis (Class and Designation).")]
S += [P("4.4 KNN imputation of orgyear", h2),
      P(f"orgyear was imputed with a K-nearest-neighbours imputer (k = {R['knn_k']}, simple average) using standardised log CTC, CTC update year and the role family. "
        f"To check that this helps, 3,000 known values were hidden and re-estimated: the mean error was <b>{R['knn_mae']:.2f} years</b> for KNN against {R['median_mae']:.2f} years for filling with the median, so KNN is about {(1 - R['knn_mae'] / R['median_mae']) * 100:.0f}% better. "
        f"A first version without the role family and with k = 5 was worse than the median, so the choice of k and features mattered. {R['orgyear_imputed']:,} values were imputed."),
      P("4.5 Feature engineering", h2),
      bullets([
          "<b>Years of experience</b> = 2021 - orgyear (minimum 0).",
          "<b>Years since CTC update</b> = 2021 - ctc_updated_year.",
          "<b>Role family</b> (7 groups) from the cleaned job title, used for profiling and for imputation.",
          "<b>log10(CTC)</b> and CTC in lakh for display.",
          "<b>Designation, Class and Tier flags</b> and group statistics (section 5), and for clustering a <b>company pay level</b> (average log CTC of the other learners at the same company) and <b>company size</b> (section 6)."])]

# ================================================================= 5. manual clustering
S += [P("5. Manual clustering", h1), P("5.1 Method", h2),
      P("For each learner we compare CTC with the pay of peers, at three levels of peer group. This follows the example workbook given with the case study (company tier: above the 75th percentile = 1, between the 50th and 75th = 2, below the 50th = 3):"),
      bullets(["<b>Tier</b> (company level): peers = all learners at the same company.",
               "<b>Class</b> (company and job position): peers = same company and same job position.",
               "<b>Designation</b> (company, job position and years of experience): peers = same company, position and experience."]),
      P("<b>Flag values.</b> 1 = CTC above the peer group's 75th percentile; 2 = above the median but at or below the 75th percentile; 3 = at or below the median. "
        "A flag is set only if the group has at least 3 records, because percentiles of one or two people are meaningless. The brief words the flag as 'greater than the average'; "
        f"since the mean is pulled up by high earners, only {pct(M['above_mean']['Tier'], 0)}, {pct(M['above_mean']['Class'], 0)} and {pct(M['above_mean']['Designation'], 0)} of flagged learners are above their group's mean at the three levels, "
        "so percentile-based flags are the more balanced choice. The statistics were merged back on the matching keys; every merge was checked to leave the row count unchanged "
        f"({fin:,} rows).")]
cov = [["Flag", "Peer group", "Groups", "Groups with 3+", "Rows flagged", "Flag 1", "Flag 2", "Flag 3"]]
for f_ in ["Designation", "Class", "Tier"]:
    L = lev[f_]; tot = sum(L["counts"].values())
    cov.append([f_, L["label"], f"{L['groups']:,}", f"{L['groups_ok']:,}", f"{L['flagged_rows']:,} ({pct(L['coverage'], 0)})",
                pct(L["counts"][1.0] / tot, 0), pct(L["counts"][2.0] / tot, 0), pct(L["counts"][3.0] / tot, 0)])
S += [table(cov, colw=[2.3 * cm, 4.2 * cm, 1.6 * cm, 2.1 * cm, 2.8 * cm, 1.3 * cm, 1.3 * cm, 1.3 * cm], left=(0, 1), font=7.4),
      P("Table 5: Coverage and distribution of the three flags.", cap),
      P(f"Flag 3 holds {min(v_['counts'][3.0] / sum(v_['counts'].values()) for v_ in lev.values()) * 100:.0f}-{max(v_['counts'][3.0] / sum(v_['counts'].values()) for v_ in lev.values()) * 100:.0f}% of flagged learners at each level, more than half, because 'at or below the median' includes ties at the median, which are common with round salaries. "
        f"Coverage falls as the peer group narrows: {pct(lev['Tier']['coverage'], 0)} of records for Tier, {pct(lev['Class']['coverage'], 0)} for Class and {pct(lev['Designation']['coverage'], 0)} for Designation, since the typical group has 1 record.")]

S += [P("5.2 Five-number summaries by group", h2),
      P(f"The tables show the summary statistics (count, mean, median, quartiles, minimum and maximum, in lakh) for the group levels, for the five largest companies and, as an example of the next levels, for the largest company "
        f"({M['c1'][:22]}) and its backend engineers by experience. The full tables are computed for all groups and merged into the data.")]
def st_rows(t, keys, label=None):
    rows = [(label or keys) + ["Count", "Mean", "Median", "Q1", "Q3", "Min", "Max"]]
    for _, r in t.iterrows():
        rows.append([str(r[k])[:22] for k in keys] + [f"{int(r['count']):,}"] + [lk(r[c]) for c in ["mean", "median", "q1", "q3", "min", "max"]])
    return rows
S += [P("<b>Company level (Tier)</b>", body),
      table(st_rows(M["co_tab"], ["company"], ["Company"]), colw=[4.8 * cm, 1.6 * cm, 1.6 * cm, 1.7 * cm, 1.6 * cm, 1.6 * cm, 1.6 * cm, 1.8 * cm], left=(0,), font=7.4),
      P("Table 6: CTC summary (lakh) for the five largest companies.", cap),
      P("<b>Company and job position level (Class)</b>, largest company", body),
      table(st_rows(M["cj_tab"], ["job"], ["Job position"]), colw=[4.8 * cm, 1.6 * cm, 1.6 * cm, 1.7 * cm, 1.6 * cm, 1.6 * cm, 1.6 * cm, 1.8 * cm], left=(0,), font=7.4),
      P("Table 7: CTC summary (lakh) by job position in the largest company.", cap),
      P("<b>Company, job position and experience level (Designation)</b>, backend engineers in the largest company", body),
      table(st_rows(M["cjy_tab"], ["yoe"], ["Experience (yrs)"]), colw=[4.8 * cm, 1.6 * cm, 1.6 * cm, 1.7 * cm, 1.6 * cm, 1.6 * cm, 1.6 * cm, 1.8 * cm], left=(0,), font=7.4),
      P("Table 8: CTC summary (lakh) by years of experience for backend engineers in the largest company (first rows).", cap),
      P(f"In the largest company the median CTC is low ({lk(M['co_tab']['median'].iloc[0])} lakh) but the maximum is very high, so the mean is pulled above the median: group medians and percentiles are used for flags for exactly this reason. "
        f"The third-largest company has a median of {lk(M['co_tab']['median'].iloc[2])} lakh, so company size does not determine pay level."),
      P("5.3 The flags and what they show", h2), fig("figs/flags.png", 14.2), P("Figure 8: Share of learners in each flag value at the three peer-group levels (1 = top quartile of the peer group, 3 = at or below its median).", cap),
      fig("figs/tier_mix.png", 14.2), P("Figure 9: Company Tier by role family and by experience band.", cap)]
tf = M["tier_by_family"]; ty = M["tier_by_yoe"]
S += [P(f"<b>Insights.</b> Tier 1 learners earn a median of {lk(mb[1.0])} lakh, Tier 2 {lk(mb[2.0])} lakh and Tier 3 {lk(mb[3.0])} lakh. "
        f"<b>Role matters:</b> {tf.loc['Leadership / Mgmt', 1.0]:.0f}% of leadership and management learners are Tier 1 in their company, compared with {tf.loc['QA / Test', 1.0]:.0f}% of QA, {tf.loc['DevOps / Support', 1.0]:.0f}% of DevOps and support, "
        f"{tf.loc['Software Dev', 1.0]:.0f}% of software developers and {tf.loc['Data / ML', 1.0]:.0f}% of data/ML learners. "
        f"<b>Experience:</b> Tier 1 share is {ty.loc['2-3', 1.0]:.0f}% at 2-3 years, {ty.loc['6-8', 1.0]:.0f}% at 6-8, {ty.loc['9-12', 1.0]:.0f}% at 9-12 and {ty.loc['13+', 1.0]:.0f}% at 13 and more years, while {ty.loc['13+', 3.0]:.0f}% of 13+ year learners are still Tier 3. "
        f"So the Tier 1 share climbs mainly after year 8, yet about {ty.loc['6-8', 3.0]:.0f}% of 6-8 year learners and {ty.loc['9-12', 3.0]:.0f}% of 9-12 year learners earn at or below their company median: "
        "a clear audience for upskilling. "
        f"Tier and Class agree for {M['tier_class_agree'] * 100:.0f}% of learners that have both, so a learner who is paid well relative to the company is usually also paid well relative to their position.")]

# ---- Top-N questions
S += [P("5.4 Answers to the business questions", h2),
      P("Each learner appears once per list (the best record per email). Companies are anonymised hashes. Ties in CTC are ordered by how far the CTC is from the peer median (largest gap first for top lists, smallest for bottom lists). "
        "Experience is 2021 minus start year.")]
t1 = M["q_tier1_top"].copy(); t1.insert(0, "#", range(1, len(t1) + 1))
S += [P("<b>Q1. Top 10 employees earning more than most of the employees in their company (Tier 1)</b>", body),
      table(dfrows(t1), colw=[0.8 * cm, 4.5 * cm, 4.2 * cm, 2 * cm, 2.3 * cm, 3.2 * cm], left=(1, 2), font=7.4),
      P(f"Table 9: Ten highest-paid Tier 1 learners, at {t1['CTC (lakh)'].astype(float).min():.0f}-{t1['CTC (lakh)'].astype(float).max():.0f} lakh, the top of the accepted range (fence {lk(R['ctc_fences'][1])} lakh); their company medians are {t1['Peer median (lakh)'].astype(float).min():.1f}-{t1['Peer median (lakh)'].astype(float).max():.1f} lakh.", cap)]
t3 = M["q_tier3_bottom"].copy(); t3.insert(0, "#", range(1, len(t3) + 1))
S += [P("<b>Q4. Bottom 10 employees earning less than most of the employees in their company (Tier 3)</b>", body),
      table(dfrows(t3), colw=[0.8 * cm, 4.5 * cm, 4.2 * cm, 2 * cm, 2.3 * cm, 3.2 * cm], left=(1, 2), font=7.4),
      P(f"Table 10: Ten lowest-paid Tier 3 learners, all at about {t3['CTC (lakh)'].astype(float).min():.1f} lakh, just above the lower fence ({R['ctc_fences'][0] / 1e5:.2f} lakh). Values this low may be data-entry errors (for example monthly pay).", cap)]

def multi_table(dd_, cos, cols=("Exp (yrs)", "CTC (lakh)"), n=10):
    head1 = [""] + sum([[c[:20], ""] for c in cos], [])
    head2 = ["#"] + list(cols) * len(cos)
    rows = [head1, head2]
    for i in range(n):
        r = [str(i + 1)]
        for c in cos:
            d = dd_[c]
            r += [str(d.iloc[i][cols[0]]), str(d.iloc[i][cols[1]])] if i < len(d) else ["-", "-"]
        rows.append(r)
    spans = [("SPAN", (1 + 2 * j, 0), (2 + 2 * j, 0)) for j in range(len(cos))]
    t = table(rows, colw=[0.8 * cm] + [(W - 0.8 * cm) / (2 * len(cos))] * (2 * len(cos)), font=7.4, spans=spans + [("BACKGROUND", (0, 1), (-1, 1), NAVY), ("TEXTCOLOR", (0, 1), (-1, 1), colors.white),
                                                                                                                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"), ("ROWBACKGROUNDS", (0, 2), (-1, -1), [colors.white, LIGHT])], left=())
    return t
dsc = M["ds_cos"]
S += [P(f"<b>Q2. Top 10 data scientists in each company earning more than their peers (Class 1)</b>", body),
      multi_table(M["q_ds_top"], dsc),
      P(f"Table 11: The three companies with the most data scientists ({', '.join(f'{c} ({M['ds_counts'][c]})' for c in dsc)}); CTC in lakh. Across all companies, "
        f"{M['ds_class_counts'][1.0]:,.0f} data scientist records are Class 1, {M['ds_class_counts'][2.0]:,.0f} Class 2 and {M['ds_class_counts'][3.0]:,.0f} Class 3.", cap),
      P(f"<b>Q3. Bottom 10 data scientists in each company earning less than their peers (Class 3)</b>", body),
      multi_table(M["q_ds_bottom"], dsc),
      P("Table 12: Lowest-paid Class 3 data scientists in the same three companies (CTC in lakh). The same method works for any company.", cap)]
q5c = list(M["q5"].keys())
S += [P("<b>Q5. Top 10 backend engineers with 5, 6 or 7 years of experience in each company earning more than their peers (Tier 1)</b>", body),
      multi_table(M["q5"], q5c),
      P(f"Table 13: The three largest companies (CTC in lakh). Across all companies there are {M['q5_total']:,} such Tier 1 backend records in {M['q5_companies']:,} companies; each company's list is produced the same way.", cap)]
S += [P("<b>Q6. Top 10 companies by CTC</b>", body),
      table(dfrows(M["top_companies"].reset_index(drop=True)), colw=[4.8 * cm, 1.8 * cm, 2.4 * cm, 2.4 * cm, 2.8 * cm, 2.4 * cm], left=(0,), font=7.6),
      P(f"Table 14: Companies ranked by median CTC, among the {M['n_big_companies']} companies with at least 30 records (so that one outlier cannot decide the rank). Ranking by mean instead keeps {M['overlap_mean_median']} of these 10.", cap),
      P(f"Companies with fewer records can rank higher on a few salaries (for example the best 3-record company has a median of {M['top_small_median'].iloc[0]['median'] / 1e5:.0f} lakh) but those are too small to trust.")]
S += [P("<b>Q7. Top 2 positions in every company (by median CTC)</b>", body),
      table(dfrows(M["top2_positions"]), colw=[4.6 * cm, 1.4 * cm, 5 * cm, 2.2 * cm, 2.8 * cm], left=(0, 2), font=7.6),
      P(f"Table 15: Top two positions in the five largest companies. A position counts if it has at least 3 records in the company, and {M['n_comp_two_positions']:,} companies have at least two such positions.", cap)]
r1 = M["rank1_job_share"]
tp = M["top_positions"]; bp = M["bottom_positions"]
S += [P(f"Across those {M['rank1_n']:,} companies, the position with the highest median is <b>{r1.index[0]}</b> in {r1.iloc[0]:.0f}% of them, <b>{r1.index[1]}</b> in {r1.iloc[1]:.0f}%, <b>{r1.index[2]}</b> in {r1.iloc[2]:.0f}% and {r1.index[3]} in {r1.iloc[3]:.0f}%. "
        f"Across the whole dataset (positions with at least 100 records) the best-paid positions are {', '.join(f'{j} ({m / 1e5:.0f} lakh)' for j, m in zip(tp.index[:4], tp['median'][:4]))}, "
        f"and the lowest are {', '.join(f'{j} ({m / 1e5:.1f} lakh)' for j, m in zip(bp.index[::-1][:3], bp['median'][::-1][:3]))}.")]

# ================================================================= 6. unsupervised
S += [P("6. Unsupervised clustering", h1), P("6.1 Encoding and standardisation", h2),
      P("Company has 35,852 values, so one-hot encoding would add tens of thousands of columns. Company is therefore encoded by two numbers: <b>company pay level</b> (average log CTC of the <i>other</i> learners at the company, "
        f"so a learner's own pay is not leaked; the {C['peer_pay_missing']:,} learners alone at their company get the overall average) and <b>company size</b> (log10 of the number of records). "
        "Job position was tested in three ways, with the results below. All features were standardised (mean 0, standard deviation 1) with StandardScaler before clustering.")]
def best_k(path):
    best = None
    for line in open(path):
        m_ = re.match(r"k (\d+) (\d+) ([\d.]+) ([\d.]+)", line)
        if m_ and (best is None or float(m_.group(3)) > best[1]): best = (int(m_.group(1)), float(m_.group(3)))
    return best
v = {"one-hot": best_k("cluster.log"), "label": best_k("c_label.log"), "pay": best_k("c_pay.log"), "num": (C["K"], float(ELB["silhouette"].max()))}
vt = [["Role encoding tried", "Best k", "Silhouette", "Result"],
      ["One-hot role family (7 columns)", v["one-hot"][0], f"{v['one-hot'][1]:.2f}", "Rejected: every cluster is exactly one role family (the 0/1 columns dominate the distances), so pay and experience play no part"],
      ["Label-encoded role family (ordered by average pay)", v["label"][0], f"{v['label'][1]:.2f}", "Rejected: lower silhouette, and the ordering imposes a false scale on categories"],
      ["Target encoding (average log CTC of the position)", v["pay"][0], f"{v['pay'][1]:.2f}", "Rejected: repeats the CTC information"],
      ["No role column; role used to profile the clusters", v["num"][0], f"{v['num'][1]:.2f}", "<b>Chosen</b>: best silhouette and the clusters are readable"]]
S += [table(vt, colw=[5.4 * cm, 1.3 * cm, 1.8 * cm, 8.5 * cm], left=(0, 3), font=7.6),
      P("Table 16: Role encoding options. A high silhouette alone is not a good criterion here: the one-hot version scores highest only because the clusters are trivial.", cap),
      P("Final features: log CTC, years of experience, years since CTC update, company pay level, company size (5 columns). Role family, tier and other labels are then used to describe the clusters.")]

S += [P("6.2 Clustering tendency", h2),
      P(f"The Hopkins statistic compares how close real points are to their neighbours with how close random points are to the data: 0.5 means no structure and values near 1 mean clusters. "
        f"Compared with points drawn from the same marginal distributions (which keeps the skewed shape of each feature but removes relationships between them), the data score <b>{C['hopkins_marg'][0]:.2f}</b> "
        f"(standard deviation {C['hopkins_marg'][1]:.2f} over 10 repeats), against {C['hopkins_noise_marg'][0]:.2f} for pure random noise. The classic version, using points spread evenly in the bounding box, gives {C['hopkins'][0]:.2f}, "
        f"but pure noise already scores {C['hopkins_noise'][0]:.2f} on it because the data are bunched in the middle of the box, so it overstates the evidence. The data therefore have real, but not sharply separated, cluster structure.")]
S += [P("6.3 Elbow method and number of clusters", h2), fig("figs/elbow.png", 15.5), P("Figure 10: Elbow plot and silhouette scores for k = 2 to 10 (K-means on all rows).", cap)]
el = [["k", "2", "3", "4", "5", "6", "7", "8"],
      ["Inertia (thousands)"] + [f"{x / 1e3:,.0f}" for x in ELB["inertia"][:7]],
      ["Drop vs previous k"] + ["-"] + [f"{x:.1f}%" for x in ELB["inertia_drop_pct"][1:7]],
      ["Silhouette"] + [f"{x:.3f}" for x in ELB["silhouette"][:7]]]
S += [table(el, colw=[3.8 * cm] + [1.9 * cm] * 7, font=7.6), P("Table 17: Elbow and silhouette values.", cap),
      P(f"Each extra cluster lowers the inertia by {min(ELB['inertia_drop_pct'][1:4]):.0f}-{max(ELB['inertia_drop_pct'][1:4]):.0f}% up to k = 5, after which the gain drops to {ELB['inertia_drop_pct'][4]:.1f}% and below: the elbow is at <b>k = 5</b>. The silhouette score peaks at the same value ({ELB['silhouette'][3]:.3f}); "
        "it is modest, as expected when learners differ along a continuous scale of pay and experience, not in sharply separated groups.")]

pk = km_prof.copy(); order = pk.sort_values("median_ctc_lakh").index
S += [P("6.4 K-means clustering (k = 5)", h2), fig("figs/kmeans.png", 15.5), P("Figure 11: K-means clusters in the first two principal components (left) and CTC by cluster (right).", cap), fig("figs/centroids.png", 15.3),
      P("Figure 12: Cluster centres in standardised units (0 = average learner).", cap)]
prow = [["Cluster", "Name", "Learners", "Median CTC (lakh)", "Mean exp (yrs)", "Median company size", "Tier 1", "Main role family"]]
for i in order:
    r = pk.loc[i]
    prow.append([f"C{i}", NAMES[i], f"{int(r['size']):,} ({r['share_pct']:.0f}%)", f"{r['median_ctc_lakh']:.1f}", f"{r['mean_exp']:.1f}", f"{int(r['median_company_size']):,}", f"{r['tier1_pct']:.0f}%", f"{r['top_family']} ({r['top_family_pct']:.0f}%)"])
S += [table(prow, colw=[1.5 * cm, 3.8 * cm, 2.2 * cm, 1.7 * cm, 1.5 * cm, 1.9 * cm, 1.2 * cm, 3.6 * cm], left=(1, 7), font=7.2),
      P("Table 18: K-means profile, ordered from lowest to highest median CTC. Tier 1 is the share of flagged learners in the top quartile of their company.", cap),
      bullets([f"<b>C{i} - {NAMES[i]}:</b> {DESC[i]}." for i in order]),
      P(f"The software-development family is the largest in every cluster, because it is {fam['Software Dev'] / fin * 100:.0f}% of the data. Clusters differ mainly in pay, seniority and employer type, not in role, which is why role was kept out of the features. "
        f"The cluster average silhouette is {C['km_sil']:.2f} and the Davies-Bouldin index {C['km_db']:.2f}.")]

hp = C["hc_profile"]; ct = C["crosstab_km_hc"]
S += [P("6.5 Hierarchical clustering (Ward linkage)", h2),
      P("Hierarchical clustering needs the full distance matrix, which is too large for 174,000 rows, so it was run on a random sample of 6,000 learners (the brief allows this). Ward linkage was used because it also minimises within-cluster variance; "
        f"average and complete linkage gave worse silhouettes ({C['alt_linkage']['average'][0]:.2f} and {C['alt_linkage']['complete'][0]:.2f}) and one very large cluster plus tiny ones."),
      fig("figs/dendro.png", 15.5), P("Figure 13: Dendrogram of the last 30 merges; the dashed line is the cut that gives five clusters.", cap)]
hrow = [["HC cluster", "Learners (sample)", "Median CTC (lakh)", "Mean exp (yrs)", "Closest K-means cluster", "Overlap"]]
for h in hp.sort_values("median_ctc_lakh").index:
    j = ct.loc[h].idxmax(); ov = ct.loc[h, j] / ct.loc[h].sum()
    hrow.append([f"H{h}", f"{int(hp.loc[h, 'size']):,} ({hp.loc[h, 'share_pct']:.0f}%)", f"{hp.loc[h, 'median_ctc_lakh']:.1f}", f"{hp.loc[h, 'mean_exp']:.1f}", f"C{j} {NAMES[j]}", f"{ov * 100:.0f}%"])
agree = ct.max(axis=1).sum() / ct.values.sum()
S += [table(hrow, colw=[2 * cm, 3 * cm, 2.8 * cm, 2.4 * cm, 4.6 * cm, 1.8 * cm], left=(4,), font=7.6),
      P("Table 19: Hierarchical clusters (k = 5) against K-means.", cap),
      P(f"The two methods find the same five groups: {agree * 100:.0f}% of the sampled learners fall in the K-means cluster that best matches their hierarchical cluster (adjusted Rand index {C['ari_hc_km']:.2f}). "
        f"The hierarchical solution is slightly weaker (silhouette {C['hc_sil']:.2f} against {C['km_sil']:.2f}; cophenetic correlation {C['cophenetic']:.2f}), which is normal on a sample with overlapping groups. "
        f"In the dendrogram the first split separates the three higher-paid groups (median CTC of 13 lakh or more; {hp[hp['median_ctc_lakh'] >= 13]['share_pct'].sum():.0f}% of the sample) from the two lower-paid groups, which then split into small-company learners and juniors at very large employers.")]

S += [P("6.6 Insights from the clustering", h2),
      bullets([
          f"<b>Learners are not defined by role but by pay, seniority and employer type.</b> The five segments span {pk['median_ctc_lakh'].min():.1f} to {pk['median_ctc_lakh'].max():.1f} lakh in median CTC.",
          f"<b>Senior high earners</b> ({pk.loc[i_senior, 'share_pct']:.0f}% of learners) are the top segment: {pk.loc[i_senior, 'tier1_pct']:.0f}% are Tier 1 and they contain most of the leadership roles.",
          f"<b>Where you work sets pay as much as how long you have worked.</b> The segment at high-paying firms earns {pk.loc[i_rest, 'median_ctc_lakh']:.0f} lakh with only {pk.loc[i_rest, 'mean_exp']:.0f} years of experience, while juniors at very large employers "
          f"(median company size {int(pk.loc[i_large, 'median_company_size']):,} records) earn {pk.loc[i_large, 'median_ctc_lakh']:.0f} lakh and learners at tiny companies {pk.loc[i_small, 'median_ctc_lakh']:.1f} lakh.",
          f"<b>A group with stale CTC records</b> ({pk.loc[i_stale, 'share_pct']:.0f}% of learners) has not updated its pay for years; their true pay is probably higher than the data show.",
          "<b>The segments are not sharply separated</b> (silhouette about 0.24): treat them as profiles, not as rigid boxes."])]

# ================================================================= 7. insights
tp0 = M["top_companies"]
S += [P("7. Actionable insights and recommendations", h1), P("7.1 What the analysis says", h2),
      bullets([
          f"<b>Pay is shaped by experience, role and employer.</b> Median pay rises by about {(R['med_by_yoe'][10] / R['med_by_yoe'][5] - 1) * 100:.0f}% between 5 and 10 years of experience ({R['med_by_yoe'][5]:.1f} to {R['med_by_yoe'][10]:.0f} lakh); leadership and management roles earn about {R['med_by_family']['Leadership / Mgmt'] / R['med_by_family']['Software Dev']:.1f} times software developers; "
          f"and pay level differs a lot between companies (the top ten by median pay are at {tp0['Median (lakh)'].astype(float).min():.0f}-{tp0['Median (lakh)'].astype(float).max():.0f} lakh against a median of {lk(med_ctc)} overall).",
          f"<b>A large group is paid below its peers for its seniority.</b> About {ty.loc['6-8', 3.0]:.0f}% of learners with 6-8 years and {ty.loc['9-12', 3.0]:.0f}% with 9-12 years are in the bottom half of their company.",
          f"<b>Data science does not pay more than backend engineering in this sample</b> (both about {R['med_top_jobs']['data scientist']:.0f} lakh in median CTC), while data analysts are lower ({df.loc[df['job'] == 'data analyst', 'ctc'].median() / 1e5:.1f} lakh); the strongest uplift is in leadership, architecture and program or product management.",
          f"<b>Five readable learner segments</b> exist, from juniors at very large employers ({pk.loc[i_large, 'median_ctc_lakh']:.0f} lakh) to senior high earners ({pk.loc[i_senior, 'median_ctc_lakh']:.0f} lakh).",
          f"<b>Data quality limits what can be said.</b> {R['missing_pct']['job_position']:.0f}% of job positions were blank, job titles were free text with {R['job_raw_unique']:,} variants, and most companies have a single record."]),
      P("7.2 Recommendations for Scaler", h2),
      bullets([
          "<b>Show each learner a peer benchmark.</b> Use the Tier, Class and Designation flags in learner dashboards and counselling ('you earn more than 60% of people in your position at this company'). "
          "Use the Tier flag only for companies with enough learners (3 or more, ideally 30 or more).",
          f"<b>Aim upskilling at the right segments.</b> Juniors at very large employers ({pk.loc[i_large, 'share_pct']:.0f}% of learners, median {pk.loc[i_large, 'median_ctc_lakh']:.0f} lakh) and the experienced learners who are in Tier 3 are the strongest targets for upskilling programmes; "
          "senior high earners are the audience for architecture, leadership and management content.",
          "<b>Use the top-paying companies and positions for outcomes and partnerships.</b> The top ten companies by median CTC (Table 14) are natural hiring partners and success-story sources; position-level medians "
          "(backend architect, engineering leadership, program and product management) show which target roles give the biggest pay uplift.",
          f"<b>Re-engage learners with stale records</b> ({pk.loc[i_stale, 'share_pct']:.0f}% of learners): ask them to refresh their CTC and job title. This improves the data and also gives a clean before-and-after view of the pay effect of Scaler programmes.",
          "<b>Fix data capture.</b> Use a drop-down of standard job titles (with 'other'), validate start year and CTC (range and unit), store start and end dates for each job and keep one record per learner and period. "
          "This removes the need for most of the cleaning in section 4 and makes peer groups reliable.",
          "<b>Position the data science programme on its real value.</b> Data scientists and backend engineers have the same median pay here, so promote the move to leadership and management roles and the move from analyst to scientist (analysts earn less) separately."]),
      P("7.3 Limits and next steps", h2),
      bullets([
          "<b>Self-reported, anonymised data.</b> Companies are hashes and CTC is rounded and unverified; some values are probably errors even inside the cleaned range.",
          "<b>Peer groups are thin.</b> Only about a third of records have a Designation flag; the flags are strongest for the roughly 650 companies with 30 or more learners.",
          "<b>One snapshot.</b> Pay records are as of 2015-2021 and are not adjusted for inflation; experience is measured to 2021.",
          "<b>Association is not causation.</b> The segments describe learners; they do not show what caused the pay differences.",
          "<b>Next steps:</b> add skills, education and location, standardise job titles, and test whether the segments predict outcomes such as promotion or switching employers."])]

# ---------------------------------------------------------------- group heading+figure+caption together
S2, i = [], 0
while i < len(S):
    nxt = S[i + 1] if i + 1 < len(S) else None
    nn = S[i + 2] if i + 2 < len(S) else None
    if (isinstance(S[i], Paragraph) and S[i].style.name == "h2" and isinstance(nxt, (Image, Table)) and isinstance(nn, Paragraph) and nn.style.name == "cap"):
        S2.append(KeepTogether([S[i], nxt, nn])); i += 3
    elif isinstance(S[i], (Image, Table)) and isinstance(nxt, Paragraph) and nxt.style.name == "cap":
        S2.append(KeepTogether([S[i], nxt])); i += 2
    elif (isinstance(S[i], Paragraph) and S[i].style.name == "body" and isinstance(nxt, (Image, Table)) and isinstance(nn, Paragraph) and nn.style.name == "cap"
          and S[i].text.startswith("<b>Q")):
        S2.append(KeepTogether([S[i], nxt, nn])); i += 3
    else:
        S2.append(S[i]); i += 1
doc.build(S2)
print("built", OUT)
