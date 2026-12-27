import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Image, Table,
                                TableStyle, KeepTogether, ListFlowable, ListItem)
from PIL import Image as PILImage

OUT = "Porter_NeuralNetworkRegression_RujuwalGarg.pdf"
R = pickle.load(open("eda_results.pkl", "rb"))
M = pickle.load(open("model_results.pkl", "rb"))
clean = pd.read_pickle("clean.pkl"); full = pd.read_pickle("full_clean.pkl")
sns.set_theme(style="whitegrid", font_scale=0.9)
BLUE, RED, GREY_, GREEN, ORANGE = "#2f5d8c", "#c0392b", "#8a99a8", "#2e8b57", "#e08e2b"
NN, CL, FN = M["nn"], M["classical"], M["final_nn"]
best = M["best_nn"]

# ---------------------------------------------------------------- extra figures from model results
fig_, ax = plt.subplots(1, 2, figsize=(11.5, 3.5))
for name, v in NN.items():
    ax[0].plot(np.array(v["hist"]["val_loss"]), label=name.split(":")[0], lw=1.2)
ax[0].set_yscale("log"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("validation MSE (scaled target)"); ax[0].set_title("Validation loss of the ten configurations"); ax[0].legend(fontsize=6.5, ncol=2)
ax[1].plot(FN["hist"]["loss"], color=BLUE, label="training loss"); ax[1].plot(FN["hist"]["val_loss"], color=RED, label="validation loss")
ax[1].axvline(FN["best_epoch"] - 1, color=GREY_, ls="--", lw=1, label=f"best epoch ({FN['best_epoch']})"); ax[1].set_yscale("log"); ax[1].set_xlabel("epoch"); ax[1].set_title(f"Final model (config {best.split(':')[0]}): loss curves"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig("figs/loss_curves.png", dpi=170); plt.close()

yt = M["pred_test"]["y"]; p_nn = FN["pred"]; p_rf = M["pred_test"]["rf"]
fig_, ax = plt.subplots(1, 3, figsize=(11.8, 3.6))
for a, p, t, c in zip(ax[:2], [p_rf, p_nn], ["Random forest", "Neural network"], [ORANGE, BLUE]):
    ix = np.random.default_rng(0).choice(len(yt), 6000, replace=False); a.scatter(yt[ix], p[ix], s=3, alpha=.35, color=c); a.plot([30, 100], [30, 100], color="black", lw=1)
    a.set_xlabel("actual minutes"); a.set_ylabel("predicted minutes"); a.set_title(t)
ax[2].hist(yt - p_rf, bins=80, alpha=.55, color=ORANGE, label="Random forest"); ax[2].hist(yt - p_nn, bins=80, alpha=.65, color=BLUE, label="Neural network"); ax[2].set_xlim(-12, 12)
ax[2].set_title("Residuals on the test set (minutes)"); ax[2].legend(fontsize=8)
plt.tight_layout(); plt.savefig("figs/pred_vs_actual.png", dpi=170); plt.close()

imp_rf = M["rf_importance"].head(10).rename(lambda s: s.replace("estimated_store_to_consumer_driving_duration", "est. driving duration")); imp_nn = M["nn_perm_importance"].head(10).rename(lambda s: s.replace("estimated_store_to_consumer_driving_duration", "est. driving duration"))
fig_, ax = plt.subplots(1, 2, figsize=(11.5, 3.4))
ax[0].barh(imp_rf.index[::-1], imp_rf.values[::-1], color=ORANGE); ax[0].set_title("Random forest: impurity importance", fontsize=9); ax[0].tick_params(axis="y", labelsize=7.5)
ax[1].barh(imp_nn.index[::-1], imp_nn.values[::-1], color=BLUE); ax[1].set_title("Neural network: RMSE added when shuffled (min)", fontsize=9); ax[1].tick_params(axis="y", labelsize=7.5)
plt.tight_layout(); plt.savefig("figs/importance.png", dpi=170); plt.close()

# ---------------------------------------------------------------- styles and helpers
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
def pct(x, d=1): return f"{x:.{d}f}%"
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
    canvas.drawString(1.8 * cm, 1.1 * cm, "Porter | Delivery time estimation with neural networks")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"Page {doc.page}")
    canvas.setStrokeColor(colors.HexColor("#d5dbe5")); canvas.line(1.8 * cm, 1.5 * cm, A4[0] - 1.8 * cm, 1.5 * cm); canvas.restoreState()


doc = BaseDocTemplate(OUT, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.9 * cm,
                      title="Porter: Delivery time estimation with neural networks", author="Rujuwal Garg")
doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)], onPage=footer)])
W = doc.width

# ---------------------------------------------------------------- numbers
n_raw, n_cols = R["shape"]; sz = M["sizes"]; tgt = R["target_desc"]
floor_share = float((full.delivery_minutes == full.delivery_minutes.min()).mean() * 100); floor_min = full.delivery_minutes.min()
cl_lr, cl_rf, cl_gb, cl_mb = CL["Linear regression"]["test"], CL["Random forest"]["test"], CL["Gradient boosting"]["test"], CL["Mean baseline"]["test"]
nn_t = FN["test"]; nn_sel = NN[best]
def short(n): return n.split(":")[0]
ts = M["time_split"]; oc = M["outlier_cmp"]
corr = R["corr_target"]
hr = R["by_hour"]["mean"]; dw = R["by_dow"]["mean"]; mk = R["by_market"]["mean"]; pr = R["by_protocol"]["mean"]
dn = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
rf_top = M["rf_importance"].head(4); nn_top = M["nn_perm_importance"].head(4)
def mm(d, k="RMSE"): return f"{d[k]:.2f}"

S = []
# ================================================================================================ 1 summary
S += [P("Business Case: Porter - Delivery Time Estimation with Neural Networks", title),
      P("Regression of delivery time on order, restaurant and partner-availability features | Rujuwal Garg", subtitle),
      P("1. Executive summary", h1),
      P(f"Porter wants to tell customers how long an order will take to arrive, based on what is ordered, from where, and how many delivery partners are available. "
        f"The data have {n_raw:,} deliveries with {n_cols} columns. The target is the delivery time in minutes, built as the difference between the delivery timestamp and the order timestamp. It ranges from {tgt['min']:.0f} to {tgt['max']:.0f} minutes, with a mean of {tgt['mean']:.1f} and a standard deviation of {tgt['std']:.1f}."),
      bullets([
          f"<b>Cleaning.</b> There are no missing values in this copy of the file, but {R['rows_bad']:,} rows ({R['rows_bad'] / n_raw * 100:.2f}%) contain impossible values (negative partner counts, negative prices, a maximum price below the minimum, zero subtotals) and were dropped. "
          f"A 3 x IQR rule then flagged {R['n_outlier_rows']:,} rows ({R['pct_outlier_rows']:.1f}%) as outliers, mostly very large orders.",
          "<b>Features.</b> Hour of day, day of week and a weekend flag from the order time; partner availability ratios (busy ratio, free partners, outstanding orders per partner); average item price; one-hot encoding of market, order protocol, store category, hour and weekday. "
          f"After encoding there are {M['n_features']} input columns.",
          f"<b>Best model.</b> A fully connected neural network ({' > '.join(str(u) for u in FN['cfg']['units'])} ReLU units, Adam, learning rate 0.01) reaches a test RMSE of <b>{nn_t['RMSE']:.2f} minutes</b>, MAE {nn_t['MAE']:.2f} and R-squared {nn_t['R2']:.4f}. "
          f"The random forest reaches RMSE {cl_rf['RMSE']:.2f} (R-squared {cl_rf['R2']:.3f}), linear regression {cl_lr['RMSE']:.2f}, and always predicting the mean {cl_mb['RMSE']:.2f}.",
          f"<b>Hyperparameters.</b> Ten network configurations were compared on the validation set. Adam with a learning rate of 0.01 and ReLU units was best; the others (a lower learning rate, tanh, RMSprop, SGD with momentum, Huber loss, batch normalisation, dropout) were all worse in the same 60 epochs, and dropout hurt most.",
          f"<b>Caveat.</b> Every delivery time is a whole number of minutes, none is shorter than {floor_min:.0f} minutes ({floor_share:.1f}% sit exactly on that floor), and the network explains {nn_t['R2'] * 100:.1f}% of the variance. "
          "Real delivery times are never this predictable, so this file looks synthetic or heavily processed. The method is sound, but the accuracy should not be expected on live data."]),
      Spacer(1, 4)]
rows = [["Model", "Test MSE", "Test RMSE (min)", "Test MAE (min)", "Test R-squared"]]
for nme, d in [("Mean baseline", cl_mb), ("Linear regression", cl_lr), ("Random forest", cl_rf), ("Gradient boosting", cl_gb), (f"Neural network ({short(best)})", nn_t)]:
    rows.append([nme, f"{d['MSE']:.2f}", f"{d['RMSE']:.2f}", f"{d['MAE']:.2f}", f"{abs(d['R2']) if abs(d['R2']) < 5e-5 else d['R2']:.4f}"])
S += [table(rows, colw=[5.2 * cm, 2.6 * cm, 3.2 * cm, 3.0 * cm, 3.0 * cm]), P(f"Table 1. Test-set results on {sz['test_clean']:,} held-out deliveries (outliers removed).", cap)]

# ================================================================================================ 2 problem and data
S += [P("2. Problem statement, data import and structure", h1),
      P("<b>Problem.</b> Estimate, at the moment an order is placed, how many minutes the delivery will take. The estimate is shown to the customer and also drives how many delivery partners to keep available. "
        "It is a supervised regression problem with a continuous target. Success is measured with MSE, RMSE and MAE in minutes."),
      P(f"The file (data_2.csv) has {n_raw:,} rows, one per delivery, and {n_cols} columns, covering orders from {R['date_range'][0]:%d %b %Y} to {R['date_range'][1]:%d %b %Y}, four weeks. "
        f"There are {R['dups']} duplicate rows and {R['null_total']} missing values. The two timestamps are read as text and converted to datetime. Market, order protocol and store category are integer codes; "
        "the store category has 73 codes, the market 6 and the order protocol 7. In the file the partner columns are called <i>dashers</i>; I use <i>partners</i> in the text, as the brief does. The time zone of the timestamps is not stated.")]
rows = [["Column", "Meaning", "Type used"],
        ["market_id", "Market where the restaurant lies", "categorical code"],
        ["created_at, actual_delivery_time", "Order time and delivery time", "datetime"],
        ["store_primary_category", "Restaurant category", "categorical code (73)"],
        ["order_protocol", "How the order was placed (Porter, phone, pre-booked, third party)", "categorical code (7)"],
        ["total_items, num_distinct_items", "Number of items and of distinct items", "integer"],
        ["subtotal", "Final price of the order", "integer"],
        ["min_item_price, max_item_price", "Cheapest and costliest item", "integer"],
        ["total_onshift_dashers", "Partners on duty when the order was placed", "integer"],
        ["total_busy_dashers", "Partners busy with other tasks", "integer"],
        ["total_outstanding_orders", "Orders still to be fulfilled", "integer"],
        ["estimated_store_to_consumer_driving_duration", "Estimated travel time from restaurant to customer (seconds)", "numeric"]]
S += [table(rows, colw=[5.8 * cm, 8.2 * cm, 3.0 * cm], left=(0, 1, 2), font=7.8), P("Table 2. Data dictionary.", cap)]
d0 = R["describe_raw"]
rows = [["Column", "Mean", "Std", "Min", "Median", "Max"]]
for c in ["total_items", "subtotal", "num_distinct_items", "min_item_price", "max_item_price", "total_onshift_dashers", "total_busy_dashers", "total_outstanding_orders", "estimated_store_to_consumer_driving_duration"]:
    r = d0.loc[c]; rows.append([c.replace("estimated_store_to_consumer_driving_duration", "est. driving duration (s)"), f"{r['mean']:.1f}", f"{r['std']:.1f}", f"{r['min']:.0f}", f"{r['50%']:.0f}", f"{r['max']:,.0f}"])
S += [table(rows, colw=[5.8 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.4 * cm]), P("Table 3. Summary statistics of the numeric columns before any cleaning.", cap),
      P("The summary already shows problems: negative counts and prices, a total of 411 items in one order against a median of 3, and a maximum subtotal of 26,800 against a median of 2,224. Section 3 deals with the impossible values and Section 5 with the extreme ones.")]

# ================================================================================================ 3 preprocessing
S += [P("3. Data preprocessing and feature engineering", h1),
      P("<b>Target.</b> Subtracting two pandas datetimes gives a <i>Timedelta</i>, and <i>.dt.total_seconds() / 60</i> turns it into minutes. This is the column to predict."),
      codeblock("df['created_at'] = pd.to_datetime(df['created_at'])\n"
                "df['actual_delivery_time'] = pd.to_datetime(df['actual_delivery_time'])\n"
                "delta = df['actual_delivery_time'] - df['created_at']          # Timedelta\n"
                "df['delivery_minutes'] = delta.dt.total_seconds() / 60\n"
                "df['hour'] = df['created_at'].dt.hour\n"
                "df['dayofweek'] = df['created_at'].dt.dayofweek               # 0 = Monday\n"
                "df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)"),
      P("<b>Hour of day and day of week</b> are taken from the order time with the <i>.dt</i> accessor, with a weekend flag on top. Hour is one-hot encoded and not left as a number, because the hours in the file run from 14 to 23 and then 0 to 7, so a plain number would put 23 and 0 far apart although they are neighbours."),
      P(f"<b>Missing values.</b> The check ({R['null_total']} nulls in all {n_cols} columns) found none. The pipeline still includes the fallback I would use if nulls appeared: the median for numeric and count columns, and the mode for the integer codes. "
        "The market and order-protocol columns are stored as floats, which usually means nulls existed at some stage, and are converted to integers.")]
rows = [["Rule for an impossible value", "Rows"]] + [[k, n0(v)] for k, v in R["rule_counts"].items()] + [["Rows dropped (a row can break several rules)", n0(R["rows_bad"])]]
S += [KeepTogether([table(rows, colw=[11.0 * cm, 3.0 * cm]), P(f"Table 4. Data-quality rules. {R['rows_bad']:,} rows were dropped, leaving {R['n_after_rules']:,}.", cap)]),
      P(f"<b>Rules kept.</b> {R['busy_gt_onshift']:,} rows ({R['busy_gt_onshift'] / n_raw * 100:.0f}%) have more busy partners than partners on shift. That is odd but common (a partner can finish a shift while still on a task), and it is too frequent to be a mistake, so these rows are kept and the ratio is capped. "
        f"In {R['subtotal_lt_maxprice_x_items']:,} rows the subtotal is below the most expensive item times the item count; discounts can explain that, so these rows are kept too."),
      P("<b>Engineered features.</b> "),
      bullets([
          "<i>free_partners</i> = partners on shift minus busy partners.",
          "<i>busy_ratio</i> = busy partners divided by partners on shift (capped at 3). Delivery time is longest when the ratio is near 1, as Section 4 shows.",
          "<i>orders_per_partner</i> = outstanding orders divided by partners on shift (capped at 20), a measure of load.",
          "<i>avg_item_price</i> = subtotal divided by total items."]),
      P("<b>Encoding.</b> Market (6), order protocol (7), store category (73), hour (17 values present) and weekday (7) are one-hot encoded, which adds no false order between codes. "
        f"Together with the {len(M['num_cols'])} numeric columns that gives {M['n_features']} inputs.")]

# ================================================================================================ 4 EDA
S += [P("4. Data visualization", h1)]
S += [KeepTogether([fig("figs/target.png", 16.4), P(f"Figure 1. Delivery time and number of items. The target is right-skewed, with a hard floor at {floor_min:.0f} minutes ({floor_share:.1f}% of deliveries) and a mean of {tgt['mean']:.1f}.", cap)])]
S += [KeepTogether([fig("figs/counts.png", 16.4), P("Figure 2. Count plots of the categorical columns and of the order hour and weekday.", cap)])]
S += [P(f"<b>Counts.</b> Orders come mostly from markets 2 and 4 and from order protocols 1, 3 and 5. The 73 store categories are uneven: the most common holds {R['by_market']['count'].sum() and int(full.store_primary_category.value_counts().iloc[0]):,} orders. "
        "Orders cluster in the evening and night hours as recorded (the file has almost no orders between 07:00 and 14:00), which suggests the timestamps may be in UTC and not local time. "
        "Because the time zone is not documented, hour is used as given."),
      KeepTogether([fig("figs/by_group.png", 16.6), P("Figure 3. Mean delivery time by hour, weekday, market and order protocol.", cap)]),
      P(f"<b>Delivery time by group.</b> Hour matters: the mean ranges from {hr.min():.1f} minutes ({int(hr.idxmin()):02d}h) to {hr.max():.1f} minutes ({int(hr.idxmax()):02d}h). "
        f"Weekday matters much less ({dw.min():.1f} on {dn[int(dw.idxmin())]} to {dw.max():.1f} on {dn[int(dw.idxmax())]}). The markets range from {mk.min():.1f} to {mk.max():.1f} minutes and the order protocols from {pr.min():.1f} to {pr.max():.1f}."),
      KeepTogether([fig("figs/scatter_before.png", 16.2), P("Figure 4. Delivery time against six numeric features (8,000 random orders).", cap)]),
      P("<b>Relationships.</b> Delivery time rises with the estimated driving time, the subtotal and the number of outstanding orders, but with wide scatter, so no single feature explains it. "
        "The busy ratio has a different shape: an inverted V with its peak when the ratio is close to 1, that is, when nearly every partner on shift is already busy. Below 1 there are free partners; above 1 the figures are probably recorded on a different basis. A straight line cannot describe that shape, which is one reason a non-linear model should do better than linear regression.")]
S += [KeepTogether([fig("figs/corr.png", 12.4), P("Figure 5. Correlation matrix of the numeric features and the target.", cap)]),
      P(f"<b>Correlation with delivery time.</b> The strongest are orders per partner ({corr['orders_per_partner']:.2f}), estimated driving duration ({corr['estimated_store_to_consumer_driving_duration']:.2f}), subtotal ({corr['subtotal']:.2f}) and outstanding orders ({corr['total_outstanding_orders']:.2f}). "
        f"Hour has a negative coefficient ({corr['hour']:.2f}) only because of the way the hours are numbered across midnight. The partner columns are strongly correlated with each other (partners on shift, busy partners and outstanding orders), which is why the ratios are more useful than the raw counts.")]

# ================================================================================================ 5 outliers
S += [P("5. Outliers", h1),
      P("<b>Check.</b> Box plots of the target and the nine numeric columns show long upper tails everywhere (Figure 6). Total items reaches 411, subtotal 26,800 and the maximum item price 14,700, while the middle half of each column is a narrow band."),
      KeepTogether([fig("figs/outliers_before.png", 16.6), P("Figure 6. Box plots before outlier removal.", cap)])]
chk = list(R["flag_counts"].keys())
rows = [["Column", "1.5 x IQR", "3 x IQR (used)", "z-score > 3", "Outside 0.1% / 99.9%"]]
for c in chk:
    rows.append([c.replace("estimated_store_to_consumer_driving_duration", "est. driving duration"), n0(R["flag_counts_15"][c]), n0(R["flag_counts"][c]), n0(R["z3_counts"][c]), n0(R["p999_counts"][c])])
S += [KeepTogether([table(rows, colw=[5.4 * cm, 2.6 * cm, 3.0 * cm, 2.6 * cm, 3.4 * cm]), P("Table 5. Number of rows flagged by three methods, column by column.", cap)]),
      P(f"<b>Removal method.</b> I use the IQR rule with a wide fence of 3 x IQR beyond the quartiles, applied to the target and the nine numeric columns. A tighter 1.5 x IQR fence would remove far more rows, and the discrete columns (number of distinct items) have a very small IQR, so it would cut real orders. "
        f"A row is removed if it is an outlier in any of the columns: {R['n_outlier_rows']:,} rows, {R['pct_outlier_rows']:.1f}% of the data, leaving {R['n_clean']:,}. "
        f"The target has only {R['flag_counts']['delivery_minutes']} flagged rows (deliveries longer than {R['fence']['delivery_minutes'][1]:.0f} minutes), so almost all removed rows are unusual orders (very many items, very high prices) and not unusual delivery times.")]
S += [KeepTogether([fig("figs/outliers_after.png", 16.6), P("Figure 7. Box plots after outlier removal.", cap)]),
      KeepTogether([fig("figs/dist_compare.png", 16.2), P("Figure 8. Distributions before (red) and after (green) outlier removal.", cap)])]
da, db = R["describe_after"], R["describe_before"]
rows = [["Column", "Std before", "Std after", "Max before", "Max after", "Skew before", "Skew after"]]
for c in ["delivery_minutes", "total_items", "subtotal", "max_item_price", "total_outstanding_orders", "estimated_store_to_consumer_driving_duration"]:
    rows.append([c.replace("estimated_store_to_consumer_driving_duration", "est. driving duration"), f"{db.loc[c, 'std']:.1f}", f"{da.loc[c, 'std']:.1f}", f"{db.loc[c, 'max']:,.0f}", f"{da.loc[c, 'max']:,.0f}", f"{R['skew_before'][c]:.2f}", f"{R['skew_after'][c]:.2f}"])
S += [table(rows, colw=[5.0 * cm, 2.0 * cm, 2.0 * cm, 2.2 * cm, 2.2 * cm, 2.0 * cm, 2.0 * cm]), P("Table 6. Spread and skewness before and after outlier removal.", cap),
      P(f"<b>Result of the comparison.</b> The tails shrink: the standard deviation of total items falls from {db.loc['total_items', 'std']:.1f} to {da.loc['total_items', 'std']:.1f}, the maximum subtotal from {db.loc['subtotal', 'max']:,.0f} to {da.loc['subtotal', 'max']:,.0f}, and skewness drops in every column shown. "
        "The correlations with the target barely move (Section 7), so the relationships are not driven by the extreme orders. The effect of removal on model accuracy is tested in Section 8.")]

# ================================================================================================ 6 modelling setup
S += [P("6. Regression: split, scaling and the random forest", h1),
      P(f"<b>Split.</b> The {R['n_after_rules']:,} rows are split at random into 70% training, 10% validation and 20% test (seed 42): {sz['train_all']:,}, {sz['val_all']:,} and {sz['test_all']:,} rows. Outlier rows are then removed from each part, "
        f"leaving {sz['train_clean']:,}, {sz['val_clean']:,} and {sz['test_clean']:,}. The validation set picks the network configuration and stops training early; the test set is used once at the end. "
        "A random split follows the brief; Section 8 adds a split by date as a stricter check."),
      P("<b>Scaling.</b> The 14 numeric features are standardised (mean 0, standard deviation 1) with a scaler <i>fitted on the training rows only</i> and then applied to validation and test rows, so no test information leaks into the training. "
        "The one-hot columns are already 0 or 1 and are left alone. The target is also standardised for the network and the predictions are converted back to minutes before any metric is computed, so all errors in this report are in minutes."),
      P(f"<b>Baselines and classical models.</b> A mean-only model gives RMSE {cl_mb['RMSE']:.2f}, which is the standard deviation of the target. Linear regression brings RMSE to {cl_lr['RMSE']:.2f}. "
        f"A random forest (150 trees, minimum 10 rows per leaf, 40% of features per split) reaches {cl_rf['RMSE']:.2f}, and a histogram gradient-boosting model reaches {cl_gb['RMSE']:.2f}. "
        f"Trees do not need scaled inputs, but the same scaled matrix is used for every model so the comparison is like for like.")]
rows = [["Model", "Validation RMSE", "Test MSE", "Test RMSE", "Test MAE", "Test R-squared", "Fit time (s)"]]
for nme in ["Mean baseline", "Linear regression", "Random forest", "Gradient boosting"]:
    d = CL[nme]; rows.append([nme, f"{d['val']['RMSE']:.2f}", f"{d['test']['MSE']:.2f}", f"{d['test']['RMSE']:.2f}", f"{d['test']['MAE']:.2f}", f"{abs(d['test']['R2']) if abs(d['test']['R2']) < 5e-5 else d['test']['R2']:.4f}", f"{d.get('seconds', 0):.0f}" if "seconds" in d else "-"])
S += [table(rows, colw=[3.8 * cm, 2.6 * cm, 2.0 * cm, 2.2 * cm, 2.2 * cm, 2.6 * cm, 2.0 * cm]), P("Table 7. Baseline and classical models (RMSE and MAE in minutes).", cap)]

# ================================================================================================ 7 NN
S += [P("7. Neural network regression", h1),
      P(f"<b>Architecture.</b> A fully connected network (Keras / TensorFlow) with the {M['n_features']} scaled inputs, hidden Dense layers with an activation, and one linear output unit that returns the standardised delivery time. "
        "Loss is mean squared error, the metric tracked is MAE, and batches have 512 rows. Training stops when the validation loss has not improved for several epochs (early stopping, best weights restored), and the learning rate is halved when it stalls. "
        "Each configuration changes one thing against the reference C (three hidden layers of 128, 64 and 32 ReLU units, Adam, learning rate 0.001)."),
      codeblock("model = keras.Sequential([\n"
                "    layers.Input((n_features,)),\n"
                "    layers.Dense(128, activation='relu', kernel_initializer='he_normal'),\n"
                "    layers.Dense(64,  activation='relu', kernel_initializer='he_normal'),\n"
                "    layers.Dense(32,  activation='relu', kernel_initializer='he_normal'),\n"
                "    layers.Dense(1)])                                  # linear output for regression\n"
                "model.compile(optimizer=keras.optimizers.Adam(0.01), loss='mse', metrics=['mae'])\n"
                "model.fit(X_train, y_train, validation_data=(X_val, y_val), batch_size=512, epochs=300,\n"
                "          callbacks=[EarlyStopping(patience=15, restore_best_weights=True), ReduceLROnPlateau(factor=0.5)])")]
rows = [["Configuration", "Parameters", "Epochs run (best)", "Val RMSE", "Test RMSE", "Test MAE", "Test R-squared"]]
for nme, v in NN.items():
    mark = "<b>" if nme == best else ""
    rows.append([nme + (" (selected)" if nme == best else ""), f"{v['params']:,}", f"{v['epochs']} ({v['best_epoch']})", f"{v['val']['RMSE']:.3f}", f"{v['test']['RMSE']:.3f}", f"{v['test']['MAE']:.3f}", f"{v['test']['R2']:.4f}"])
S += [KeepTogether([table(rows, colw=[5.7 * cm, 2.2 * cm, 2.3 * cm, 1.6 * cm, 1.7 * cm, 1.6 * cm, 2.0 * cm], font=7.6), P(f"Table 8. The ten configurations, each trained for at most 60 epochs with early stopping. RMSE and MAE in minutes. The configuration was selected on the validation RMSE.", cap)])]
S += [KeepTogether([fig("figs/loss_curves.png", 16.6), P("Figure 9. Left: validation loss for the ten configurations. Right: training and validation loss of the final model.", cap)])]
def r(n): return NN[[k for k in NN if k.startswith(n)][0]]
S += [P(f"<b>What the comparison shows.</b>"),
      bullets([
          f"<b>Depth.</b> Every network beats the random forest ({CL['Random forest']['val']['RMSE']:.2f} validation RMSE in Section 6) by a wide margin, because a network can follow smooth interactions, such as the busy-ratio shape, that trees only approximate with steps. Extra depth did not help at the default learning rate: one hidden layer (A) gives {r('A')['val']['RMSE']:.3f}, two (B) {r('B')['val']['RMSE']:.3f} and three (C) {r('C')['val']['RMSE']:.3f}. Most runs were still improving when they hit the 60-epoch cap, so this ranking reflects speed of convergence as much as capacity.",
          f"<b>Optimizer and learning rate.</b> Adam with learning rate 0.01 (H) is best at {r('H')['val']['RMSE']:.3f}. The same network with Adam at 0.001 (C) gets {r('C')['val']['RMSE']:.3f}, RMSprop (G) {r('G')['val']['RMSE']:.3f} and SGD with momentum (F) {r('F')['val']['RMSE']:.3f}. SGD is still improving when it stops at 60 epochs, so it is slower and not necessarily worse in the long run.",
          f"<b>Activation.</b> At the same settings tanh (E, {r('E')['val']['RMSE']:.3f}) beat ReLU (C, {r('C')['val']['RMSE']:.3f}), which fits a smooth target. The selected model uses ReLU with a higher learning rate (H, {r('H')['val']['RMSE']:.3f}); tanh with a learning rate of 0.01 was not run, and is the first thing I would try next.",
          f"<b>Regularisation.</b> Dropout of 0.2 (D) raises the validation RMSE to {r('D')['val']['RMSE']:.2f}. Dropout adds noise to the output, which is a cost when the relationship is smooth and there are over 100,000 training rows, so it is not needed. The wider and deeper network with batch normalisation (I) is also worse ({r('I')['val']['RMSE']:.2f}).",
          f"<b>Loss.</b> Huber loss (J, {r('J')['val']['RMSE']:.3f}) is not better than plain MSE (C), which fits the fact that outliers were already removed."]),
      P(f"<b>Final model.</b> The selected configuration ({short(best)}) was trained again for up to 300 epochs with a patience of 15. It stopped after {FN['epochs']} epochs, with the best validation loss at epoch {FN['best_epoch']} (about {FN['seconds'] / 60:.1f} minutes of training on two CPU cores). "
        f"Test results: MSE {nn_t['MSE']:.3f}, RMSE {nn_t['RMSE']:.3f} minutes, MAE {nn_t['MAE']:.3f} minutes, R-squared {nn_t['R2']:.4f}, mean absolute percentage error {nn_t['MAPE']:.2f}%. "
        f"The gap between training and validation loss in Figure 9 is small, so the network is not overfitting."),
      KeepTogether([fig("figs/pred_vs_actual.png", 16.6), P("Figure 10. Predicted against actual delivery time, and the residuals, for the random forest and the neural network on the test set.", cap)]),
      P(f"The network's points sit tightly on the diagonal, and its residuals are centred on zero with a spread of about {nn_t['RMSE']:.1f} minutes. The random forest shows a much wider band of about {cl_rf['RMSE']:.1f} minutes."),
      KeepTogether([fig("figs/importance.png", 16.6), P("Figure 11. Which features matter. Left: random forest importance with the one-hot columns summed back to their feature. Right: increase in network RMSE when a feature is shuffled on the test set.", cap)]),
      P(f"<b>Most useful features.</b> For the random forest: {', '.join(f'{k} ({v:.2f})' for k, v in rf_top.items())}. For the network (error added when shuffled): {', '.join(f'{k} (+{v:.2f} min)' for k, v in nn_top.items())}. "
        "The partner-load features and the driving time lead for both models, as the correlations suggested.")]

# ================================================================================================ 8 robustness
S += [P("8. Robustness checks", h1),
      P("<b>Does removing outliers help?</b> I trained the random forest and the selected network twice, once on all training rows and once on the training rows without outliers, and scored both on the same test rows: the cleaned test rows and all test rows.")]
rows = [["Trained on", "Test rows", "RF RMSE", "RF MAE", "NN RMSE", "NN MAE"]]
for k, v in oc.items():
    for tr_, lab in [("cleaned test", "outliers removed"), ("all test", "all rows")]:
        rows.append([k, lab, f"{v['RF on ' + tr_]['RMSE']:.3f}", f"{v['RF on ' + tr_]['MAE']:.3f}", f"{v['NN on ' + tr_]['RMSE']:.3f}", f"{v['NN on ' + tr_]['MAE']:.3f}"])
S += [KeepTogether([table(rows, colw=[5.6 * cm, 3.2 * cm, 2.0 * cm, 2.0 * cm, 2.0 * cm, 2.0 * cm], left=(0, 1)), P("Table 9. Effect of outlier removal on the test error (minutes). Both models and both training sets were scored on the same test rows.", cap)]),
      P(f"Training without outliers makes the network slightly more accurate on the cleaned test rows ({oc['trained on cleaned rows']['NN on cleaned test']['RMSE']:.3f} against {oc['trained on all rows (no outlier removal)']['NN on cleaned test']['RMSE']:.3f}) and about the same on all rows ({oc['trained on cleaned rows']['NN on all test']['RMSE']:.3f} against {oc['trained on all rows (no outlier removal)']['NN on all test']['RMSE']:.3f}). "
        f"For the random forest, training without outliers is no better on the cleaned rows ({oc['trained on cleaned rows']['RF on cleaned test']['RMSE']:.2f} against {oc['trained on all rows (no outlier removal)']['RF on cleaned test']['RMSE']:.2f}) and worse on all rows ({oc['trained on cleaned rows']['RF on all test']['RMSE']:.2f} against {oc['trained on all rows (no outlier removal)']['RF on all test']['RMSE']:.2f}), as expected when the training set no longer contains the extreme orders. "
        "So outlier removal does what it should for the network (a smoother input range), but it is not the reason for the good accuracy. The removed rows are 5% of orders, which should be kept in mind if the estimate is to be shown for all orders: very large orders fall outside what this model was trained on."),
      ]
rts = P(f"<b>Is a random split too kind?</b> Orders from the same days appear in training and test sets. As a stricter check I trained on orders placed before 11 February 2015 ({ts['n_train']:,} rows) and tested on the later orders ({ts['n_test']:,} rows).")
rows = [["Model", "RMSE (min)", "MAE (min)", "R-squared"]] + [[k, f"{ts[k]['RMSE']:.3f}", f"{ts[k]['MAE']:.3f}", f"{abs(ts[k]['R2']) if abs(ts[k]['R2']) < 5e-5 else ts[k]['R2']:.4f}" if abs(ts[k]['R2']) >= 5e-3 else f"{ts[k]['R2']:.3f}"] for k in ["Mean baseline", "Random forest", "Best NN"]]
S += [KeepTogether([rts, table(rows, colw=[5.0 * cm, 3.0 * cm, 3.0 * cm, 3.0 * cm]), P("Table 10. Train on earlier weeks and test on the last week (outliers removed).", cap)]),
      P("The scores are almost the same as with the random split, so the model does not rely on memorising particular days. This does not remove the caveat in the summary: all four weeks come from the same period and process.")]

# ================================================================================================ 9 questionnaire
S += [P("9. Leading questions", h1),
      P("<b>1. Define the problem statement and where it and modifications of it can be used.</b>", h2),
      P("<i>Problem.</i> Predict the delivery time in minutes of an order, when it is placed, from the order contents, the restaurant, how the order was placed, the time of day and how many partners are free. "
        "<i>Uses.</i> Showing the customer an estimated arrival time, setting how many partners to schedule, pricing and surge decisions, and flagging orders likely to be late. "
        "<i>Modifications.</i> The same set-up predicts delivery time for groceries and parcels, ride and cab arrival time, food preparation time, and the time a job takes in field service or a warehouse. "
        "It can also be changed to give a range (quantile or prediction interval) instead of one number, or to a classification of orders as on time or late, or be updated live as the order moves."),
      P("<b>2. List 3 functions pandas datetime provides with a one-line explanation.</b>", h2),
      bullets(["<i>pd.to_datetime()</i> converts text, numbers or columns into datetime values so they can be sorted and subtracted.",
               "<i>Series.dt</i> accessor (for example <i>.dt.hour</i>, <i>.dt.dayofweek</i>, <i>.dt.month</i>, <i>.dt.day_name()</i>) pulls parts of a date out of a datetime column.",
               "<i>pd.date_range()</i> builds a regular sequence of dates (daily, hourly and so on). Related: <i>.dt.total_seconds()</i> turns a time difference into seconds, which I used for the target."]),
      P("<b>3. Short note on datetime, timedelta, time span (period).</b>", h2),
      P("<b>Datetime</b> (pandas <i>Timestamp</i>) is one exact moment, such as 2015-02-06 22:24:17. <b>Timedelta</b> is a length of time, such as 47 minutes, and is what you get when you subtract one datetime from another; it can be added to or subtracted from a datetime. "
        "<b>Period</b> (time span) is a whole stretch of time with a frequency, such as the month February 2015 or the day 6 Feb 2015, created with <i>pd.Period('2015-02', 'M')</i>. A timestamp says when; a timedelta says how long; a period says which interval."),
      P("<b>4. Why do we need to check for outliers?</b>", h2),
      P("Extreme values can pull the mean and standard deviation, distort the fitted line of a regression, stretch the scale used by a scaler (so most values are squeezed into a small range), and produce large gradient steps in a neural network because squared error weights large errors heavily. "
        "Some are mistakes (negative counts, a 411-item order) and some are real but rare. Checking tells us which, so we can fix or drop errors, and decide whether rare cases belong in the model."),
      P("<b>5. Name 3 outlier removal methods.</b>", h2),
      bullets(["<b>IQR (Tukey fences):</b> drop values below Q1 - k x IQR or above Q3 + k x IQR (k = 1.5 is usual; I used 3).",
               "<b>Z-score:</b> drop values more than 3 standard deviations from the mean.",
               "<b>Percentile capping or trimming (winsorising):</b> cut or cap values outside the 1st and 99th (or 0.1 and 99.9) percentiles. Others: isolation forest, DBSCAN, domain rules."]),
      P("<b>6. What classical machine learning methods can we use for this problem?</b>", h2),
      P(f"Linear regression and its regularised forms (Ridge, Lasso, Elastic Net), decision tree regression, random forest, gradient boosting (XGBoost, LightGBM, histogram gradient boosting), k-nearest-neighbour regression and support-vector regression. "
        f"Here I fitted linear regression (test RMSE {cl_lr['RMSE']:.2f} minutes), a random forest ({cl_rf['RMSE']:.2f}) and gradient boosting ({cl_gb['RMSE']:.2f}), and the neural network beat all three ({nn_t['RMSE']:.2f})."),
      P("<b>7. Why is scaling required for neural networks?</b>", h2),
      P("Features here sit on very different scales: subtotal in the thousands, driving time in hundreds of seconds, ratios near 1. Weights start from small random values chosen for inputs of about unit size, and gradient descent takes the same step size in every direction. "
        "With unscaled inputs the large features dominate the first layer, the loss surface becomes a long narrow valley, training is slow and unstable, and saturating activations such as tanh get stuck. Standardising puts all inputs on a common scale, so training converges faster and no feature wins just for having bigger numbers. "
        "Tree models do not need it because they split on thresholds."),
      P("<b>8. Briefly explain your choice of optimizer.</b>", h2),
      P(f"I chose <b>Adam</b>, with a learning rate of 0.01 and a scheduler that halves the rate when validation loss stalls. Adam keeps a running average of the gradient and of its square and gives each weight its own step size, so it copes with features of different scale and noisy mini-batches and needs little tuning. "
        f"In the comparison it was the best on the validation set: RMSE {r('H')['val']['RMSE']:.3f} against {r('C')['val']['RMSE']:.3f} for Adam at 0.001, {r('G')['val']['RMSE']:.3f} for RMSprop and {r('F')['val']['RMSE']:.3f} for SGD with momentum, all with the same architecture and the same number of epochs."),
      P("<b>9. Which activation function did you use and why?</b>", h2),
      P(f"<b>ReLU</b> in the hidden layers and a <b>linear</b> output unit. ReLU is cheap, does not saturate for positive inputs (so gradients do not vanish in a three-layer stack), and with He initialisation trains quickly. "
        f"The output is linear because the target is a continuous number with no fixed upper limit; a sigmoid or tanh there would squash the predictions. In the comparison, tanh did better than ReLU at the default learning rate ({r('E')['val']['RMSE']:.3f} against {r('C')['val']['RMSE']:.3f}) because the target is smooth, but I never ran tanh with the higher learning rate that made the ReLU model best ({r('H')['val']['RMSE']:.3f}), so I report ReLU as the tested best and tanh as a candidate to try."),
      P("<b>10. Why does a neural network perform well on a large dataset?</b>", h2),
      P(f"A network has many parameters ({FN['params']:,} here) and can learn curved relationships and interactions between features without being told the form, such as the peak in delivery time when the busy ratio is near 1. "
        "With few rows, that flexibility fits noise and overfits; with many rows the extra data keep the fit honest, so the network can use its capacity and the validation error keeps falling. "
        "Mini-batch gradient descent also scales to large data with no extra cost per row. "
        f"In this case, with {sz['train_clean']:,} training rows, the network reached an RMSE of {nn_t['RMSE']:.2f} minutes against {cl_rf['RMSE']:.2f} for the random forest and {cl_lr['RMSE']:.2f} for linear regression. I did not run a learning-curve test, so the effect of data size is stated as a general rule and not measured here.")]

# ================================================================================================ 10 recommendations
S += [P("10. Recommendations and limits", h1),
      bullets([
          f"<b>Use the neural network for the estimate</b> (test MAE {nn_t['MAE']:.2f} minutes on this file), with partner load, estimated driving time and order size as the core inputs; keep the random forest as a simple fallback ({cl_rf['MAE']:.2f} minutes MAE).",
          "<b>Keep load measures up to date.</b> The busy ratio and outstanding orders per partner are among the strongest signals and change by the minute, so they should be taken at order time, as they are here.",
          f"<b>Treat the accuracy with care.</b> Delivery times in this file are whole minutes, there is a floor at {floor_min:.0f} minutes, and the models explain over 99% of the variance. Real data has rider delays, restaurant preparation time and traffic that no feature here captures. A pilot on live data is needed before the figures are quoted to customers.",
          "<b>Time and place.</b> Only four weeks and an unknown time zone are covered; hour effects and market effects may change with season and city. Retrain regularly and monitor error by market and hour.",
          "<b>Large orders.</b> About 5% of orders were removed as outliers; the model is not validated for them and should hand over to a rule-based estimate or a separate model.",
          "<b>Next steps.</b> Add distance, weather and restaurant preparation time; give a range (quantile regression) and not one number; learn an embedding for store category instead of 73 one-hot columns; and test a learning curve to see how much data is enough."]),
      P("<b>Reproducibility.</b> Python 3, pandas, scikit-learn, TensorFlow / Keras, matplotlib, seaborn and reportlab. Seed 42 for the split and the networks. The code in the accompanying repository runs in this order: prep_eda.py, models.py, build_pdf.py.", small)]

doc.build(S)
print("built", OUT)
