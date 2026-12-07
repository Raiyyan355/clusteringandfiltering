"""
Customer Segmentation: EDA, K-Means Clustering and Linear Regression
MSc Data Science with Extended Professional Practice

Usage:
    python customer_segmentation.py --data "Online Retail.xlsx"

What it does (everything is computed from YOUR csv, nothing is hard-coded):
    1. Cleans the data (missing values, duplicates, outlier check)
    2. Exploratory analysis -> figures 1-3
    3. K-Means (K = 2..10, elbow + silhouette) -> figures 4-5, cluster profile table
    4. Linear regression (log Frequency -> log Monetary, 80:20 split) -> figure 6
    5. Writes results.json and builds a 3-page PDF report (report.pdf)

Dataset: UCI Online Retail (Online Retail.xlsx), aggregated to RFM per customer.
"""
import argparse
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             r2_score, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------------
# EDIT THESE DETAILS
# ----------------------------------------------------------------------------
STUDENT_NAME = "Shaik Mohammad Abdul Haiye Raiyyan"
STUDENT_ID = "25106044"
DATASET_URL = "https://archive.ics.uci.edu/dataset/352/online+retail"
GITHUB_URL = "https://github.com/YOUR-USERNAME/YOUR-REPO"   # <-- change this
RANDOM_STATE = 42
OUT_DIR = "outputs"
# ----------------------------------------------------------------------------

sns.set_style("whitegrid")
BLUE, RED = "#4C78A8", "#D62728"


# ============================== 1. LOAD & CLEAN =============================
def load_data(path):
    df = pd.read_excel(path) if path.lower().endswith(("xlsx", "xls")) else pd.read_csv(path)
    need = {"InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"}
    if not need.issubset(df.columns):
        raise SystemExit(f"Missing columns. Found: {list(df.columns)}")
    return df


def clean_and_build_rfm(df):
    """Transaction-level cleaning, then aggregation to one row per customer (RFM)."""
    info = {"n_raw": int(len(df)), "n_vars": int(df.shape[1]),
            "miss_cust": int(df["CustomerID"].isna().sum()),
            "miss_desc": int(df["Description"].isna().sum()) if "Description" in df else 0,
            "n_countries": int(df["Country"].nunique()),
            "uk_share": float((df["Country"] == "United Kingdom").mean() * 100),
            "date_min": str(df["InvoiceDate"].min().date()),
            "date_max": str(df["InvoiceDate"].max().date())}
    info["duplicates"] = int(df.duplicated().sum())
    df = df.drop_duplicates()
    df = df.dropna(subset=["CustomerID"])
    info["n_after_cust"] = int(len(df))
    canc = df["InvoiceNo"].astype(str).str.upper().str.startswith("C")
    info["cancellations"] = int(canc.sum())
    df = df[~canc]
    bad = (df["Quantity"] <= 0) | (df["UnitPrice"] <= 0)
    info["bad_rows"] = int(bad.sum())
    df = df[~bad].copy()
    info["n_clean_tx"] = int(len(df))
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]
    snapshot = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: (snapshot - x.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("Revenue", "sum")).reset_index()
    info["n_customers"] = int(len(rfm))
    info["ranges"] = {c: [float(rfm[c].min()), float(rfm[c].max()), float(rfm[c].mean()),
                          float(rfm[c].median())] for c in ["Recency", "Frequency", "Monetary"]}
    q1, q3 = rfm["Monetary"].quantile([.25, .75])
    info["monetary_outliers"] = int((rfm["Monetary"] > q3 + 1.5 * (q3 - q1)).sum())
    rfm["LogR"] = np.log1p(rfm["Recency"])
    rfm["LogF"] = np.log1p(rfm["Frequency"])
    rfm["LogM"] = np.log1p(rfm["Monetary"])
    return rfm, info


# ================================ 2. EDA ====================================
def eda(df, res):
    m = df["Monetary"]
    res["monet"] = dict(mean=float(m.mean()), median=float(m.median()),
                        skew_raw=float(m.skew()), skew_log=float(df["LogM"].skew()))
    fig, ax = plt.subplots(figsize=(5, 3.6))
    sns.histplot(df["LogM"], bins=40, color=BLUE, ax=ax)
    ax.set_title("Distribution of Customer Spend (log scale)", fontsize=10)
    ax.set_xlabel("log(1 + Total Spend in GBP)"); ax.set_ylabel("Number of customers")
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/fig1_distribution.png", dpi=200); plt.close(fig)

    num = df[["Recency", "Frequency", "Monetary"]].copy()
    corr = df[["LogR", "LogF", "LogM"]].corr()
    corr.index = corr.columns = ["Recency", "Frequency", "Monetary"]
    res["corr"] = {a: {b: float(corr.loc[a, b]) for b in corr.columns} for a in corr.index}
    fig, ax = plt.subplots(figsize=(5, 3.6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
                annot_kws={"size": 9}, ax=ax)
    ax.set_title("Correlation of Log-RFM Variables", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/fig3_correlation.png", dpi=200); plt.close(fig)


# ============================ 3. K-MEANS ====================================
def kmeans_analysis(df, res):
    X = StandardScaler().fit_transform(df[["LogR", "LogF", "LogM"]])
    ks = list(range(2, 11))
    inertia, sil = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        inertia.append(float(km.inertia_))
        sil.append(float(silhouette_score(X, km.labels_)))
    best_k = ks[int(np.argmax(sil))]
    res["kmeans"] = dict(ks=ks, inertia=inertia, silhouette=sil, best_k=best_k, best_sil=max(sil))

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    axes[0].plot(ks, inertia, "o-", color=BLUE)
    axes[0].set(title="Elbow Method", xlabel="Number of clusters (K)", ylabel="Inertia")
    axes[1].plot(ks, sil, "o-", color=BLUE)
    axes[1].axvline(best_k, color=RED, ls="--", label=f"Highest silhouette: K={best_k}")
    axes[1].set(title="Silhouette Analysis", xlabel="Number of clusters (K)", ylabel="Silhouette score")
    axes[1].legend(fontsize=8)
    for a in axes:
        a.title.set_fontsize(10)
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/fig4_elbow_silhouette.png", dpi=200); plt.close(fig)

    km = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE).fit(X)
    df["Cluster"] = km.labels_
    prof = df.groupby("Cluster").agg(n=("Recency", "size"), Recency=("Recency", "mean"),
                                     Frequency=("Frequency", "mean"),
                                     Monetary=("Monetary", "mean")).round(1)
    res["profile"] = prof.reset_index().to_dict("records")
    df.to_csv(f"{OUT_DIR}/customers_with_clusters.csv", index=False)

    fig, ax = plt.subplots(figsize=(5, 3.8))
    sns.scatterplot(data=df, x="LogF", y="LogM", hue="Cluster", palette="tab10", s=10, alpha=.7, ax=ax)
    ax.set_title("K-Means Clusters of Customers", fontsize=10)
    ax.set_xlabel("log(1 + Frequency)"); ax.set_ylabel("log(1 + Monetary)")
    ax.legend(fontsize=7, title="Cluster", title_fontsize=7)
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/fig5_clusters.png", dpi=200); plt.close(fig)


# =========================== 4. LINEAR REGRESSION ===========================
def regression(df, res):
    X, y = df[["LogF"]], df["LogM"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
    m = LinearRegression().fit(Xtr, ytr)
    pred = m.predict(Xte)
    resid = yte - pred
    res["reg"] = dict(coef=float(m.coef_[0]), intercept=float(m.intercept_),
                      r2=float(r2_score(yte, pred)),
                      mae=float(mean_absolute_error(yte, pred)),
                      rmse=float(np.sqrt(mean_squared_error(yte, pred))),
                      resid_mean=float(resid.mean()), resid_std=float(resid.std()),
                      n_train=int(len(Xtr)), n_test=int(len(Xte)))
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.scatter(df["LogF"], df["LogM"], s=6, alpha=.35, color=BLUE, label="Observed customers")
    xs = np.linspace(df["LogF"].min(), df["LogF"].max(), 100)
    ax.plot(xs, m.predict(pd.DataFrame({"LogF": xs})), color=RED, label="Fitted regression line")
    ax.set_title("Relationship Between Frequency and Spend", fontsize=10)
    ax.set_xlabel("log(1 + Frequency)"); ax.set_ylabel("log(1 + Monetary)")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/fig2_freq_vs_spend.png", dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.scatter(pred, resid, s=6, alpha=.4, color=BLUE)
    ax.axhline(0, color="black", ls="--", lw=.8)
    ax.set_title("Residual Analysis of Linear Regression", fontsize=10)
    ax.set_xlabel("Predicted log(1 + Monetary)"); ax.set_ylabel("Residuals")
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/fig6_residuals.png", dpi=200); plt.close(fig)


# =============================== 5. REPORT ==================================
def level(v, mean, tol=0.10):
    if v > mean * (1 + tol):
        return "high"
    if v < mean * (1 - tol):
        return "low"
    return "average"


def describe_clusters(res, med):
    out = []
    for r in res["profile"]:
        rec = "recent" if r["Recency"] < med["Recency"] * .7 else "lapsed" if r["Recency"] > med["Recency"] * 1.5 else "mid-recency"
        fr = level(r["Frequency"], med["Frequency"], .25)
        mo = level(r["Monetary"], med["Monetary"], .25)
        out.append(f"Cluster {r['Cluster']} (n = {r['n']:,}): {rec}, {fr}-frequency, {mo}-spend customers "
                   f"(mean recency {r['Recency']:.0f} days, {r['Frequency']:.1f} orders, GBP {r['Monetary']:,.0f}).")
    return out


def strength(r2):
    return "weak" if r2 < 0.1 else "limited" if r2 < 0.3 else "moderate" if r2 < 0.6 else "strong"


def build_report(res, info):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                    Table, TableStyle, PageBreak, KeepTogether)

    FS = res.get("font", 10.4)
    body = ParagraphStyle("b", fontName="Times-Roman", fontSize=FS, leading=FS * 1.2,
                          alignment=TA_JUSTIFY, spaceAfter=2)
    h = ParagraphStyle("h", fontName="Times-Bold", fontSize=FS + 1.8, leading=FS + 4,
                       spaceBefore=4, spaceAfter=2)
    h2 = ParagraphStyle("h2", fontName="Times-BoldItalic", fontSize=FS + .6, leading=FS + 3,
                        spaceBefore=2, spaceAfter=1)
    cap = ParagraphStyle("c", fontName="Times-Roman", fontSize=7.6, leading=9,
                         alignment=TA_CENTER, textColor=colors.HexColor("#444444"))
    title = ParagraphStyle("t", fontName="Times-Bold", fontSize=14, leading=17,
                           alignment=TA_CENTER, spaceAfter=3)
    meta = ParagraphStyle("m", fontName="Times-Roman", fontSize=8.6, leading=10.5,
                          alignment=TA_CENTER)
    ref = ParagraphStyle("r", parent=body, alignment=0, fontSize=FS - 0.8, leading=(FS - 0.8) * 1.18,
                         leftIndent=14, firstLineIndent=-14)

    W = 17.6 * cm

    def img(name, w):
        from reportlab.lib.utils import ImageReader
        p = f"{OUT_DIR}/{name}"
        iw, ih = ImageReader(p).getSize()
        return Image(p, width=w, height=w * ih / iw)

    def row(items, widths):
        cells = [[img(n, w - .3 * cm) for n, _, w in items]]
        cells.append([Paragraph(f"{c}<br/>(Source: Author's Own Work)", cap) for _, c, _ in items])
        t = Table(cells, colWidths=widths)
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("LEFTPADDING", (0, 0), (-1, -1), 1),
                               ("RIGHTPADDING", (0, 0), (-1, -1), 1),
                               ("TOPPADDING", (0, 0), (-1, -1), 0),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))
        return t

    P = lambda t, s=body: Paragraph(t, s)
    mo, kr, rg = res["monet"], res["kmeans"], res["reg"]
    med = {k: info["ranges"][k][3] for k in ["Recency", "Frequency", "Monetary"]}
    c = res["corr"]
    r_fm, r_rf, r_rm = c["Frequency"]["Monetary"], c["Recency"]["Frequency"], c["Recency"]["Monetary"]
    cl_desc = describe_clusters(res, med)
    sil_q = ("reasonably well separated" if kr["best_sil"] >= .5 else
             "moderately separated" if kr["best_sil"] >= .25 else "weakly separated")
    intro = (
        "Customer segmentation divides a customer base into groups with similar behaviour so that marketing and retention "
        "can be targeted (Wedel and Kamakura, 2000). This report analyses the Online Retail dataset (Chen, 2015), which "
        f"holds {info['n_raw']:,} transactions of a UK-based online gift retailer between {info['date_min']} and {info['date_max']}. "
        "Transactions are aggregated into Recency, Frequency and Monetary (RFM) measures, the approach used on this data by "
        "Chen, Sain and Guo (2012). K-means clustering (Lloyd, 1982) is used to find customer segments, and linear "
        "regression is used to examine how purchase frequency relates to total spend.")
    prep = (
        f"The raw file had {info['n_raw']:,} rows and {info['n_vars']} variables. Although the repository lists no missing values, "
        f"{info['miss_cust']:,} rows ({info['miss_cust'] / info['n_raw'] * 100:.1f}%) had no CustomerID and {info['miss_desc']:,} had no Description; "
        f"rows without CustomerID were removed because they cannot be assigned to a customer. A further {info['duplicates']:,} exact duplicate rows, "
        f"{info['cancellations']:,} cancellation invoices (InvoiceNo starting with C) and {info['bad_rows']:,} rows with non-positive quantity or "
        f"price were removed, leaving {info['n_clean_tx']:,} transactions. Revenue was calculated as Quantity x UnitPrice and aggregated to "
        f"{info['n_customers']:,} customers, using the day after the last invoice as the reference date for Recency. Monetary value was highly "
        f"right-skewed (skewness {mo['skew_raw']:.1f}; {info['monetary_outliers']} IQR outliers); these were retained as genuine high-value "
        "wholesale customers and handled with a log(1 + x) transformation followed by StandardScaler before K-means.")
    e1 = (
        f"As shown in Figure 1, mean customer spend was GBP {mo['mean']:,.0f} against a median of GBP {mo['median']:,.0f}, showing that a small number of "
        f"very large customers pull the average upwards. The log transformation reduced skewness from {mo['skew_raw']:.1f} to {mo['skew_log']:.2f}, "
        f"making the distribution suitable for distance-based clustering. {info['uk_share']:.1f}% of the original transactions came from the United Kingdom "
        f"({info['n_countries']} countries in total).")
    e2 = (
        f"Figure 2 shows that customers who order more often tend to spend more (r = {r_fm:.3f} on the log scale). The relationship is "
        "approximately linear, with scatter around the fitted line caused by differences in basket size.")
    e3 = (
        f"Figure 3 shows that Recency is negatively associated with Frequency (r = {r_rf:.3f}) and Monetary value (r = {r_rm:.3f}): customers who bought "
        "recently tend to have ordered more often and spent more. Frequency and Monetary value are strongly related, which is expected "
        "because total spend accumulates with each order. Correlation does not show causation.")
    k1 = (
        f"Figure 4 shows the elbow and silhouette results for K = 2 to 10. Inertia fell steadily with K and no clear elbow appeared. "
        f"K = {kr['best_k']} was chosen as it gave the highest silhouette score ({kr['best_sil']:.4f}), indicating clusters that are {sil_q}.")
    k2 = (f"Figure 5 and Table 1 profile the {kr['best_k']} segments. " + " ".join(cl_desc) +
          " Such profiles support different actions, for example reactivation offers for lapsed customers and loyalty rewards for frequent, high-spend customers.")
    expl = f"{rg['r2'] * 100:.1f}%" if rg['r2'] > 0 else "virtually none"
    r1 = (
        f"Linear regression tested whether purchase frequency (independent variable) can predict total spend (dependent variable), both on the log scale, "
        f"using an 80:20 train-test split ({rg['n_train']:,} training and {rg['n_test']:,} test customers). The fitted line was log(1 + Monetary) = "
        f"{rg['intercept']:.3f} {'+' if rg['coef'] >= 0 else '-'} {abs(rg['coef']):.3f} x log(1 + Frequency), so a 1% rise in order count is associated with roughly a "
        f"{rg['coef']:.2f}% rise in spend. On the test set R<super>2</super> = {rg['r2']:.4f}, MAE = {rg['mae']:.3f} and RMSE = {rg['rmse']:.3f} (log units), "
        f"so frequency explains {expl} of the variation in spend, a {strength(rg['r2'])} fit. Residuals had a mean of {rg['resid_mean']:.3f} and a standard "
        f"deviation of {rg['resid_std']:.3f}; Figure 6 shows their spread, which indicates that order value, not just order count, drives spend.")
    disc = (
        f"K-means gave {kr['best_k']} interpretable segments, but the silhouette score of {kr['best_sil']:.4f} shows that boundaries between customer groups are "
        "not sharply defined, and K-means assumes roughly spherical clusters of similar size. Log transformation was needed to handle skew, "
        "so cluster means in the original units are strongly influenced by a few large customers. Frequency is partly built into Monetary "
        "(spend is the sum of orders), so the regression is partly mechanical and should not be read as causal; basket size, product mix and "
        "country were not modelled. Records without a CustomerID (about a quarter of the data) were excluded, which may bias segments towards "
        "registered customers. The data cover only one year for a single retailer, so seasonality (a Christmas peak) and repeat behaviour over "
        "longer periods cannot be assessed.")
    concl = (
        f"In summary, {info['n_customers']:,} customers were grouped into {kr['best_k']} RFM-based segments with clearly different recency, frequency and "
        f"spend profiles, and purchase frequency showed a {strength(rg['r2'])} linear relationship with total spend (R<super>2</super> = {rg['r2']:.2f}). Future work could "
        "compare K-means with Gaussian-mixture or hierarchical clustering, add basket size, product category and country, and use multiple "
        "regression or tree-based models to predict customer lifetime value.")

    refs = [
        "Chen, D., Sain, S.L. and Guo, K., 2012. Data mining for the online retail industry: A case study of RFM model-based customer segmentation "
        "using data mining. <i>Journal of Database Marketing and Customer Strategy Management</i>, 19(3), pp.197-208.",
        f"Chen, D., 2015. <i>Online Retail</i> [dataset]. UCI Machine Learning Repository. doi:10.24432/C5BW33.",
        "Lloyd, S., 1982. Least squares quantization in PCM. <i>IEEE Transactions on Information Theory</i>, 28(2), pp.129-137.",
        "Pedregosa, F. et al., 2011. Scikit-learn: Machine learning in Python. <i>Journal of Machine Learning Research</i>, 12, pp.2825-2830.",
        "Rousseeuw, P.J., 1987. Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. "
        "<i>Journal of Computational and Applied Mathematics</i>, 20, pp.53-65.",
        "Wedel, M. and Kamakura, W.A., 2000. <i>Market Segmentation: Conceptual and Methodological Foundations</i>. 2nd ed. Boston: Kluwer Academic.",
    ]

    # word count of body text (excl. references/captions)
    strip = lambda t: re.sub(r"<[^>]+>", "", t)
    words = sum(len(strip(t).split()) for t in
                [intro, prep, e1, e2, e3, k1, k2, r1, disc, concl])

    # -------- table
    tdata = [["Cluster", "Customers", "Mean Recency (days)", "Mean Frequency", "Mean Spend (GBP)"]]
    for r in res["profile"]:
        tdata.append([str(r["Cluster"]), f"{r['n']:,}", f"{r['Recency']:.0f}",
                      f"{r['Frequency']:.1f}", f"{r['Monetary']:,.0f}"])
    tbl = Table(tdata, colWidths=[2.0 * cm, 2.6 * cm, 3.4 * cm, 3.0 * cm, 3.2 * cm], hAlign="CENTER")
    tbl.setStyle(TableStyle([("FONT", (0, 0), (-1, 0), "Times-Bold", 8.4),
                             ("FONT", (0, 1), (-1, -1), "Times-Roman", 8.4),
                             ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8E8E8")),
                             ("GRID", (0, 0), (-1, -1), .4, colors.grey),
                             ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                             ("TOPPADDING", (0, 0), (-1, -1), 1.5),
                             ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))

    s = []
    s.append(P("Exploratory Data Analysis, RFM-Based K-Means Clustering and Linear Regression of Online Retail Customers", title))
    s.append(P(f"Name: {STUDENT_NAME} &nbsp;|&nbsp; Student Id: {STUDENT_ID} &nbsp;|&nbsp; Word Count: {words // 10 * 10 + 10}<br/>"
               f"Dataset: {DATASET_URL}<br/>GitHub: {GITHUB_URL}", meta))
    s.append(Spacer(1, 3))
    s.append(P("1. Introduction", h)); s.append(P(intro))
    s.append(P("2. Data Preparation and Descriptive Overview", h)); s.append(P(prep))
    s.append(P("3. Exploratory Data Analysis and Visualisation", h))
    w3 = W / 3
    s.append(row([("fig1_distribution.png", "Figure 1: Customer Spend Distribution", w3),
                  ("fig2_freq_vs_spend.png", "Figure 2: Frequency vs Spend", w3),
                  ("fig3_correlation.png", "Figure 3: Correlation Matrix", w3)], [w3] * 3))
    s.append(P("3.1 Distribution of Customer Spend", h2)); s.append(P(e1))
    s.append(P("3.2 Purchase Frequency and Spend", h2)); s.append(P(e2))
    s.append(P("3.3 Correlation Between RFM Variables", h2)); s.append(P(e3))
    s.append(PageBreak())
    s.append(P("4. K-Means Clustering Analysis", h))
    s.append(row([("fig4_elbow_silhouette.png", "Figure 4: Elbow Method and Silhouette Analysis", W * .56),
                  ("fig5_clusters.png", "Figure 5: K-Means Customer Clusters", W * .44)],
                 [W * .56, W * .44]))
    s.append(P("4.1 Selection of Optimal Clusters", h2)); s.append(P(k1))
    s.append(P("4.2 Cluster Characteristics and Interpretation", h2)); s.append(P(k2))
    s.append(P("Table 1: Cluster profile (means per cluster)", cap)); s.append(tbl)
    s.append(PageBreak())
    s.append(P("5. Linear Regression Model and Performance Evaluation", h))
    s.append(row([("fig6_residuals.png", "Figure 6: Residual Analysis of Linear Regression", W * .55)],
                 [W * .55]))
    s.append(P(r1))
    s.append(P("6. Critical Discussion and Limitations", h)); s.append(P(disc))
    s.append(P("7. Conclusion", h)); s.append(P(concl))
    s.append(P("References", h))
    for r_ in refs:
        s.append(P(r_, ref))

    doc = SimpleDocTemplate(f"{OUT_DIR}/report.pdf", pagesize=A4, leftMargin=1.7 * cm,
                            rightMargin=1.7 * cm, topMargin=1.4 * cm, bottomMargin=1.4 * cm,
                            title="Customer Segmentation Report", author=STUDENT_NAME)

    def footer(canv, d):
        canv.setFont("Times-Roman", 8)
        canv.drawCentredString(A4[0] / 2, 0.8 * cm, str(d.page))

    doc.build(s, onFirstPage=footer, onLaterPages=footer)
    return words


def main():
    global OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to Online Retail.xlsx")
    ap.add_argument("--out", default=OUT_DIR)
    a = ap.parse_args()
    OUT_DIR = a.out
    os.makedirs(OUT_DIR, exist_ok=True)

    raw = load_data(a.data)
    df, info = clean_and_build_rfm(raw)
    res = {"info": info}
    eda(df, res)
    kmeans_analysis(df, res)
    regression(df, res)
    words = build_report(res, info)
    res["word_count_body"] = words
    with open(f"{OUT_DIR}/results.json", "w") as f:
        json.dump(res, f, indent=2)

    from pypdf import PdfReader
    pages = len(PdfReader(f"{OUT_DIR}/report.pdf").pages)
    print(f"Done. Report: {OUT_DIR}/report.pdf  ({pages} pages, ~{words} body words)")
    if pages != 3:
        print("WARNING: report is not 3 pages - shorten text or reduce figure sizes.")


if __name__ == "__main__":
    main()
