"""Generate print-sized figures for the final documentation (6.5 in wide)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

BASE = Path(__file__).resolve().parent
OUT = BASE / "output"
FIG = OUT / "final_doc"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.edgecolor": "#9ca3af",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.6,
    "legend.frameon": False,
    "figure.dpi": 220,
    "savefig.dpi": 220,
})

BLUE = "#2b5d9e"
ORANGE = "#d97706"
GREEN = "#2f7d4f"
RED = "#b91c1c"
GREY = "#9ca3af"

cv = pd.read_csv(OUT / "04_training/cv_results.csv")
tm = json.loads((OUT / "05_evaluation/test_metrics.json").read_text(encoding="utf-8"))
branch = pd.read_csv(OUT / "02_dataset/jollibee_branch_summary.csv", encoding="utf-8-sig")
themes = pd.read_csv(OUT / "06_complaints/complaint_themes_branch.csv", encoding="utf-8-sig")
terms = pd.read_csv(OUT / "06_complaints/complaint_terms_chain.csv", encoding="utf-8-sig")
prio = pd.read_csv(OUT / "06_complaints/branch_priorities.csv", encoding="utf-8-sig")


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- fig 1 funnel
fig, ax = plt.subplots(figsize=(6.3, 2.9))
stages = ["Jollibee reviews\nmatched", "Non-empty\ntext", "English / Tagalog /\nTaglish scope",
          "Final modelling\ncorpus"]
values = [6491, 6490, 6322, 6287]
colors = ["#c7d7ec", "#9dbcdd", "#6f9bc9", BLUE]
bars = ax.barh(stages[::-1], values[::-1], color=colors[::-1], height=0.62)
for b, v in zip(bars, values[::-1]):
    ax.text(v + 40, b.get_y() + b.get_height() / 2, f"{v:,}", va="center", fontsize=8.5,
            fontweight="bold", color="#111827")
ax.set_xlim(0, 7100)
ax.set_xlabel("number of reviews retained")
ax.set_title("Review corpus after each preparation step")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color="#e5e7eb", linewidth=0.6)
ax.set_axisbelow(True)
save(fig, "doc_fig_funnel.png")

# --------------------------------------------------------------- fig 2 classes
fig, ax = plt.subplots(figsize=(5.4, 2.7))
labels = ["Negative", "Neutral", "Positive"]
counts = [3060, 616, 2611]
bars = ax.bar(labels, counts, color=[RED, GREY, GREEN], width=0.55)
for b, v in zip(bars, counts):
    ax.text(b.get_x() + b.get_width() / 2, v + 60, f"{v:,}\n({v / sum(counts):.1%})",
            ha="center", va="bottom", fontsize=8.2)
ax.set_ylim(0, 3700)
ax.set_ylabel("reviews")
ax.set_title("Sentiment composition of the final corpus (n = 6,287)")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e5e7eb", linewidth=0.6)
ax.set_axisbelow(True)
save(fig, "doc_fig_classes.png")

# ---------------------------------------------------------- fig 3 CV all configs
d = cv.sort_values("macro_f1_mean")
short = {"TfidfVectorizer": "TF-IDF", "CountVectorizer": "Count",
         "Word+Char TF-IDF": "Word+char", "AFINN lexicon": "AFINN", "none": ""}
names = []
for _, r in d.iterrows():
    if r["model"] == "DummyClassifier(most_frequent)":
        names.append("Majority-class baseline")
    elif r["model"] == "AFINN word-score sum":
        names.append("AFINN lexicon baseline")
    else:
        names.append(f"{short.get(r['vectorizer'], r['vectorizer'])} {r['ngram_range']} + {r['model']}")
colors = []
for _, r in d.iterrows():
    if r["is_best"]:
        colors.append(ORANGE)
    elif not r["in_proposed_grid"]:
        colors.append(GREEN)
    elif "Majority" in str(r["model"]) or "Dummy" in str(r["model"]):
        colors.append("#6b7280")
    else:
        colors.append("#7fa6cf")
fig, ax = plt.subplots(figsize=(6.4, 6.7))
y = np.arange(len(d))
ax.barh(y, d["macro_f1_mean"], xerr=d["macro_f1_std"], color=colors, height=0.66,
        error_kw=dict(elinewidth=0.7, capsize=1.8, ecolor="#374151"))
ax.set_yticks(y)
ax.set_yticklabels(names, fontsize=6.9)
ax.axvline(0.486, color="#111827", linestyle=(0, (3, 2)), linewidth=0.8)
ax.text(0.487, 0.4, "majority accuracy", rotation=90, fontsize=6.4, va="bottom")
ax.set_xlim(0, 0.72)
ax.set_xlabel("5-fold cross-validated macro-F1 (mean Â± SD)")
ax.set_title("Cross-validated macro-F1 of all 29 configurations")
for yy, v in zip(y, d["macro_f1_mean"]):
    ax.text(v + 0.008, yy, f"{v:.3f}", va="center", fontsize=6.3, color="#111827")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color="#e5e7eb", linewidth=0.6)
ax.set_axisbelow(True)
save(fig, "doc_fig_cv_all.png")

# -------------------------------------------------------------- fig 4 heatmap
grid = cv[cv["in_proposed_grid"]].copy()
feats = ["CountVectorizer", "TfidfVectorizer"]
ranges = ["(1, 1)", "(1, 3)", "(2, 2)", "(3, 3)"]
models = ["MultinomialNB", "LogisticRegression", "LinearSVC"]
mat = np.full((len(ranges) * len(feats), len(models)), np.nan)
rows = []
for f in feats:
    for rg in ranges:
        rows.append((f, rg))
        for j, m in enumerate(models):
            s = grid[(grid.vectorizer == f) & (grid.ngram_range == rg) & (grid.model == m)]
            if len(s):
                mat[len(rows) - 1, j] = s.iloc[0]["macro_f1_mean"]
cmap = LinearSegmentedColormap.from_list("rl", ["#f3f4f6", "#c7d7ec", "#2b5d9e"])
fig, ax = plt.subplots(figsize=(5.6, 4.6))
im = ax.imshow(mat, cmap=cmap, vmin=0.25, vmax=0.65, aspect="auto")
ax.set_xticks(range(len(models)))
ax.set_xticklabels(["Naive\nBayes", "Logistic\nRegression", "Linear\nSVM"])
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([f"{'Count' if f == 'CountVectorizer' else 'TF-IDF'} {rg}" for f, rg in rows])
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        v = mat[i, j]
        ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7.6,
                color="white" if v > 0.52 else "#111827",
                fontweight="bold" if v == np.nanmax(mat) else "normal")
ax.set_title("CV macro-F1 across the 24-configuration grid")
ax.set_xlabel("classifier")
ax.set_ylabel("vectorizer and n-gram range")
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
cb.ax.tick_params(labelsize=7)
ax.set_xticks(np.arange(-0.5, len(models), 1), minor=True)
ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
ax.grid(which="minor", color="white", linewidth=1.4)
ax.tick_params(which="minor", length=0)
save(fig, "doc_fig_grid.png")

# ------------------------------------------------------- fig 5 test evaluation
fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), gridspec_kw={"width_ratios": [1.05, 1]})
cm = np.array(tm["confusion_matrix"]["matrix"])
ax = axes[0]
im = ax.imshow(cm, cmap=LinearSegmentedColormap.from_list("g", ["#ffffff", "#2b5d9e"]))
ax.set_xticks(range(3)); ax.set_yticks(range(3))
ax.set_xticklabels(["Neg", "Neu", "Pos"]); ax.set_yticklabels(["Neg", "Neu", "Pos"])
ax.set_xlabel("predicted"); ax.set_ylabel("actual")
ax.set_title("Confusion matrix (test, n = 1,258)")
for i in range(3):
    for j in range(3):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                color="white" if cm[i, j] > 250 else "#111827")
ax = axes[1]
rep = tm["test_report"]
x = np.arange(3)
w = 0.26
for k, (metric, color) in enumerate([("precision", "#2b5d9e"), ("recall", "#d97706"),
                                     ("f1-score", "#2f7d4f")]):
    vals = [rep[c][metric] for c in ["Negative", "Neutral", "Positive"]]
    ax.bar(x + (k - 1) * w, vals, w, label=metric.capitalize(), color=color)
ax.set_xticks(x); ax.set_xticklabels(["Negative", "Neutral", "Positive"])
ax.set_ylim(0, 1.05); ax.yaxis.set_major_formatter(PercentFormatter(1.0))
ax.set_title("Per-class scores on the held-out test set")
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=7)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e5e7eb", linewidth=0.6); ax.set_axisbelow(True)
fig.tight_layout()
save(fig, "doc_fig_test.png")

# --------------------------------------------------- fig 6 short vs long + label
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7), gridspec_kw={"width_ratios": [1, 1]})
ax = axes[0]
groups = ["Short reviews\n(<3 words)", "Longer reviews\n(\u22653 words)"]
accs = [tm["short_vs_long_accuracy"]["short"]["accuracy"],
        tm["short_vs_long_accuracy"]["long"]["accuracy"]]
ns = [tm["short_vs_long_accuracy"]["short"]["n"], tm["short_vs_long_accuracy"]["long"]["n"]]
b = ax.bar(groups, accs, color=["#7fa6cf", BLUE], width=0.5)
for bb, a, n in zip(b, accs, ns):
    ax.text(bb.get_x() + bb.get_width() / 2, a + 0.02, f"{a:.1%}\n(n = {n:,})", ha="center",
            fontsize=8)
ax.set_ylim(0, 1.02); ax.yaxis.set_major_formatter(PercentFormatter(1.0))
ax.set_title("Test accuracy by review length")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e5e7eb", linewidth=0.6); ax.set_axisbelow(True)
ax = axes[1]
crosstab = np.array([[32, 1, 0], [27, 6, 0], [1, 4, 28]])
labels_m = ["Negative", "Neutral", "Positive"]
im = ax.imshow(crosstab, cmap=LinearSegmentedColormap.from_list("l", ["#ffffff", "#2f7d4f"]))
ax.set_xticks(range(3)); ax.set_yticks(range(3))
ax.set_xticklabels(labels_m, rotation=25, ha="right", fontsize=7.2)
ax.set_yticklabels(labels_m, fontsize=7.2)
ax.set_xlabel("manual label"); ax.set_ylabel("star proxy label")
ax.set_title("Star proxy vs. manual label (n = 99)")
for i in range(3):
    for j in range(3):
        ax.text(j, i, crosstab[i, j], ha="center", va="center", fontsize=9,
                color="white" if crosstab[i, j] > 90 else "#111827")
fig.tight_layout()
save(fig, "doc_fig_labelcheck.png")

# ------------------------------------------------------------- fig 7 themes
th = (themes.groupby(["theme", "theme_label"], as_index=False)
      .agg(chain_rate=("chain_rate", "first"), hits=("n_hits", "sum"))
      .sort_values("chain_rate"))
fig, ax = plt.subplots(figsize=(6.2, 3.1))
bars = ax.barh(th["theme_label"], th["chain_rate"], color=BLUE, height=0.6)
for b, r, h in zip(bars, th["chain_rate"], th["hits"]):
    ax.text(r + 0.007, b.get_y() + b.get_height() / 2, f"{r:.1%}  ({h:,})", va="center",
            fontsize=7.6)
ax.set_xlim(0, 0.46)
ax.xaxis.set_major_formatter(PercentFormatter(1.0))
ax.set_xlabel("share of the 2,648 branch-attributable negative reviews")
ax.set_title("Complaint themes across the chain")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color="#e5e7eb", linewidth=0.6); ax.set_axisbelow(True)
save(fig, "doc_fig_themes.png")

# -------------------------------------------------------------- fig 8 terms
top = terms.head(18).iloc[::-1]
fig, ax = plt.subplots(figsize=(6.2, 4.4))
colors = [ORANGE if n == 2 else BLUE for n in top["n_words"]]
bars = ax.barh(top["term"], top["n_reviews"], color=colors, height=0.68)
for b, v in zip(bars, top["n_reviews"]):
    ax.text(v + 3, b.get_y() + b.get_height() / 2, f"{v:,}", va="center", fontsize=7.4)
ax.set_xlim(0, 570)
ax.set_xlabel("number of negative reviews containing the term or phrase")
ax.set_title("Most frequent complaint terms and phrases (chain level)")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color="#e5e7eb", linewidth=0.6); ax.set_axisbelow(True)
ax.tick_params(axis="y", labelsize=8)
save(fig, "doc_fig_terms.png")

# ------------------------------------------------------------- fig 9 branches
b = branch[branch["usable"]].sort_values("pct_negative")
fig, ax = plt.subplots(figsize=(6.3, 6.9))
colors = [RED if p >= 0.55 else (ORANGE if p >= 0.45 else GREEN) for p in b["pct_negative"]]
ax.barh(b["Branch"], b["pct_negative"], color=colors, height=0.66)
ax.axvline(b["pct_negative"].mean(), color="#111827", linestyle=(0, (3, 2)), linewidth=0.8)
ax.text(b["pct_negative"].mean() + 0.005, -0.8, f"chain mean {b['pct_negative'].mean():.1%}",
        fontsize=6.8, rotation=90, va="bottom")
ax.set_xlim(0, 0.72)
ax.xaxis.set_major_formatter(PercentFormatter(1.0))
ax.set_xlabel("share of the branch's reviews labelled negative")
ax.set_title("Negative-review share by branch (32 usable branches)")
ax.tick_params(axis="y", labelsize=6.9)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color="#e5e7eb", linewidth=0.6); ax.set_axisbelow(True)
save(fig, "doc_fig_branches.png")

# --------------------------------------------------------- fig 10 branch lift
p = prio.head(12).iloc[::-1]
fig, ax = plt.subplots(figsize=(6.3, 3.9))
vals = p["top_issue_1_lift"]
colors = [RED if n else ORANGE for n in p["top_issue_1_notable"]]
ax.barh(p["Branch"] + " \u2013 " + p["top_issue_1"], vals, color=colors, height=0.62)
for i, (v, r) in enumerate(zip(vals, p["top_issue_1_rate"])):
    ax.text(v + 0.03, i, f"\u00d7{v:.2f}  ({r:.0%} of complaints)", va="center", fontsize=7.2)
ax.axvline(1.0, color="#111827", linewidth=0.9)
ax.text(1.02, -0.9, "chain average", fontsize=6.8, rotation=90, va="bottom")
ax.set_xlim(0, 3.6)
ax.set_xlabel("lift of the branch's top issue over the chain rate")
ax.set_title("Branches with the most concentrated complaint issues")
ax.tick_params(axis="y", labelsize=7.0)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color="#e5e7eb", linewidth=0.6); ax.set_axisbelow(True)
save(fig, "doc_fig_branch_lift.png")

print("done")

