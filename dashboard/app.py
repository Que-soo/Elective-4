"""ReviewLens - Customer Sentiment Command Center.

A fresh, database-backed Streamlit application for branch managers and analysts.
All dashboard data is read from XAMPP MySQL (`reviewlens`); new raw datasets are
uploaded from the Data Manager tab and published by the analytics pipeline.

Run:
    streamlit run dashboard/app.py
"""
from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from wordcloud import STOPWORDS, WordCloud

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import db  # noqa: E402
import ingest  # noqa: E402

# ------------------------------------------------------------------ theme
# One palette for the whole system.
# - Sentiment always uses RED / AMBER / TEAL.
# - Magnitude and categories use one cool blue-teal family.
# - Amber appears only as a "notable" highlight in heatmaps.
NAVY = "#12263f"
BLUE = "#2f6fdb"
DEEP_BLUE = "#1f5597"
TEAL = "#15a37e"
AMBER = "#f2a93b"
RED = "#d94a5e"
SLATE = "#8892a4"
MUTED_BAR = "#cbd2dc"
GRID = "rgba(136,146,164,0.16)"

SENTIMENTS = ["Negative", "Neutral", "Positive"]
SENT_COLORS = {"Negative": RED, "Neutral": AMBER, "Positive": TEAL}
SENT_TINTS = {"Negative": "#fdecee", "Neutral": "#fff4de", "Positive": "#e3f6ef"}

# Sequential blues for density/magnitude.
RAMP = ["#eaf1fb", "#cfe0f8", "#a9c8f1", "#7faee7", "#5794da", "#3576c0", "#1f5597"]
# Light-only blues for the treemap so dark labels stay readable.
VOLUME_RAMP = ["#eef3fb", "#d7e6fa", "#b3d0f5", "#8fbcef", "#6da7ec"]
# Amber ramp reserved for notable heatmap cells.
AMBER_RAMP = ["#fdf0d8", "#f8d79a", "#f2a93b", "#d88715"]
# Cool categorical accents for non-sentiment groups.
CATEGORICAL = ["#2f6fdb", "#15a37e", "#5b6ee1", "#2fa8b8", "#7c66d6", "#4c8bf5"]
WORDCLOUD_COLORS = [BLUE, TEAL, "#5b6ee1", "#2fa8b8", AMBER, DEEP_BLUE]

st.set_page_config(
    page_title="ReviewLens | Sentiment Command Center",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1500px;}
h1 {font-size: 2.05rem; letter-spacing: -0.02em;}
h2 {font-size: 1.25rem; letter-spacing: -0.01em;}
h3 {font-size: 1.05rem;}
.rl-kpi {background:#f8fafc; border:1px solid #e4eaf2; border-left:4px solid #2f6fdb;
         border-radius:12px; padding:14px 16px; min-height:104px;}
.rl-kpi .label {color:#667085; font-size:0.78rem; text-transform:uppercase;
                letter-spacing:0.06em; font-weight:700;}
.rl-kpi .value {font-size:1.85rem; font-weight:700; color:#12263f; line-height:1.25;}
.rl-kpi .sub {color:#667085; font-size:0.8rem;}
.rl-note {color:#667085; font-size:0.86rem;}
.rl-badge {display:inline-block; background:#e8f4ef; color:#11674f; border-radius:999px;
           padding:3px 10px; font-size:0.76rem; font-weight:700;}
div[data-testid="stMetric"] {background:#f8fafc; border:1px solid #e4eaf2;
                             border-radius:10px; padding:10px 12px;}
</style>
""",
    unsafe_allow_html=True,
)


def kpi(label: str, value: str, sub: str = "", accent: str = BLUE) -> None:
    st.markdown(
        '<div class="rl-kpi" style="border-left-color:' + accent + '">'
        + '<div class="label">' + label + "</div>"
        + '<div class="value">' + value + "</div>"
        + '<div class="sub">' + sub + "</div></div>",
        unsafe_allow_html=True,
    )


def note(text: str) -> None:
    st.markdown('<div class="rl-note">' + text + "</div>", unsafe_allow_html=True)


def style_fig(fig, height: int = 340):
    fig.update_layout(
        height=height,
        margin=dict(l=6, r=6, t=10, b=6),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="#344054", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        hoverlabel=dict(font_size=12, bgcolor="white"),
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    return fig


def bar_height(rows: int, minimum: int = 280, per_row: int = 27) -> int:
    return max(minimum, per_row * rows + 90)


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner=False)
def load_data(stamp: str):
    return db.load_all()


stamp = db.stamp()
data = load_data(stamp)
if data is None:
    st.title("ReviewLens")
    st.error("No dataset has been published to MySQL yet.")
    st.info(
        "Start XAMPP's MySQL service, then run `python dashboard/setup_database.py` "
        "from the project folder. After that, refresh this page."
    )
    st.stop()

reviews = data["reviews"]
predictions = data["predictions"]
cv = data["cv_results"]
terms_chain = data["complaint_terms_chain"]
terms_branch = data["complaint_terms_branch"]
themes = data["complaint_themes_branch"]
priorities = data["branch_priorities"]
branches = data["branch_summary"]
meta = db.meta() or {}

all_branches = sorted(reviews["Branch"].dropna().unique())
dmin = reviews["review_date"].min().date()
dmax = reviews["review_date"].max().date()

# ------------------------------------------------------------------ sidebar / filters
with st.sidebar:
    st.markdown("## ReviewLens")
    note("For branch managers, operations, QA staff and chain owners")

    st.divider()
    st.subheader("Filters")

    st.session_state.setdefault("rl_branches", [])
    st.session_state.setdefault("rl_cities", [])
    st.session_state.setdefault("rl_dates", (dmin, dmax))
    st.session_state.setdefault("rl_sents", SENTIMENTS)
    st.session_state.setdefault("rl_ratings", [1, 2, 3, 4, 5])
    st.session_state.setdefault("rl_usable", False)

    sel_branches = st.multiselect(
        "Branch", all_branches, key="rl_branches", placeholder="All branches"
    )
    pool = reviews[reviews["Branch"].isin(sel_branches or all_branches)]
    city_options = sorted(pool["City"].dropna().unique())
    sel_cities = st.multiselect(
        "City", city_options, key="rl_cities", placeholder="All cities"
    )
    date_range = st.date_input(
        "Date range", key="rl_dates", min_value=dmin, max_value=dmax, format="MM/DD/YYYY"
    )
    sel_sents = st.multiselect("Sentiment label", SENTIMENTS, key="rl_sents")
    sel_ratings = st.multiselect("Star rating", [1, 2, 3, 4, 5], key="rl_ratings")
    only_usable = st.checkbox("Hide branches with < 30 reviews", key="rl_usable")

    if st.button("Reset all filters", width="stretch"):
        st.session_state["rl_branches"] = []
        st.session_state["rl_cities"] = []
        st.session_state["rl_dates"] = (dmin, dmax)
        st.session_state["rl_sents"] = SENTIMENTS
        st.session_state["rl_ratings"] = [1, 2, 3, 4, 5]
        st.session_state["rl_usable"] = False
        st.rerun()

    st.divider()
    note("Database: `" + db.DB_NAME + "` on XAMPP MySQL • local access")

# Resolve a safe date window even while the user is mid-selection.
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start, end = date_range
else:
    start, end = dmin, dmax

branches_in_view = sel_branches or all_branches
view = reviews[
    reviews["Branch"].isin(branches_in_view)
    & reviews["City"].isin(sel_cities or city_options)
    & reviews["review_date"].dt.date.between(start, end)
    & reviews["sentiment"].isin(sel_sents or SENTIMENTS)
    & reviews["rating"].isin(sel_ratings or [1, 2, 3, 4, 5])
]
if only_usable:
    view = view[view["branch_usable"]]

neg_view = view[view["sentiment"] == "Negative"]
complaints = view[
    view["sentiment"].eq("Negative")
    & view["branch_attributable"]
    & view["branch_usable"]
]

scope = (
    "All branches"
    if not sel_branches
    else f"{len(sel_branches)} selected branch" + ("es" if len(sel_branches) != 1 else "")
)

st.title("Customer Sentiment at a Glance")
note(
    f"{scope} · {start:%b %d, %Y} – {end:%b %d, %Y} · "
    f"{meta.get('source_name', 'dataset')}"
)

tabs = st.tabs(
    [
        "Overview",
        "Branch Explorer",
        "Complaints",
        "Review Explorer",
        "Quality & Model",
        "Data Manager",
    ]
)

# ================================================================== 1. OVERVIEW
with tabs[0]:
    if view.empty:
        st.info("No reviews match the current filters. Try resetting them.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kpi("Reviews in view", f"{len(view):,}", f"{view['Branch'].nunique()} branches")
        with c2:
            neg_share = len(neg_view) / len(view)
            kpi(
                "Negative share",
                f"{neg_share:.1%}",
                f"{len(neg_view):,} negative reviews",
                RED,
            )
        with c3:
            kpi(
                "Average rating",
                f"{view['rating'].mean():.2f} ★",
                f"of 5 · {len(view):,} ratings",
                AMBER,
            )
        with c4:
            kpi(
                "Branch complaints",
                f"{len(complaints):,}",
                "negative, not rider-related",
                TEAL,
            )

        st.divider()
        left, right = st.columns([1, 2.2])
        with left:
            st.subheader("Sentiment mix")
            counts = view["sentiment"].value_counts().reindex(SENTIMENTS).dropna()
            fig = go.Figure(
                go.Pie(
                    labels=counts.index,
                    values=counts.values,
                    hole=0.64,
                    sort=False,
                    marker=dict(
                        colors=[SENT_COLORS[s] for s in counts.index],
                        line=dict(color="white", width=2),
                    ),
                    textinfo="label+percent",
                    textposition="outside",
                    hovertemplate="%{label}: %{value:,} (%{percent})<extra></extra>",
                )
            )
            st.plotly_chart(style_fig(fig, 330), width="stretch")

        with right:
            st.subheader("Review volume over time")
            note("Monthly review counts split by the star-rating sentiment label.")
            monthly = (
                view.groupby(["month", "sentiment"]).size().unstack(fill_value=0)
                .reindex(columns=SENTIMENTS, fill_value=0).reset_index()
            )
            fig = px.bar(
                monthly,
                x="month",
                y=SENTIMENTS,
                color_discrete_map=SENT_COLORS,
                labels={"month": "Month", "value": "Reviews", "variable": "Sentiment"},
            )
            fig.update_traces(marker_line_width=0)
            fig.update_layout(barmode="stack")
            st.plotly_chart(style_fig(fig, 330), width="stretch")

        st.divider()
        left, right = st.columns([1, 1.6])
        with left:
            st.subheader("Star ratings")
            rating_counts = view["rating"].value_counts().sort_index()
            fig = px.bar(
                x=[f"{r} ★" for r in rating_counts.index],
                y=rating_counts.values,
                color=[SENT_COLORS["Negative"] if r <= 2 else
                       SENT_COLORS["Neutral"] if r == 3 else SENT_COLORS["Positive"]
                       for r in rating_counts.index],
                text=rating_counts.values,
                labels={"x": "Rating", "y": "Reviews"},
            )
            fig.update_traces(textposition="outside", marker_line_width=0)
            st.plotly_chart(style_fig(fig, 300), width="stretch")

        with right:
            st.subheader("Words customers use")
            note(
                "From negative reviews when available, otherwise all reviews in view. "
                "Larger words appear more often."
            )
            text_series = (
                neg_view["text_clean"] if not neg_view.empty else view["text_clean"]
            ).dropna().astype(str)
            text_series = text_series[text_series.str.strip().ne("")]
            if text_series.empty:
                st.info("No review text in view.")
            else:
                stop = set(STOPWORDS) | {
                    "jollibee", "foodpanda", "order", "ordered", "ordering",
                    "delivery", "delivered", "please", "thank", "thanks",
                    "food", "item", "items", "branch", "store", "rider", "app",
                }
                def cloud_color(word, font_size, position, orientation,
                                random_state=None, **kwargs):
                    # Deterministic per word, so reloads keep the same colours.
                    index = sum(ord(char) for char in word.lower()) % len(WORDCLOUD_COLORS)
                    return WORDCLOUD_COLORS[index]

                cloud = WordCloud(
                    width=1000, height=440, background_color="white", stopwords=stop,
                    collocations=False, max_words=90, prefer_horizontal=0.9,
                    color_func=cloud_color,
                ).generate(" ".join(text_series))
                fig, ax = plt.subplots(figsize=(12, 5))
                ax.imshow(cloud, interpolation="bilinear")
                ax.axis("off")
                st.pyplot(fig, width="stretch")
                plt.close(fig)

        st.divider()
        st.subheader("Most mentioned complaint terms")
        if len(sel_branches) == 1:
            top_terms = (
                terms_branch[terms_branch["Branch"].isin(branches_in_view)]
                .groupby("term", as_index=False)["n_reviews"].sum()
                .sort_values("n_reviews", ascending=False).head(12).iloc[::-1]
            )
            term_source = "selected branch"
        elif len(sel_branches) > 1:
            top_terms = (
                terms_branch[terms_branch["Branch"].isin(branches_in_view)]
                .groupby("term", as_index=False)["n_reviews"].sum()
                .sort_values("n_reviews", ascending=False).head(12).iloc[::-1]
            )
            term_source = "selected branches"
        else:
            top_terms = terms_chain.head(12).iloc[::-1]
            term_source = "all branches"
        note(f"Source: {term_source} · count is the number of complaints mentioning the term.")
        fig = px.bar(
            top_terms,
            x="n_reviews",
            y="term",
            orientation="h",
            text="n_reviews",
            labels={"n_reviews": "Complaints", "term": ""},
        )
        fig.update_traces(marker_color=BLUE, textposition="outside", marker_line_width=0)
        st.plotly_chart(style_fig(fig, bar_height(len(top_terms))), width="stretch")

        st.subheader("Where the reviews come from")
        tree = view.groupby(["City", "sentiment"]).size().reset_index(name="Reviews")
        if not tree.empty:
            fig = px.treemap(
                tree,
                path=[px.Constant("All cities"), "City", "sentiment"],
                values="Reviews",
                color="Reviews",
                color_continuous_scale=VOLUME_RAMP,
                hover_data={"Reviews": True},
            )
            # Light blue tiles keep the dark labels readable.
            fig.update_traces(
                marker=dict(line=dict(width=1, color="white")),
                textfont_color=NAVY,
            )
            st.plotly_chart(style_fig(fig, 360), width="stretch")

        st.divider()
        st.subheader("Chain at a glance")
        note("Coverage and complaint rate in the current view — a quick briefing for owners.")
        o1, o2, o3, o4 = st.columns(4)
        o1.metric("Cities", f"{view['City'].nunique():,}")
        o2.metric("Branches in view", f"{view['Branch'].nunique():,}")
        o3.metric("Complaint rate", f"{len(complaints) / len(view):.1%}")
        o4.metric("Low-volume branches (chain)", f"{int((~branches['usable']).sum()):,}")

        st.subheader("Branch extremes")
        note("Highest and lowest negative share in view, with exportable tables for follow-up.")
        ext = (
            view.groupby("Branch")
            .agg(
                Reviews=("uuid", "size"),
                **{"Negative %": ("sentiment", lambda s: (s == "Negative").mean())},
            )
            .reset_index()
        )
        ext = ext[ext["Reviews"] >= 5]
        left, right = st.columns(2)
        panels = (
            (left, "Needs attention (highest negative share)",
             ext.sort_values("Negative %", ascending=False).head(5), "needs_attention"),
            (right, "Best performers (lowest negative share)",
             ext.sort_values("Negative %").head(5), "best_performers"),
        )
        for column, caption, rows, filename in panels:
            with column:
                st.caption(caption)
                if not rows.empty:
                    st.dataframe(
                        rows,
                        hide_index=True,
                        width="stretch",
                        column_config={
                            "Negative %": st.column_config.ProgressColumn(
                                "Negative %", format="%.1f%%", min_value=0, max_value=1
                            )
                        },
                    )
                    st.download_button(
                        "Download table (CSV)",
                        rows.to_csv(index=False).encode("utf-8-sig"),
                        f"reviewlens_{filename}.csv",
                        "text/csv",
                    )

# ================================================================== 2. BRANCHES
with tabs[1]:
    st.subheader("Branch scorecard")
    note("Sorted by negative share. Complaints exclude rider-blamed and low-volume branches.")
    score = (
        view.groupby("Branch")
        .agg(
            Reviews=("uuid", "size"),
            **{
                "Negative %": ("sentiment", lambda s: (s == "Negative").mean()),
                "Avg rating": ("rating", "mean"),
            },
        )
        .reset_index()
    )
    comp_counts = complaints.groupby("Branch").size().rename("Complaints")
    score = score.merge(comp_counts, on="Branch", how="left")
    score["Complaints"] = score["Complaints"].fillna(0).astype(int)
    top_issue = priorities.set_index("Branch")["top_issue_1"]
    score["Top issue"] = score["Branch"].map(top_issue).fillna("—")
    score = score.sort_values("Negative %", ascending=False)
    if score.empty:
        st.info("No branches in view.")
    else:
        st.dataframe(
            score,
            hide_index=True,
            width="stretch",
            column_config={
                "Branch": st.column_config.TextColumn("Branch", width="medium"),
                "Reviews": st.column_config.NumberColumn("Reviews", format="%d"),
                "Negative %": st.column_config.ProgressColumn(
                    "Negative %", format="%.1f%%", min_value=0, max_value=1
                ),
                "Avg rating": st.column_config.NumberColumn("Avg rating", format="%.2f ★"),
                "Complaints": st.column_config.NumberColumn("Complaints", format="%d"),
            },
        )
        st.download_button(
            "Download branch scorecard (CSV)",
            score.to_csv(index=False).encode("utf-8-sig"),
            "reviewlens_branch_scorecard.csv",
            "text/csv",
        )

    st.divider()
    st.subheader("Issue mix by branch")
    note(
        "Share of each branch's complaints that mention an issue. Darker cells = more common; "
        "orange = notably above the chain average."
    )
    th = themes[themes["Branch"].isin(branches_in_view)]
    if th.empty:
        st.info("No complaint themes for the selected branches.")
    else:
        theme_order = (
            themes.groupby("theme_label")["chain_rate"].first()
            .sort_values(ascending=False).index.tolist()
        )
        branch_order = (
            th.groupby("Branch")["n_complaints"].first()
            .sort_values(ascending=False).index.tolist()
        )
        pivot = lambda col: th.pivot(index="Branch", columns="theme_label", values=col) \
            .reindex(index=branch_order, columns=theme_order)
        rate = pivot("rate") * 100
        lift = pivot("lift")
        notable = pivot("notable").astype(bool)
        zmax = float(np.nanmax(rate.values))
        ramp_blue = [[i / (len(RAMP) - 1), c] for i, c in enumerate(RAMP)]
        ramp_orange = [[i / (len(AMBER_RAMP) - 1), c]
                       for i, c in enumerate(AMBER_RAMP)]
        fig = go.Figure()
        fig.add_trace(
            go.Heatmap(
                z=rate.values, x=theme_order, y=branch_order,
                colorscale=ramp_blue, zmin=0, zmax=zmax, xgap=2, ygap=2,
                text=np.where(notable.values, "", np.vectorize(
                    lambda v: f"{v:.0f}%" if pd.notna(v) else "")(rate.values)),
                texttemplate="%{text}",
                hovertemplate="<b>%{y}</b> · %{x}<br>%{z:.0f}% of complaints<extra></extra>",
                colorbar=dict(title="% of complaints", ticksuffix="%", thickness=12),
            )
        )
        fig.add_trace(
            go.Heatmap(
                z=np.where(notable.values, rate.values, np.nan),
                x=theme_order, y=branch_order,
                colorscale=ramp_orange, zmin=0, zmax=zmax, xgap=2, ygap=2,
                textfont_color=NAVY,
                text=np.where(notable.values, np.vectorize(
                    lambda v: f"{v:.0f}%" if pd.notna(v) else "")(rate.values), ""),
                texttemplate="%{text}", showscale=False,
                hovertemplate="<b>%{y}</b> · %{x}<br>%{z:.0f}% (notable)<extra></extra>",
            )
        )
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(side="top", showgrid=False)
        st.plotly_chart(style_fig(fig, max(320, 30 * len(branch_order) + 110)),
                        width="stretch")

    st.divider()
    st.subheader("Negative share by branch")
    chain_neg = branches["n_negative"].sum() / branches["n_reviews"].sum()
    bs = branches[branches["Branch"].isin(branches_in_view)].copy()
    bs = bs.sort_values("pct_negative")
    if not bs.empty:
        fig = px.bar(
            bs, x="pct_negative", y="Branch", orientation="h",
            color=bs["usable"].map({True: "Enough reviews", False: "Low volume"}),
            color_discrete_map={"Enough reviews": BLUE, "Low volume": MUTED_BAR},
            custom_data=["n_negative", "n_reviews"],
            labels={"pct_negative": "Negative share", "Branch": ""},
        )
        fig.update_traces(
            hovertemplate="<b>%{y}</b><br>%{x:.1%} negative (%{customdata[0]} of "
                          "%{customdata[1]})<extra></extra>"
        )
        fig.add_vline(
            x=chain_neg, line_color=SLATE, line_width=1.5,
            annotation_text=f"Chain average {chain_neg:.1%}",
            annotation_position="bottom right", annotation_font_color=SLATE,
        )
        fig.update_xaxes(tickformat=".0%", range=[0, max(0.75, bs["pct_negative"].max() + 0.05)])
        st.plotly_chart(style_fig(fig, bar_height(len(bs))), width="stretch")

    st.divider()
    st.subheader("Single branch deep dive")
    focus_options = [b for b in branches_in_view if b in set(view["Branch"])]
    if focus_options:
        focus = st.selectbox("Choose a branch", focus_options, key="rl_focus")
        fv = view[view["Branch"] == focus]
        chain_rating = reviews["rating"].mean()
        branch_neg = (fv["sentiment"] == "Negative").mean()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Reviews", f"{len(fv):,}")
        m2.metric(
            "Negative share",
            f"{branch_neg:.1%}",
            f"{(branch_neg - chain_neg) * 100:+.1f} pts vs chain",
            delta_color="inverse",
        )
        m3.metric(
            "Average rating",
            f"{fv['rating'].mean():.2f} ★",
            f"{fv['rating'].mean() - chain_rating:+.2f} vs chain",
        )
        m4.metric("Complaints", f"{len(complaints[complaints['Branch'] == focus]):,}")
        ft = themes[themes["Branch"] == focus].sort_values("n_hits", ascending=False).head(6)
        if not ft.empty:
            fig = px.bar(
                ft.iloc[::-1], x="n_hits", y="theme_label", orientation="h",
                text="n_hits", labels={"n_hits": "Complaints", "theme_label": ""},
            )
            fig.update_traces(marker_color=BLUE, textposition="outside", marker_line_width=0)
            st.plotly_chart(style_fig(fig, bar_height(len(ft))), width="stretch")
            st.download_button(
                f"Download issue detail — {focus} (CSV)",
                ft.to_csv(index=False).encode("utf-8-sig"),
                "reviewlens_branch_issues.csv",
                "text/csv",
            )
        recent = (
            fv[fv["sentiment"] == "Negative"]
            .sort_values("review_date", ascending=False)
            .head(5)[["review_date", "rating", "text_clean"]]
        )
        if not recent.empty:
            st.caption("Latest negative reviews")
            st.dataframe(
                recent.rename(columns={"review_date": "Date", "rating": "Rating",
                                       "text_clean": "Review"}),
                hide_index=True, width="stretch",
            )
            st.download_button(
                f"Download branch reviews — {focus} (CSV)",
                fv[["review_date", "rating", "sentiment", "Branch", "text_clean"]]
                .to_csv(index=False).encode("utf-8-sig"),
                "reviewlens_branch_reviews.csv",
                "text/csv",
            )

# ================================================================== 3. COMPLAINTS
with tabs[2]:
    st.subheader("What customers complain about")
    note("Theme counts come from the complaint corpus of the selected branches.")
    th = themes[themes["Branch"].isin(branches_in_view)]
    if th.empty:
        st.info("No complaint records for the selected branches.")
    else:
        mix = (
            th.groupby("theme_label", as_index=False)["n_hits"].sum()
            .sort_values("n_hits", ascending=False)
        )
        col1, col2 = st.columns([1, 1.5])
        with col1:
            fig = go.Figure(
                go.Pie(
                    labels=mix["theme_label"], values=mix["n_hits"], hole=0.55,
                    textinfo="percent", hovertemplate="%{label}: %{value:,}<extra></extra>",
                    marker=dict(
                        colors=[CATEGORICAL[i % len(CATEGORICAL)] for i in range(len(mix))],
                        line=dict(color="white", width=2),
                    ),
                )
            )
            st.plotly_chart(style_fig(fig, 380), width="stretch")
        with col2:
            fig = px.bar(
                mix.iloc[::-1], x="n_hits", y="theme_label", orientation="h",
                text="n_hits", labels={"n_hits": "Theme mentions", "theme_label": ""},
            )
            fig.update_traces(marker_color=BLUE, textposition="outside", marker_line_width=0)
            st.plotly_chart(style_fig(fig, max(380, 30 * len(mix) + 80)),
                            width="stretch")

        st.divider()
        st.subheader("Complaint volume over time")
        note("Negative, branch-attributable reviews per month in the current view.")
        trend = (
            complaints.groupby("month").size().reset_index(name="Complaints")
        )
        if not trend.empty:
            fig = px.area(
                trend, x="month", y="Complaints",
                labels={"month": "Month", "Complaints": "Complaints"},
            )
            fig.update_traces(line_color=RED, fillcolor="rgba(217,74,94,0.14)")
            st.plotly_chart(style_fig(fig, 300), width="stretch")

        st.divider()
        st.subheader("Priority matrix")
        note(
            "Bubble size = total reviews. Top-right branches have many complaints AND a high "
            "negative share — investigate those first."
        )
        pri = priorities[priorities["Branch"].isin(branches_in_view)].copy()
        pri = pri.merge(
            branches[["Branch", "pct_negative", "n_reviews"]], on="Branch", how="left"
        )
        if not pri.empty:
            fig = px.scatter(
                pri, x="n_complaints", y="pct_negative", size="n_reviews",
                color="top_issue_1", hover_name="Branch",
                color_discrete_sequence=CATEGORICAL,
                size_max=45,
                labels={
                    "n_complaints": "Number of complaints",
                    "pct_negative": "Negative share of reviews",
                    "top_issue_1": "Top issue",
                },
            )
            fig.update_traces(marker=dict(line=dict(width=1, color="white"), opacity=0.85))
            fig.update_yaxes(tickformat=".0%")
            st.plotly_chart(style_fig(fig, 420), width="stretch")

        st.subheader("Branch priority table")
        show_pri = pri.copy()
        if not show_pri.empty:
            show_pri["pct_negative"] = show_pri["pct_negative"] * 100
            show_pri["share_of_chain_complaints"] = show_pri["share_of_chain_complaints"] * 100
            st.dataframe(
                show_pri[[
                    "Branch", "n_complaints", "pct_negative", "top_issue_1",
                    "top_issue_1_lift", "top_issue_2", "top_issue_2_lift",
                    "share_of_chain_complaints",
                ]].sort_values("n_complaints", ascending=False),
                hide_index=True,
                width="stretch",
                column_config={
                    "Branch": st.column_config.TextColumn("Branch"),
                    "n_complaints": st.column_config.NumberColumn("Complaints", format="%d"),
                    "pct_negative": st.column_config.NumberColumn("Negative %", format="%.1f%%"),
                    "top_issue_1": "Top issue",
                    "top_issue_1_lift": st.column_config.NumberColumn(
                        "Top issue vs chain", format="%.1f×"
                    ),
                    "top_issue_2": "Second issue",
                    "top_issue_2_lift": st.column_config.NumberColumn(
                        "Second issue vs chain", format="%.1f×"
                    ),
                    "share_of_chain_complaints": st.column_config.NumberColumn(
                        "Share of all complaints", format="%.1f%%"
                    ),
                },
            )

# ================================================================== 4. REVIEWS
with tabs[3]:
    st.subheader("Review explorer")
    note(
        "For QA: inspect individual reviews and compare the star-based label with the "
        "model's reading of the text."
    )
    pred_map = predictions.set_index("uuid")["predicted"]
    qa_view = view.copy()
    qa_view["Model"] = qa_view["uuid"].map(pred_map)
    mode = st.radio(
        "Review set",
        ["All reviews", "Label disagreements", "Rider-related", "Short reviews"],
        horizontal=True,
        key="rl_review_mode",
    )
    if mode == "Label disagreements":
        qa_view = qa_view[qa_view["Model"].notna()
                          & qa_view["Model"].ne(qa_view["sentiment"])]
        note("Only held-out test reviews where the star label and model prediction differ.")
    elif mode == "Rider-related":
        qa_view = qa_view[qa_view["rider_blamed"]]
        note("Complaints blamed on the rider rather than the branch.")
    elif mode == "Short reviews":
        qa_view = qa_view[qa_view["is_short"]]
        note("Reviews with fewer than three words.")

    search = st.text_input("Search review text", placeholder="e.g. gravy, malamig, late")
    if search:
        qa_view = qa_view[
            qa_view["text_clean"].str.contains(search, case=False, regex=False, na=False)
        ]
    st.caption(f"{len(qa_view):,} reviews · click a column header to sort")
    if qa_view.empty:
        st.info("No reviews match the current filters and search.")
    else:
        shown = pd.DataFrame(
            {
                "Branch": qa_view["Branch"],
                "City": qa_view["City"],
                "Date": qa_view["review_date"],
                "Stars": qa_view["rating"],
                "Label": qa_view["sentiment"],
                "Model": qa_view["Model"].fillna("—"),
                "Review": qa_view["text_clean"],
            }
        ).sort_values("Date", ascending=False)

        def tint(value):
            return (
                "background-color: " + SENT_TINTS.get(value, "white") + "; color:" + NAVY
            )

        styled = shown.style.map(
            tint, subset=[c for c in ("Label", "Model") if c in shown]
        )
        st.dataframe(
            styled,
            hide_index=True,
            width="stretch",
            height=560,
            column_config={
                "Date": st.column_config.DatetimeColumn("Date", format="MMM D, YYYY h:mm A"),
                "Stars": st.column_config.NumberColumn("Stars", format="%d ★"),
                "Review": st.column_config.TextColumn("Review text", width="large"),
            },
        )
        st.download_button(
            "Download these reviews (CSV)",
            shown.to_csv(index=False).encode("utf-8-sig"),
            f"reviewlens_{mode.lower().replace(' ', '_')}.csv",
            "text/csv",
        )

# ================================================================== 5. QUALITY & MODEL
with tabs[4]:
    st.subheader("Data quality")
    note("Completeness and flag counts for the published dataset — the QA starting point.")
    q1, q2, q3, q4, q5 = st.columns(5)
    q1.metric("Reviews", f"{len(reviews):,}")
    q2.metric("With review text", f"{reviews['text_clean'].notna().mean():.1%}")
    q3.metric("Missing rider rating", f"{reviews['rider_rating'].isna().mean():.1%}")
    q4.metric("Short reviews", f"{reviews['is_short'].sum():,}")
    q5.metric("Rider-blamed", f"{reviews['rider_blamed'].sum():,}")

    quality = pd.DataFrame(
        [
            {"Check": "Star rating present", "Rows": int(reviews["rating"].notna().sum())},
            {"Check": "Branch attributed", "Rows": int(reviews["branch_attributable"].sum())},
            {"Check": "Usable branch (>= 30 reviews)",
             "Rows": int(reviews["branch_usable"].sum())},
            {"Check": "Rider rating missing",
             "Rows": int(reviews["rider_rating"].isna().sum())},
            {"Check": "Short review (< 3 words)", "Rows": int(reviews["is_short"].sum())},
        ]
    )
    quality["% of reviews"] = quality["Rows"] / len(reviews)
    st.dataframe(
        quality,
        hide_index=True,
        width="stretch",
        column_config={
            "Rows": st.column_config.NumberColumn("Rows", format="%d"),
            "% of reviews": st.column_config.NumberColumn("% of reviews", format="%.1f%%"),
        },
    )

    st.divider()
    st.subheader("Label vs model agreement")
    note(
        "The label comes from the customer's star rating; the model reads only the text. "
        "Disagreements are reviewed by QA — they are not automatically corrected."
    )
    actual = predictions["sentiment"]
    predicted = predictions["predicted"]
    agreement = (actual == predicted).mean()
    d1, d2, d3 = st.columns(3)
    d1.metric("Held-out test reviews", f"{len(predictions):,}")
    d2.metric("Agreement", f"{agreement:.1%}")
    d3.metric("Disagreements", f"{int((actual != predicted).sum()):,}")

    left, right = st.columns([1, 1.4])
    with left:
        st.subheader("Confusion matrix")
        cm = pd.crosstab(actual, predicted).reindex(
            index=SENTIMENTS, columns=SENTIMENTS, fill_value=0
        )
        row_pct = cm.div(cm.sum(axis=1), axis=0)
        text = [
            [f"{n}<br>({r:.0%})" for n, r in zip(nr, rr)]
            for nr, rr in zip(cm.values, row_pct.values)
        ]
        ramp = [[i / (len(RAMP) - 1), c] for i, c in enumerate(RAMP)]
        fig = go.Figure(
            go.Heatmap(
                z=cm.values,
                x=[f"Pred {s}" for s in SENTIMENTS],
                y=[f"Actual {s}" for s in SENTIMENTS],
                text=text, texttemplate="%{text}", textfont_size=14,
                colorscale=ramp, showscale=False, xgap=2, ygap=2,
                hovertemplate="%{y} → %{x}: %{z} reviews<extra></extra>",
            )
        )
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(side="top", showgrid=False)
        st.plotly_chart(style_fig(fig, 330), width="stretch")

    with right:
        st.subheader("Per-class precision · recall · F1")
        per_class = []
        for label in SENTIMENTS:
            tp = ((predicted == label) & (actual == label)).sum()
            prec = tp / max((predicted == label).sum(), 1)
            rec = tp / max((actual == label).sum(), 1)
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            per_class.append({"Sentiment": label, "Precision": prec,
                              "Recall": rec, "F1": f1})
        per_class = pd.DataFrame(per_class)
        long = per_class.melt(id_vars="Sentiment", var_name="Metric", value_name="Score")
        fig = px.bar(
            long, x="Sentiment", y="Score", color="Metric", barmode="group",
            text_auto=".2f", color_discrete_sequence=CATEGORICAL[:3],
        )
        fig.update_traces(marker_line_width=0, textposition="outside")
        fig.update_yaxes(range=[0, 1.08])
        st.plotly_chart(style_fig(fig, 330), width="stretch")
        st.warning(
            "Neutral is genuinely weak: 3-star text usually reads mildly positive or "
            "negative, so the model confuses it with both neighbours. Reported as-is."
        )

    disagreements = predictions[actual.ne(predicted)].copy()
    by_branch = (
        disagreements.groupby("Branch").size().rename("Disagreements").reset_index()
    )
    totals = predictions.groupby("Branch").size().rename("Test reviews")
    by_branch = by_branch.join(totals, on="Branch")
    by_branch["Disagreement %"] = (
        by_branch["Disagreements"] / by_branch["Test reviews"]
    )
    by_branch = by_branch.sort_values("Disagreement %", ascending=False)
    st.subheader("Disagreements by branch")
    if not by_branch.empty:
        st.dataframe(
            by_branch.head(15),
            hide_index=True,
            width="stretch",
            column_config={
                "Disagreement %": st.column_config.ProgressColumn(
                    "Disagreement %", format="%.1f%%", min_value=0, max_value=1
                )
            },
        )
        st.download_button(
            "Download disagreement export (CSV)",
            disagreements.to_csv(index=False).encode("utf-8-sig"),
            "reviewlens_label_disagreements.csv",
            "text/csv",
        )

    st.divider()
    st.subheader("Model selection")
    best = cv[cv["is_best"]].iloc[0] if cv["is_best"].any() else cv.iloc[0]
    e1, e2 = st.columns(2)
    e1.metric("Selected model", str(best["config"]))
    e2.metric("CV macro-F1", f"{best['macro_f1_mean']:.3f}",
              f"± {best['macro_f1_std']:.3f}")
    note("5-fold cross-validation over every trained configuration; blue row = selected.")
    cols = [
        "rank", "config", "vectorizer", "ngram_range", "model", "macro_f1_mean",
        "macro_f1_std", "accuracy_mean", "f1_neutral_mean", "fit_seconds",
    ]
    cols = [c for c in cols if c in cv.columns]
    board = cv[cols].sort_values("rank").head(15).copy()
    best_flag = cv.sort_values("rank").head(15)["is_best"].astype(bool)
    def highlight(row):
        return ["background-color:#e8f1fd; font-weight:600"] * len(row) \
            if bool(best_flag.loc[row.name]) else [""] * len(row)
    st.dataframe(
        board.style.apply(highlight, axis=1).format(precision=3),
        hide_index=True,
        width="stretch",
    )

# ================================================================== 6. DATA MANAGER
with tabs[5]:
    st.subheader("Database status")
    if meta:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Status", str(meta.get("status", "—")).upper())
        m2.metric("Published rows", f"{int(meta.get('n_reviews') or 0):,}")
        m3.metric("Test rows", f"{int(meta.get('n_test') or 0):,}")
        m4.metric("Published", str(meta.get("uploaded_at", "—"))[:19])

    st.divider()
    st.subheader("Publish a new dataset")
    note(
        "Upload a raw Foodpanda-style reviews CSV. Required columns: "
        "`StoreId`, `uuid`, `createdAt`, `text`, `overall`. "
        "The existing restaurant/branch list and Tagalog lexicons are reused automatically."
    )
    uploaded = st.file_uploader("Choose a raw reviews CSV", type=["csv"])
    if uploaded is not None:
        try:
            preview = ingest.read_upload(uploaded.getvalue())
            st.caption(f"{len(preview):,} rows · {len(preview.columns)} columns")
            st.dataframe(preview.head(5), hide_index=True, width="stretch")
            st.session_state["rl_upload_bytes"] = uploaded.getvalue()
            st.session_state["rl_upload_name"] = uploaded.name
        except Exception as exc:
            st.error(str(exc))

    go_button = st.button(
        "Process & publish to dashboard",
        type="primary",
        disabled="rl_upload_bytes" not in st.session_state,
    )
    if go_button:
        progress = st.progress(0.0, text="Starting ...")
        status = st.empty()
        def report(message: str, pct: int):
            progress.progress(min(pct, 99) / 100, text=message)
            status.caption(message)
        try:
            result = ingest.ingest(
                st.session_state["rl_upload_bytes"],
                st.session_state["rl_upload_name"],
                progress=report,
            )
            progress.progress(1.0, text="Done")
            st.success(
                f"Published **{result['reviews']:,}** reviews from "
                f"**{result['source_name']}** ({result['branches']} branches). "
                "Dashboard is now using the new dataset."
            )
            with st.expander("Processing log"):
                st.code(result["log"][-6000:], language="text")
            st.session_state.pop("rl_upload_bytes", None)
            st.session_state.pop("rl_upload_name", None)
            st.cache_data.clear()
            st.rerun()
        except Exception as exc:
            st.error(str(exc))

    st.divider()
    st.subheader("Restore the bundled dataset")
    note("Replaces the published dataset with the project's original `output/` results.")
    confirm = st.checkbox("I understand this replaces the currently published dataset")
    if st.button("Restore bundled dataset", disabled=not confirm):
        with st.spinner("Restoring ..."):
            result = ingest.restore_bundled()
        st.success(f"Restored {result['reviews']:,} reviews from output/.")
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.subheader("Publish history")
    history = db.history(15)
    if history.empty:
        st.info("No publish events yet.")
    else:
        st.dataframe(history, hide_index=True, width="stretch")

    st.divider()
    st.subheader("Work with phpMyAdmin")
    note(
        "**Database:** `reviewlens` · **User:** `root` · **Password:** blank (XAMPP default). "
        "Open http://localhost/phpmyadmin to inspect or edit the tables directly. "
        "The dashboard reads these tables on every refresh, so changes appear immediately. "
        "Tables: `reviews`, `predictions`, `cv_results`, `complaint_terms_chain`, "
        "`complaint_terms_branch`, `complaint_themes_branch`, `branch_priorities`, "
        "`branch_summary`, `dataset_meta`, `ingestion_log`."
    )
    st.download_button(
        "Download all published reviews (CSV)",
        reviews.to_csv(index=False).encode("utf-8-sig"),
        "reviewlens_published_reviews.csv",
        "text/csv",
    )
