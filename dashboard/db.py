"""MySQL/MariaDB data layer for ReviewLens.

The database is the source of truth for the dashboard: the Streamlit app reads
through load_all(), and new datasets are made visible with publish().

Connection settings can be overridden with environment variables:
    REVIEWLENS_DB_HOST, REVIEWLENS_DB_PORT, REVIEWLENS_DB_USER,
    REVIEWLENS_DB_PASSWORD, REVIEWLENS_DB_NAME
Defaults match a stock XAMPP install (root, no password, port 3306).
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd
import pymysql

HERE = Path(__file__).resolve().parent
SCHEMA_FILE = HERE / "schema.sql"

DB_NAME = os.getenv("REVIEWLENS_DB_NAME", "reviewlens")
CONN = dict(
    host=os.getenv("REVIEWLENS_DB_HOST", "127.0.0.1"),
    port=int(os.getenv("REVIEWLENS_DB_PORT", "3306")),
    user=os.getenv("REVIEWLENS_DB_USER", "root"),
    password=os.getenv("REVIEWLENS_DB_PASSWORD", ""),
    charset="utf8mb4",
    autocommit=False,
)

# DB column -> column name expected by dashboard/app.py (same as the CSVs).
TABLES = {
    "reviews": {
        "uuid": "uuid", "store_id": "StoreId", "brand": "Brand",
        "branch": "Branch", "complete_store_name": "CompleteStoreName",
        "city": "City", "food_type": "FoodType", "review_date": "review_date",
        "text_raw": "text_raw", "text_clean": "text_clean", "text_key": "text_key",
        "word_count": "word_count", "is_short": "is_short", "rating": "rating",
        "sentiment": "sentiment", "rider_rating": "rider_rating",
        "rider_blamed": "rider_blamed", "branch_attributable": "branch_attributable",
        "branch_usable": "branch_usable",
    },
    "predictions": {
        "uuid": "uuid", "branch": "Branch", "city": "City",
        "review_date": "review_date", "rating": "rating", "sentiment": "sentiment",
        "text_raw": "text_raw", "text_clean": "text_clean",
        "word_count": "word_count", "is_short": "is_short",
        "rider_blamed": "rider_blamed", "branch_usable": "branch_usable",
        "predicted": "predicted", "correct": "correct",
    },
    "cv_results": {
        "rank": "rank", "config": "config", "vectorizer": "vectorizer",
        "ngram_range": "ngram_range", "model": "model", "note": "note",
        "macro_f1_mean": "macro_f1_mean", "macro_f1_std": "macro_f1_std",
        "macro_precision_mean": "macro_precision_mean",
        "macro_precision_std": "macro_precision_std",
        "macro_recall_mean": "macro_recall_mean", "macro_recall_std": "macro_recall_std",
        "accuracy_mean": "accuracy_mean", "accuracy_std": "accuracy_std",
        "f1_negative_mean": "f1_negative_mean", "f1_negative_std": "f1_negative_std",
        "f1_neutral_mean": "f1_neutral_mean", "f1_neutral_std": "f1_neutral_std",
        "f1_positive_mean": "f1_positive_mean", "f1_positive_std": "f1_positive_std",
        "fit_seconds": "fit_seconds", "in_proposed_grid": "in_proposed_grid",
        "is_best": "is_best",
    },
    "complaint_terms_chain": {
        "rank": "rank", "term": "term", "n_words": "n_words",
        "n_reviews": "n_reviews", "count": "count", "pct_reviews": "pct_reviews",
    },
    "complaint_terms_branch": {
        "branch": "Branch", "term": "term", "n_words": "n_words",
        "n_reviews": "n_reviews", "count": "count", "pct_reviews": "pct_reviews",
    },
    "complaint_themes_branch": {
        "branch": "Branch", "city": "City", "n_complaints": "n_complaints",
        "theme": "theme", "theme_label": "theme_label", "n_hits": "n_hits",
        "rate": "rate", "chain_rate": "chain_rate", "lift": "lift", "notable": "notable",
    },
    "branch_priorities": {
        "branch": "Branch", "city": "City", "n_complaints": "n_complaints",
        "share_of_chain_complaints": "share_of_chain_complaints",
        "top_issue_1": "top_issue_1", "top_issue_1_rate": "top_issue_1_rate",
        "top_issue_1_lift": "top_issue_1_lift",
        "top_issue_1_notable": "top_issue_1_notable",
        "top_issue_2": "top_issue_2", "top_issue_2_rate": "top_issue_2_rate",
        "top_issue_2_lift": "top_issue_2_lift",
        "top_issue_2_notable": "top_issue_2_notable",
    },
    "branch_summary": {
        "branch": "Branch", "n_reviews": "n_reviews", "n_negative": "n_negative",
        "n_neutral": "n_neutral", "n_positive": "n_positive",
        "mean_rating": "mean_rating", "pct_negative": "pct_negative", "usable": "usable",
    },
}

DATE_COLUMNS = {
    "reviews": ["review_date"],
    "predictions": ["review_date"],
}
BOOL_COLUMNS = {
    "reviews": ["is_short", "rider_blamed", "branch_attributable", "branch_usable"],
    "predictions": ["is_short", "rider_blamed", "branch_usable", "correct"],
    "cv_results": ["in_proposed_grid", "is_best"],
    "complaint_themes_branch": ["notable"],
    "branch_priorities": ["top_issue_1_notable", "top_issue_2_notable"],
    "branch_summary": ["usable"],
}


# ------------------------------------------------------------------ connection
def connect(use_database: bool = True):
    kw = dict(CONN)
    if use_database:
        kw["database"] = DB_NAME
    return pymysql.connect(**kw)


@contextmanager
def session(use_database: bool = True):
    """Connection that always commits/rolls back and closes on exit."""
    conn = connect(use_database)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def is_available() -> bool:
    try:
        with session(False) as c:
            with c.cursor() as cur:
                cur.execute("SELECT 1")
                return cur.fetchone() == (1,)
    except Exception:
        return False


def ensure_database() -> None:
    with session(False) as c:
        with c.cursor() as cur:
            cur.execute(
                f"CREATE DATABASE IF NOT EXISTS `{DB_NAME}` "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )


def ensure_schema() -> None:
    """Create the database and all tables. Safe to run repeatedly."""
    ensure_database()
    statements = [s.strip() for s in SCHEMA_FILE.read_text(encoding="utf-8").split(";")]
    with session() as c:
        with c.cursor() as cur:
            for stmt in statements:
                # Strip leading comment lines before deciding whether a
                # fragment is executable (the file documents each table).
                clean = "\n".join(
                    line for line in stmt.splitlines()
                    if not line.strip().startswith("--")
                ).strip()
                if clean:
                    cur.execute(clean)


# ------------------------------------------------------------------ publishing
def _prepare(table: str, frame: pd.DataFrame, mapping: dict) -> tuple[list[str], list[tuple]]:
    """Return DB-ready columns and rows: NaN -> None, datetimes -> naive UTC strings.

    Columns absent from an older output file are simply skipped (their DB value
    becomes NULL), so datasets produced by different pipeline revisions load.
    """
    pairs = [(col, csv) for col, csv in mapping.items() if csv in frame.columns]
    db_cols = [pair[0] for pair in pairs]
    csv_cols = [pair[1] for pair in pairs]
    out = frame[csv_cols].copy()

    for col in DATE_COLUMNS.get(table, []):
        csv_col = mapping[col]
        dates = pd.to_datetime(out[csv_col], utc=True, errors="coerce")
        out[csv_col] = dates.dt.strftime("%Y-%m-%d %H:%M:%S")
    for col in BOOL_COLUMNS.get(table, []):
        csv_col = mapping[col]
        out[csv_col] = out[csv_col].fillna(False).astype(bool)

    out = out.where(pd.notna(out), None)

    def clean(value):
        if isinstance(value, (list, tuple, dict)):
            return value
        try:
            return None if bool(pd.isna(value)) else value
        except (TypeError, ValueError):
            return value

    rows = [tuple(clean(v) for v in row)
            for row in out.itertuples(index=False, name=None)]
    return db_cols, rows


def publish(tables: dict[str, pd.DataFrame], source_name: str, notes: str = "") -> None:
    """Replace the published dataset atomically and log the change.

    `tables` must contain a DataFrame for every key in TABLES, with the CSV
    column names (i.e. exactly what read_csv produces on the pipeline outputs).
    """
    ensure_schema()
    conn = connect()
    try:
        with conn.cursor() as cur:
            for table, mapping in TABLES.items():
                frame = tables[table]
                db_cols, rows = _prepare(table, frame, mapping)
                cur.execute(f"DELETE FROM `{table}`")
                if rows:
                    placeholders = ", ".join(["%s"] * len(db_cols))
                    columns = ", ".join(f"`{c}`" for c in db_cols)
                    cur.executemany(
                        f"INSERT INTO `{table}` ({columns}) VALUES ({placeholders})", rows
                    )
            cur.execute(
                "UPDATE dataset_meta SET source_name=%s, uploaded_at=%s, "
                "n_reviews=%s, n_test=%s, status='ready', notes=%s WHERE id=1",
                (
                    source_name,
                    datetime.now(),
                    len(tables["reviews"]),
                    len(tables["predictions"]),
                    notes or None,
                ),
            )
            cur.execute(
                "INSERT INTO ingestion_log (source_name, finished_at, status, n_reviews, message) "
                "VALUES (%s, %s, %s, %s, %s)",
                (source_name, datetime.now(), "ready", len(tables["reviews"]), notes or None),
            )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ------------------------------------------------------------------ reading
def stamp() -> str:
    """Cheap cache key: changes whenever a new dataset is published."""
    try:
        with session() as c:
            with c.cursor() as cur:
                cur.execute("SELECT uploaded_at FROM dataset_meta WHERE id=1")
                row = cur.fetchone()
                return str(row[0]) if row and row[0] else "empty"
    except Exception:
        return "unavailable"


def published() -> bool:
    with session() as c:
        with c.cursor() as cur:
            cur.execute("SELECT status FROM dataset_meta WHERE id=1")
            row = cur.fetchone()
            return bool(row and row[0] == "ready")


def meta() -> dict | None:
    cols = ["id", "source_name", "uploaded_at", "n_reviews", "n_test", "status", "notes"]
    with session() as c:
        with c.cursor() as cur:
            cur.execute(
                "SELECT `id`, `source_name`, `uploaded_at`, `n_reviews`, `n_test`, "
                "`status`, `notes` FROM dataset_meta WHERE id=1"
            )
            row = cur.fetchone()
    if not row:
        return None
    return dict(zip(cols, row))


def query_df(sql: str, params: tuple = ()) -> pd.DataFrame:
    """Run a SELECT and return a DataFrame without relying on SQLAlchemy."""
    with session() as c:
        with c.cursor() as cur:
            cur.execute(sql, params)
            columns = [col[0] for col in cur.description]
            return pd.DataFrame(cur.fetchall(), columns=columns)


def history(limit: int = 10) -> pd.DataFrame:
    return query_df(
        "SELECT source_name, finished_at, status, n_reviews, message "
        "FROM ingestion_log ORDER BY finished_at DESC LIMIT %s",
        (limit,),
    )


def load_all() -> dict[str, pd.DataFrame] | None:
    """Load every table as DataFrames with the dashboard's expected columns.

    Returns None when nothing has been published yet.
    """
    if not published():
        return None
    data: dict[str, pd.DataFrame] = {}
    for table, mapping in TABLES.items():
        columns = ", ".join(f"`{col}`" for col in mapping)
        df = query_df(f"SELECT {columns} FROM `{table}`")
        df = df.rename(columns={db: csv for db, csv in mapping.items()})
        for col in BOOL_COLUMNS.get(table, []):
            df[col] = df[col].fillna(False).astype(bool)
        data[table] = df

    # The dashboard treats review_date as UTC and displays Manila time. It is
    # stored as naive UTC, so utc=True restores the correct timezone.
    reviews = data["reviews"]
    reviews["review_date"] = (
        pd.to_datetime(reviews["review_date"], utc=True)
        .dt.tz_convert("Asia/Manila")
        .dt.tz_localize(None)
    )
    reviews["month"] = reviews["review_date"].dt.to_period("M").dt.to_timestamp()
    return data
