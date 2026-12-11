"""One-time (or repeatable) setup: create the ReviewLens database and publish
the current pipeline outputs into it.

    python dashboard/setup_database.py

Requires XAMPP's MySQL service to be running. Safe to re-run: it recreates the
schema if needed and replaces the published dataset with a fresh copy.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(HERE))

import config  # noqa: E402
import db  # noqa: E402


def read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing pipeline output: {path}")
    return pd.read_csv(path, encoding="utf-8-sig")


def collect_outputs(root: Path = config.OUTPUT_DIR) -> dict[str, pd.DataFrame]:
    return {
        "reviews": read(root / "02_dataset" / "jollibee_all.csv"),
        "predictions": read(root / "05_evaluation" / "predictions_test.csv"),
        "cv_results": read(root / "04_training" / "cv_results.csv"),
        "complaint_terms_chain": read(root / "06_complaints" / "complaint_terms_chain.csv"),
        "complaint_terms_branch": read(root / "06_complaints" / "complaint_terms_branch.csv"),
        "complaint_themes_branch": read(root / "06_complaints" / "complaint_themes_branch.csv"),
        "branch_priorities": read(root / "06_complaints" / "branch_priorities.csv"),
        "branch_summary": read(root / "02_dataset" / "jollibee_branch_summary.csv"),
    }


def main() -> None:
    if not db.is_available():
        raise SystemExit(
            "Cannot connect to MySQL. Start XAMPP's MySQL service first "
            "(XAMPP Control Panel -> MySQL -> Start), then retry."
        )
    print("Creating database and tables ...")
    db.ensure_schema()

    force = "--force" in sys.argv
    if db.published() and not force:
        print("A dataset is already published; leaving it untouched.")
        print("Use --force to replace it with the bundled output/ results.")
        print(db.meta())
        return

    print("Reading pipeline outputs ...")
    tables = collect_outputs()
    db.publish(tables, "bundled pipeline outputs", "Seeded from output/ by setup_database.py")
    print(f"Published {len(tables['reviews']):,} reviews to database `{db.DB_NAME}`.")
    print(db.meta())


if __name__ == "__main__":
    main()
