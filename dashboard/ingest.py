"""Raw-CSV ingestion for ReviewLens.

Given a Foodpanda-style reviews CSV, run the existing analytics pipeline in an
isolated temporary workspace and publish the results to MySQL. The canonical
`data/raw/` and `output/` folders are never touched.
"""
from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
WORK_ROOT = Path(tempfile.gettempdir()) / "reviewlens_ingest"
PIPELINE = PROJECT / "sentiment_pipeline.py"

RAW_REVIEWS = "ph_reviews_2025.csv"
RAW_RESTOS = "ph_restos_2025.csv"
RAW_LEGACY = "restos.csv"
LEXICONS = ("positive_words_tl.txt", "negative_words_tl.txt")

REQUIRED_COLUMNS = ("StoreId", "uuid", "createdAt", "text", "overall")
NICE_COLUMNS = ("rider", "updatedAt", "likeCount")


class IngestError(Exception):
    pass


def read_upload(data: bytes) -> pd.DataFrame:
    """Read an uploaded CSV, tolerating BOM and byte-order-mark variants."""
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(data), encoding=encoding, low_memory=False)
        except UnicodeDecodeError:
            continue
    raise IngestError("Could not decode the CSV. Save it as UTF-8 and try again.")


def validate(frame: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise IngestError(
            "This does not look like a raw Foodpanda reviews CSV. "
            f"Missing column(s): {', '.join(missing)}. "
            f"Expected at least: {', '.join(REQUIRED_COLUMNS)}."
        )
    if frame.empty:
        raise IngestError("The uploaded CSV has no rows.")
    if frame["overall"].isna().all():
        raise IngestError("The 'overall' (star rating) column is empty in every row.")


def build_workspace(frame: pd.DataFrame) -> Path:
    """Stage a minimal, self-contained copy of the pipeline in a temp folder."""
    root = WORK_ROOT / uuid.uuid4().hex
    (root / "data" / "raw").mkdir(parents=True)
    (root / "81_lang_lexicon" / "sentiment-lexicons").mkdir(parents=True)

    shutil.copy2(PIPELINE, root / PIPELINE.name)
    for filename in (RAW_RESTOS, RAW_LEGACY):
        src = PROJECT / "data" / "raw" / filename
        if not src.exists():
            raise IngestError(f"Missing reference file: {src}")
        shutil.copy2(src, root / "data" / "raw" / filename)
    lex_dir = PROJECT / "81_lang_lexicon" / "sentiment-lexicons"
    for filename in LEXICONS:
        shutil.copy2(lex_dir / filename, root / "81_lang_lexicon" / "sentiment-lexicons" / filename)

    # Keep only columns the pipeline uses plus a few useful extras; write plain
    # UTF-8 so the pipeline's default pd.read_csv reads them correctly.
    keep = [c for c in list(REQUIRED_COLUMNS) + list(NICE_COLUMNS) if c in frame.columns]
    frame[keep].to_csv(root / "data" / "raw" / RAW_REVIEWS, index=False, encoding="utf-8")
    return root


def run_pipeline(workspace: Path, progress=None) -> str:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    if progress:
        progress("Training the sentiment model and extracting complaint themes ...", 55)
    result = subprocess.run(
        [sys.executable, PIPELINE.name],
        cwd=workspace,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=1800,
    )
    if result.returncode != 0:
        tail = "\n".join(result.stderr.strip().splitlines()[-25:])
        raise IngestError(f"The analytics pipeline failed:\n{tail}")
    return "\n".join(result.stdout.splitlines())


def ingest(data: bytes, source_name: str, progress=None, keep_workspace: bool = False) -> dict:
    """Validate, process, and publish a new raw dataset. Returns a summary."""
    import db
    from setup_database import collect_outputs

    if progress:
        progress("Reading and validating the uploaded CSV ...", 10)
    frame = read_upload(data)
    validate(frame)
    raw_rows = len(frame)

    if progress:
        progress("Staging an isolated workspace ...", 25)
    workspace = build_workspace(frame)
    try:
        log = run_pipeline(workspace, progress)
        if progress:
            progress("Publishing results to MySQL ...", 88)
        tables = collect_outputs(workspace / "output")
        db.publish(tables, source_name, f"Uploaded raw CSV with {raw_rows:,} rows")
        reviews = tables["reviews"]
        return {
            "source_name": source_name,
            "raw_rows": raw_rows,
            "reviews": len(reviews),
            "test_rows": len(tables["predictions"]),
            "branches": int(reviews["Branch"].nunique()),
            "date_from": str(reviews["review_date"].min()),
            "date_to": str(reviews["review_date"].max()),
            "log": log,
            "workspace": str(workspace) if keep_workspace else None,
        }
    finally:
        if not keep_workspace:
            shutil.rmtree(workspace, ignore_errors=True)


def restore_bundled(progress=None) -> dict:
    """Re-publish the canonical output/ folder (undo an uploaded dataset)."""
    import db
    from setup_database import collect_outputs

    if progress:
        progress("Reading the bundled pipeline outputs ...", 40)
    tables = collect_outputs(PROJECT / "output")
    if progress:
        progress("Publishing to MySQL ...", 80)
    db.publish(tables, "bundled pipeline outputs", "Restored from output/ by user")
    return {"reviews": len(tables["reviews"]), "source_name": "bundled pipeline outputs"}
