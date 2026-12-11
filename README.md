# ReviewLens — Customer Sentiment Command Center

A local, database-backed Streamlit system for exploring Jollibee Foodpanda reviews.
The dashboard reads **only from MySQL (XAMPP)**, and new raw datasets are published
through the **Data Manager** tab: upload a CSV → the analytics pipeline reruns in an
isolated workspace → the results replace the published dataset → the dashboard
refreshes.

This file sits at the top of the shared **Elective4** folder. The application lives
in `Elective4---Sentiment-Analysis\`; all commands below assume you have entered
that project folder first.

Built for **branch managers, operations staff, QA staff and chain owners**.
The system is intended for **local use only** — there is no login or access control,
so do not expose the Streamlit port to the internet.

`app_legacy.py` (the old CSV-driven dashboard) and `app_before_visual_refresh.py`
(a snapshot before the unified palette) are kept for reference only.

---

## 1. What you need

| Requirement | Notes |
|---|---|
| Windows + **XAMPP** | MySQL/MariaDB for the database; Apache only if you want phpMyAdmin |
| **Python 3.10+** | Tested on 3.13 / 3.14. The bundled `.venv` is machine-specific — create your own on a new PC |
| The whole project folder | Include `data/raw/` and `output/` — they are used to seed the database |

No internet is needed once the folder is complete. If `data/raw/` is missing, the
pipeline falls back to `kagglehub`, which does need internet and Kaggle access.

---

## 2. First-time setup on a new computer

Run these once, from the project folder (the folder containing `requirements.txt`):

```powershell
# 0. From this Elective4 folder, enter the project
cd Elective4---Sentiment-Analysis

# 1. Create a private environment
py -3 -m venv .venv

# 2. Install the dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Start XAMPP's MySQL service (XAMPP Control Panel -> MySQL -> Start).
#    Start Apache too if you want phpMyAdmin at http://localhost/phpmyadmin

# 4. Create the database and publish the bundled dataset
.\.venv\Scripts\python.exe dashboard\setup_database.py

# 5. Start the dashboard
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

Open **http://localhost:8501**.

**Important when sharing the folder:** do not copy `.venv`, `__pycache__`, or the
XAMPP MySQL `data` directory. Each person creates their own environment and database;
`setup_database.py` builds the tables from
`Elective4---Sentiment-Analysis\dashboard\schema.sql`.

---

## 3. Quick start (already installed)

From the top-level Elective4 folder, double-click
`Elective4---Sentiment-Analysis\dashboard\START_SYSTEM.bat`. It:

1. Uses the project's `.venv` if present, otherwise the system `python`.
2. Starts XAMPP MySQL if it is not already listening on port 3306.
3. Creates `reviewlens` tables if needed and seeds the bundled dataset **only when
   nothing is published** (an uploaded dataset is never overwritten on restart).
4. Starts Streamlit at **http://localhost:8501**.

Close the black console window to stop the dashboard.

If XAMPP is not installed at `C:\xampp`, set `XAMPP_HOME` to its install folder first:

```powershell
$env:XAMPP_HOME = "D:\xampp"
.\Elective4---Sentiment-Analysis\dashboard\START_SYSTEM.bat
```

If MySQL is already running from the XAMPP Control Panel, the launcher skips starting it.

---

## 4. Database in XAMPP / phpMyAdmin

- **Database:** `reviewlens` (created automatically)
- **Host:** `127.0.0.1`, **port:** `3306`
- **User:** `root`, **password:** blank — XAMPP's default
- phpMyAdmin: **http://localhost/phpmyadmin**

If your XAMPP uses different credentials, set these environment variables before
running any of the commands above:

```
REVIEWLENS_DB_HOST      (default 127.0.0.1)
REVIEWLENS_DB_PORT      (default 3306)
REVIEWLENS_DB_USER      (default root)
REVIEWLENS_DB_PASSWORD  (default empty)
REVIEWLENS_DB_NAME      (default reviewlens)
```

| Table | Purpose |
|---|---|
| `reviews` | Every processed review — drives Overview, Branch Explorer, Review Explorer |
| `predictions` | Held-out test predictions — drives Review Explorer QA mode and Quality & Model |
| `cv_results` | All 29 trained configurations and their cross-validation scores |
| `complaint_terms_chain` / `complaint_terms_branch` | Most-mentioned complaint terms |
| `complaint_themes_branch` | Complaint themes per branch, with rate vs chain average |
| `branch_priorities` | Ranked issues per branch |
| `branch_summary` | Review counts and negative share per branch |
| `dataset_meta` | The currently published dataset (source, timestamp, row counts) |
| `ingestion_log` | Append-only history of every publish |

`setup_database.py` creates all of these from `schema.sql`. You can also import
`schema.sql` manually: phpMyAdmin → select `reviewlens` → **Import** → choose
`Elective4---Sentiment-Analysis\dashboard\schema.sql`.

**Editing data in phpMyAdmin:** changes appear in the dashboard on the next refresh,
because the app reads MySQL on every run. `dataset_meta.uploaded_at` is the cache key;
update it to force a refresh without restarting.

---

## 5. Using the dashboard

Sidebar filters apply across Overview, Branch Explorer, Complaints and Review Explorer:

- **Branch** (multi-select) and dependent **City**
- **Date range** — min/max come from the published dataset, so they change automatically
  when a new dataset is uploaded. If you had an old selection, click **Reset all filters**.
- **Sentiment label** and **Star rating**
- **Hide branches with fewer than 30 reviews**
- **Reset all filters**

Tabs and their main audience:

1. **Overview** (owners) — KPI cards, sentiment donut, monthly trend, rating
   distribution, multi-colour word cloud, top complaint terms, volume-coloured
   treemap, chain-at-a-glance metrics, exportable best/worst branch tables.
2. **Branch Explorer** (managers / operations) — branch scorecard, branch × issue
   heatmap, negative share vs chain average, single-branch deep dive with vs-chain
   deltas, recent negative reviews and per-branch CSV exports.
3. **Complaints** (operations) — theme mix, monthly complaint trend, priority matrix
   and branch priority table.
4. **Review Explorer** (QA) — search, with modes for *all reviews*, *label
   disagreements*, *rider-related* and *short reviews*; label vs model columns; CSV export.
5. **Quality & Model** (QA / analysts) — data-completeness checks, label/model
   agreement, confusion matrix, per-class scores, disagreement export by branch,
   CV leaderboard and selected model. The weak Neutral class is reported honestly.
6. **Data Manager** (admin) — publish status, new-dataset upload, restore, history.

---

## 6. Publishing a new dataset

In **Data Manager**:

1. Upload a raw Foodpanda-style reviews CSV. Required columns:
   `StoreId`, `uuid`, `createdAt`, `text`, `overall` (optional: `rider`,
   `updatedAt`, `likeCount`). A preview is shown before processing.
2. Click **Process & publish to dashboard**.
3. Wait about 1–3 minutes. The pipeline re-filters Jollibee reviews, rebuilds labels,
   retrains/selects the sentiment model, recomputes complaint themes and publishes
   every table to MySQL in one transaction.
4. The dashboard reruns with the new dataset; source name and timestamp appear in
   the sidebar and in the history table.

The original `data/raw/` and `output/` folders are **never modified** — processing
happens in a temporary workspace under `%TEMP%\reviewlens_ingest`.

To return to the bundled results, use **Restore bundled dataset** in Data Manager.

---

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `python` not recognised | Install Python 3.10+, tick "Add Python to PATH", then create `.venv` as in §2 |
| Module not found (`streamlit`, `pymysql`, etc.) | Re-run `python -m pip install -r requirements.txt` inside the `.venv` you created |
| "No dataset has been published yet" | Start XAMPP MySQL, then run `python dashboard/setup_database.py` from the project folder |
| Connection refused / unknown database | MySQL not running, or credentials differ from XAMPP defaults (see §4) |
| Launcher cannot find XAMPP | Set `XAMPP_HOME`, or start MySQL from the XAMPP Control Panel |
| Upload rejected as "not a raw Foodpanda reviews CSV" | Upload the raw export with the columns in §6, not a processed CSV |
| Old numbers after editing MySQL | Click **Rerun** in Streamlit; cached data is keyed on `dataset_meta.uploaded_at` |
| Date picker shows a stale range | Click **Reset all filters** to pick up the new dataset's dates |
| Port 8501 in use | Run with `--server.port 8502` |

---

## 8. File map

All paths below are relative to `Elective4---Sentiment-Analysis\` unless noted.

| File | Role |
|---|---|
| `app.py` | Streamlit application (6 tabs) |
| `app_before_visual_refresh.py` | Snapshot before the palette / audience changes |
| `app_legacy.py` | Previous CSV-driven dashboard, kept as reference |
| `db.py` | MySQL connection, schema creation, publishing and loading |
| `schema.sql` | Table definitions, importable from phpMyAdmin |
| `setup_database.py` | Creates the database and seeds it from `output/` (use `--force` to replace) |
| `ingest.py` | Upload validation, isolated pipeline run, publish/restore |
| `START_SYSTEM.bat` | Portable launcher (uses `.venv` or system Python; `XAMPP_HOME` override) |
| `../sentiment_pipeline.py` | The existing analytics pipeline, reused unchanged |
| `../requirements.txt` | Dependencies for the pipeline and dashboard |
