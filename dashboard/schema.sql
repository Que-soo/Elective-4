-- ReviewLens database schema (XAMPP / MariaDB 10.4+).
-- Import this in phpMyAdmin, or run dashboard/setup_database.py which does it for you.
-- All tables are InnoDB + utf8mb4 so Tagalog text (ñ, é, etc.) survives intact.

CREATE TABLE IF NOT EXISTS reviews (
    uuid                 VARCHAR(64)  NOT NULL PRIMARY KEY,
    store_id             VARCHAR(32)  NULL,
    brand                VARCHAR(64)  NULL,
    branch               VARCHAR(255) NOT NULL,
    complete_store_name  VARCHAR(255) NULL,
    city                 VARCHAR(255) NULL,
    food_type            VARCHAR(128) NULL,
    review_date          DATETIME     NOT NULL,
    text_raw             TEXT         NULL,
    text_clean           TEXT         NULL,
    text_key             TEXT         NULL,
    word_count           INT          NULL,
    is_short             TINYINT(1)   NULL,
    rating               TINYINT      NULL,
    sentiment            VARCHAR(16)  NULL,
    rider_rating         DOUBLE       NULL,
    rider_blamed         TINYINT(1)   NULL,
    branch_attributable  TINYINT(1)   NULL,
    branch_usable        TINYINT(1)   NULL,
    KEY idx_reviews_branch_date (branch, review_date),
    KEY idx_reviews_sentiment (sentiment)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS predictions (
    uuid          VARCHAR(64)  NOT NULL PRIMARY KEY,
    branch        VARCHAR(255) NULL,
    city          VARCHAR(255) NULL,
    review_date   DATETIME     NULL,
    rating        TINYINT      NULL,
    sentiment     VARCHAR(16)  NULL,
    text_raw      TEXT         NULL,
    text_clean    TEXT         NULL,
    word_count    INT          NULL,
    is_short      TINYINT(1)   NULL,
    rider_blamed  TINYINT(1)   NULL,
    branch_usable TINYINT(1)   NULL,
    predicted     VARCHAR(16)  NULL,
    correct       TINYINT(1)   NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS cv_results (
    rank                 INT          NOT NULL,
    config               VARCHAR(200) NULL,
    vectorizer           VARCHAR(64)  NULL,
    ngram_range          VARCHAR(20)  NULL,
    model                VARCHAR(64)  NULL,
    note                 TEXT         NULL,
    macro_f1_mean        DOUBLE       NULL,
    macro_f1_std         DOUBLE       NULL,
    macro_precision_mean DOUBLE       NULL,
    macro_precision_std  DOUBLE       NULL,
    macro_recall_mean    DOUBLE       NULL,
    macro_recall_std     DOUBLE       NULL,
    accuracy_mean        DOUBLE       NULL,
    accuracy_std         DOUBLE       NULL,
    f1_negative_mean     DOUBLE       NULL,
    f1_negative_std      DOUBLE       NULL,
    f1_neutral_mean      DOUBLE       NULL,
    f1_neutral_std       DOUBLE       NULL,
    f1_positive_mean     DOUBLE       NULL,
    f1_positive_std      DOUBLE       NULL,
    fit_seconds          DOUBLE       NULL,
    in_proposed_grid     TINYINT(1)   NULL,
    is_best              TINYINT(1)   NULL,
    PRIMARY KEY (rank)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS complaint_terms_chain (
    rank        INT          NOT NULL PRIMARY KEY,
    term        VARCHAR(255) NULL,
    n_words     INT          NULL,
    n_reviews   INT          NULL,
    count       INT          NULL,
    pct_reviews DOUBLE       NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS complaint_terms_branch (
    branch      VARCHAR(255) NOT NULL,
    term        VARCHAR(255) NULL,
    n_words     INT          NULL,
    n_reviews   INT          NULL,
    count       INT          NULL,
    pct_reviews DOUBLE       NULL,
    KEY idx_terms_branch (branch)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS complaint_themes_branch (
    branch       VARCHAR(255) NOT NULL,
    city         VARCHAR(255) NULL,
    n_complaints INT          NULL,
    theme        VARCHAR(64)  NULL,
    theme_label  VARCHAR(64)  NULL,
    n_hits       INT          NULL,
    rate         DOUBLE       NULL,
    chain_rate   DOUBLE       NULL,
    lift         DOUBLE       NULL,
    notable      TINYINT(1)   NULL,
    KEY idx_themes_branch (branch)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS branch_priorities (
    branch                    VARCHAR(255) NOT NULL PRIMARY KEY,
    city                      VARCHAR(255) NULL,
    n_complaints              INT          NULL,
    share_of_chain_complaints DOUBLE       NULL,
    top_issue_1               VARCHAR(64)  NULL,
    top_issue_1_rate          DOUBLE       NULL,
    top_issue_1_lift          DOUBLE       NULL,
    top_issue_1_notable       TINYINT(1)   NULL,
    top_issue_2               VARCHAR(64)  NULL,
    top_issue_2_rate          DOUBLE       NULL,
    top_issue_2_lift          DOUBLE       NULL,
    top_issue_2_notable       TINYINT(1)   NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS branch_summary (
    branch       VARCHAR(255) NOT NULL PRIMARY KEY,
    n_reviews    INT          NULL,
    n_negative   INT          NULL,
    n_neutral    INT          NULL,
    n_positive   INT          NULL,
    mean_rating  DOUBLE       NULL,
    pct_negative DOUBLE       NULL,
    usable       TINYINT(1)   NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Additive migration for databases created by an earlier version of this file.
ALTER TABLE branch_summary ADD COLUMN IF NOT EXISTS n_neutral INT NULL;
ALTER TABLE branch_summary ADD COLUMN IF NOT EXISTS n_positive INT NULL;
ALTER TABLE branch_summary ADD COLUMN IF NOT EXISTS mean_rating DOUBLE NULL;

-- One row describes the dataset currently published to the dashboard.
CREATE TABLE IF NOT EXISTS dataset_meta (
    id           TINYINT      NOT NULL PRIMARY KEY,
    source_name  VARCHAR(255) NULL,
    uploaded_at  DATETIME     NULL,
    n_reviews    INT          NULL,
    n_test       INT          NULL,
    status       VARCHAR(20)  NULL,
    notes        TEXT         NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Append-only audit trail of every publish (upload or restore).
CREATE TABLE IF NOT EXISTS ingestion_log (
    id           INT AUTO_INCREMENT PRIMARY KEY,
    source_name  VARCHAR(255) NULL,
    finished_at  DATETIME     NULL,
    status       VARCHAR(20)  NULL,
    n_reviews    INT          NULL,
    message      TEXT         NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

INSERT INTO dataset_meta (id, source_name, uploaded_at, status)
VALUES (1, 'not published', NULL, 'empty')
ON DUPLICATE KEY UPDATE id = id;
