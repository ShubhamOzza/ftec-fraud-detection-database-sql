-- Fraud detection database. SQLite dialect; the types map directly to SQL Server or MySQL.
-- The eight components the brief lists, plus the alert and disposition tables the fraud workflow writes to.
PRAGMA foreign_keys = ON;

CREATE TABLE card_issuer (
    issuer_id      INTEGER PRIMARY KEY,
    name           TEXT NOT NULL,
    country        TEXT
);

CREATE TABLE cardholder (
    cardholder_id  INTEGER PRIMARY KEY,
    full_name      TEXT NOT NULL,
    email          TEXT UNIQUE,
    risk_profile   TEXT CHECK (risk_profile IN ('low', 'medium', 'high'))
);

CREATE TABLE card (
    card_id        INTEGER PRIMARY KEY,
    cardholder_id  INTEGER NOT NULL REFERENCES cardholder(cardholder_id),
    issuer_id      INTEGER NOT NULL REFERENCES card_issuer(issuer_id),
    card_hash      TEXT NOT NULL UNIQUE,          -- never the card number itself (PCI DSS)
    expiry         TEXT,
    credit_limit   REAL
);

CREATE TABLE merchant_category (
    mcc            TEXT PRIMARY KEY,              -- ISO 18245 merchant category code
    description    TEXT NOT NULL
);

CREATE TABLE merchant (
    merchant_id    INTEGER PRIMARY KEY,
    name           TEXT NOT NULL,
    mcc            TEXT REFERENCES merchant_category(mcc),
    country        TEXT
);

-- The fact table. The ULB data give time, amount, 28 PCA components and the fraud label; card and merchant are
-- unknown for every row, so those keys are NULL.
CREATE TABLE txn (
    txn_id         INTEGER PRIMARY KEY,
    card_id        INTEGER REFERENCES card(card_id),
    merchant_id    INTEGER REFERENCES merchant(merchant_id),
    time_s         REAL NOT NULL,                 -- seconds since the first transaction in the data
    amount         REAL NOT NULL CHECK (amount >= 0),
    V1 REAL, V2 REAL, V3 REAL, V4 REAL, V5 REAL, V6 REAL, V7 REAL, V8 REAL, V9 REAL, V10 REAL,
    V11 REAL, V12 REAL, V13 REAL, V14 REAL, V15 REAL, V16 REAL, V17 REAL, V18 REAL, V19 REAL, V20 REAL,
    V21 REAL, V22 REAL, V23 REAL, V24 REAL, V25 REAL, V26 REAL, V27 REAL, V28 REAL,
    is_fraud       INTEGER NOT NULL CHECK (is_fraud IN (0, 1)),   -- confirmed label, known after investigation
    split          TEXT NOT NULL CHECK (split IN ('train', 'validation', 'test'))
);
CREATE INDEX txn_time ON txn(time_s);
CREATE INDEX txn_split ON txn(split);

CREATE TABLE fraud_rule (
    rule_id        TEXT PRIMARY KEY,
    description    TEXT NOT NULL,
    sql_condition  TEXT NOT NULL,                 -- the WHERE clause the rule runs
    set_on         TEXT NOT NULL                  -- which rows the threshold was learned from
);

CREATE TABLE fraud_alert (
    alert_id       INTEGER PRIMARY KEY,
    txn_id         INTEGER NOT NULL REFERENCES txn(txn_id),
    source         TEXT NOT NULL,                 -- a rule_id or a model name
    score          REAL,
    created_at     TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (txn_id, source)
);

CREATE TABLE app_role (
    role_name      TEXT PRIMARY KEY,
    can_read_txn   INTEGER NOT NULL,
    can_resolve    INTEGER NOT NULL,
    can_edit_rules INTEGER NOT NULL
);

CREATE TABLE app_user (
    user_id        INTEGER PRIMARY KEY,
    username       TEXT NOT NULL UNIQUE,
    role_name      TEXT NOT NULL REFERENCES app_role(role_name)
);

CREATE TABLE disposition (
    alert_id       INTEGER PRIMARY KEY REFERENCES fraud_alert(alert_id),
    decided_by     INTEGER REFERENCES app_user(user_id),
    outcome        TEXT NOT NULL CHECK (outcome IN ('confirmed_fraud', 'false_positive', 'open')),
    decided_at     TEXT
);

CREATE TABLE compliance_report (
    report_id      INTEGER PRIMARY KEY,
    period_start   REAL NOT NULL,
    period_end     REAL NOT NULL,
    n_txn          INTEGER NOT NULL,
    n_alerts       INTEGER NOT NULL,
    n_confirmed    INTEGER NOT NULL,
    fraud_amount   REAL NOT NULL,
    created_at     TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Roles are definitions, not people, so they are loaded; users are not.
INSERT INTO app_role VALUES ('analyst', 1, 1, 0), ('rule_admin', 1, 0, 1), ('auditor', 1, 0, 0);
