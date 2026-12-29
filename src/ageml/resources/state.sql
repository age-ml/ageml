CREATE TABLE run (state TEXT NOT NULL, reason TEXT NOT NULL, elapsed REAL NOT NULL);
INSERT INTO run VALUES ('running', '', 0);

CREATE TABLE records (
    role TEXT PRIMARY KEY,
    fingerprint TEXT NOT NULL,
    payload TEXT NOT NULL
);

CREATE TABLE objects (fingerprint TEXT PRIMARY KEY, payload TEXT NOT NULL);

-- Every attempt at an LLM request, in completion order.
CREATE TABLE exchanges (
    ordinal INTEGER PRIMARY KEY,
    fingerprint TEXT NOT NULL,
    payload TEXT NOT NULL
);

-- Every new proposal, in the order the search made them.
CREATE TABLE proposals (
    ordinal INTEGER PRIMARY KEY,
    fingerprint TEXT NOT NULL,
    payload TEXT NOT NULL
);

CREATE TABLE configurations (
    ordinal INTEGER PRIMARY KEY,
    fingerprint TEXT NOT NULL UNIQUE,
    payload TEXT NOT NULL
);

CREATE TABLE trials (
    ordinal INTEGER PRIMARY KEY,
    fingerprint TEXT NOT NULL UNIQUE,
    configuration TEXT NOT NULL REFERENCES configurations (fingerprint),
    payload TEXT NOT NULL
);

CREATE TABLE attempts (
    ordinal INTEGER PRIMARY KEY,
    attempt_id TEXT NOT NULL UNIQUE,
    trial TEXT NOT NULL,  -- a trial, or the selection whose winner is refitted
    fold INTEGER NOT NULL,
    state TEXT NOT NULL,
    started_at REAL NOT NULL,
    finished_at REAL,
    failure TEXT,
    result TEXT,
    run TEXT  -- the run that executed it, when a revision reuses it
);

-- One attempt at a time, and one accepted result forever.
CREATE UNIQUE INDEX accepted ON attempts (trial, fold) WHERE state IN ('running', 'succeeded');
