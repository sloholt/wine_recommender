-- Unified wine database schema (fresh start).
-- Design: winery -> wine (the product) -> vintage (a specific year of that wine).
-- Prices, critic scores and source rankings can attach to a vintage or, when
-- vintage_id is NULL, to the wine as a whole (e.g. X-Wines aggregate ratings).

PRAGMA foreign_keys = ON;

-- ---------------------------------------------------------------- geography
CREATE TABLE countries (
    country_id INTEGER PRIMARY KEY,
    name       TEXT NOT NULL UNIQUE COLLATE NOCASE,
    iso_code   TEXT
);

CREATE TABLE regions (
    region_id        INTEGER PRIMARY KEY,
    country_id       INTEGER NOT NULL REFERENCES countries(country_id),
    parent_region_id INTEGER REFERENCES regions(region_id),
    name             TEXT NOT NULL COLLATE NOCASE,
    region_type      TEXT
);
-- COALESCE so top-level regions (NULL parent) are still unique per country.
CREATE UNIQUE INDEX ux_regions ON regions(country_id, COALESCE(parent_region_id, 0), name);

CREATE TABLE region_aliases (
    alias_id  INTEGER PRIMARY KEY,
    region_id INTEGER NOT NULL REFERENCES regions(region_id),
    alias     TEXT NOT NULL COLLATE NOCASE,
    UNIQUE (region_id, alias)
);

-- ------------------------------------------------------------------ wineries
CREATE TABLE wineries (
    winery_id INTEGER PRIMARY KEY,
    name      TEXT NOT NULL COLLATE NOCASE,
    region_id INTEGER REFERENCES regions(region_id),
    website   TEXT
);
CREATE UNIQUE INDEX ux_wineries ON wineries(name, COALESCE(region_id, 0));

-- --------------------------------------------------------------------- wines
-- One row per wine (product), independent of year.
CREATE TABLE wines (
    wine_id   INTEGER PRIMARY KEY,
    winery_id INTEGER REFERENCES wineries(winery_id),
    region_id INTEGER REFERENCES regions(region_id),
    name       TEXT NOT NULL COLLATE NOCASE,  -- wine name without winery / region / vintage
    full_title TEXT,                          -- original title as published, kept for display
    style      TEXT,      -- Sparkling / Dessert / Fortified (NULL = still table wine)
    color      TEXT,      -- Red / White / Rosé / Orange (independent of style)
    color_inferred INTEGER NOT NULL DEFAULT 0,  -- 1 = filled from the grapes, not stated by a source
    varietal  TEXT,      -- only when a single grape; otherwise see wine_grapes
    blend_type TEXT,     -- named blend style, e.g. 'Bordeaux Red Blend' (NULL if none stated)
    abv       REAL,
    closure   TEXT
);
-- Identity = winery + name. (Rows with no known winery are not deduplicated by
-- this index, because NULLs are distinct; the ingest code must handle that case.)
CREATE UNIQUE INDEX ux_wines ON wines(COALESCE(winery_id, 0), name);
CREATE INDEX ix_wines_region ON wines(region_id);
CREATE INDEX ix_wines_winery ON wines(winery_id);
CREATE INDEX ix_wines_color  ON wines(color);

-- One row per wine + year. vintage NULL = non-vintage (N.V.).
CREATE TABLE wine_vintages (
    vintage_id INTEGER PRIMARY KEY,
    wine_id    INTEGER NOT NULL REFERENCES wines(wine_id),
    vintage    INTEGER
);
CREATE UNIQUE INDEX ux_wine_vintages ON wine_vintages(wine_id, COALESCE(vintage, 0));
CREATE INDEX ix_wine_vintages_year ON wine_vintages(vintage);

-- ------------------------------------------------------ wine characteristics
-- Each grape name is stored once; wine_grapes links wines to grapes.
CREATE TABLE grapes (
    grape_id INTEGER PRIMARY KEY,
    name     TEXT NOT NULL UNIQUE COLLATE NOCASE
);

CREATE TABLE wine_grapes (
    wine_id          INTEGER NOT NULL REFERENCES wines(wine_id),
    grape_id         INTEGER NOT NULL REFERENCES grapes(grape_id),
    blend_percentage REAL,           -- NULL when the source gives no percentage
    PRIMARY KEY (wine_id, grape_id)
);
CREATE INDEX ix_wine_grapes_grape ON wine_grapes(grape_id);

CREATE TABLE wine_sensory (
    sensory_id INTEGER PRIMARY KEY,
    wine_id    INTEGER NOT NULL UNIQUE REFERENCES wines(wine_id),
    body       REAL,   -- ordinal 1 (very light) .. 5 (very full)
    acidity    REAL,   -- ordinal 1 (low) .. 3 (high)
    structure  REAL,
    finish     REAL,
    balance    REAL,
    tannin     REAL,
    sweetness  REAL
);

CREATE TABLE wine_aromas (
    aroma_id       INTEGER PRIMARY KEY,
    wine_id        INTEGER NOT NULL REFERENCES wines(wine_id),
    aroma_category TEXT,
    aroma_name     TEXT NOT NULL,
    intensity      REAL,  -- share (0-1) of the wine's reviews mentioning it; set by
                          -- ingestion/reparse_aromas.py. NULL = wine has no reviews
    UNIQUE (wine_id, aroma_name)
);

-- ------------------------------------------------------------ food pairings
-- Each food is stored once (e.g. 'Beef', 'Goat Cheese'), with a broad category
-- ('Meat', 'Cheese', ...) so a recommender can match "cheese" to every cheese.
CREATE TABLE foods (
    food_id  INTEGER PRIMARY KEY,
    name     TEXT NOT NULL UNIQUE COLLATE NOCASE,
    category TEXT
);

CREATE TABLE wine_pairings (
    wine_id INTEGER NOT NULL REFERENCES wines(wine_id),
    food_id INTEGER NOT NULL REFERENCES foods(food_id),
    source  TEXT,              -- where the pairing came from (first source kept)
    PRIMARY KEY (wine_id, food_id)
);
CREATE INDEX ix_wine_pairings_food ON wine_pairings(food_id);

-- --------------------------------------------------- ratings, prices, sources
CREATE TABLE wine_ratings (
    rating_id    INTEGER PRIMARY KEY,
    wine_id      INTEGER NOT NULL REFERENCES wines(wine_id),
    vintage_id   INTEGER REFERENCES wine_vintages(vintage_id),  -- NULL = all vintages
    score        REAL NOT NULL,
    scale        REAL NOT NULL,       -- 100 for critic points, 5 for X-Wines users
    rating_count INTEGER,             -- number of ratings behind an average
    reviewer     TEXT,
    source       TEXT,
    source_url   TEXT,
    score_pct    REAL GENERATED ALWAYS AS (score * 100.0 / scale) VIRTUAL,
    external_id  TEXT,                -- the review's id: same as wine_sources.external_id
    review_hash  TEXT                 -- fingerprint of the review text (ratings/store.py)
);
CREATE INDEX ix_wine_ratings_wine ON wine_ratings(wine_id);
-- One row per review. (A Vivino id covers several vintages, hence vintage_id.)
CREATE UNIQUE INDEX ux_wine_ratings_review
    ON wine_ratings(source, external_id, COALESCE(vintage_id, 0)) WHERE external_id IS NOT NULL;

-- Values a correction or newer snapshot replaced, and conflicts awaiting a person.
CREATE TABLE rating_history (
    history_id   INTEGER PRIMARY KEY,
    rating_id    INTEGER NOT NULL REFERENCES wine_ratings(rating_id),
    reason       TEXT NOT NULL CHECK (reason IN ('correction', 'snapshot', 'conflict')),
    score        REAL NOT NULL,
    scale        REAL NOT NULL,
    rating_count INTEGER,
    reviewer     TEXT,
    review_hash  TEXT,
    vintage      INTEGER,
    source_url   TEXT,
    review_text  TEXT,                -- a conflict's text (it is stored nowhere else)
    recorded_at  TEXT NOT NULL
);
CREATE INDEX ix_rating_history ON rating_history(rating_id);

-- One row per individual user rating (e.g. X-Wines). These feed collaborative
-- filtering; wine_ratings holds the per-wine average computed from them.
CREATE TABLE user_ratings (
    user_rating_id INTEGER PRIMARY KEY,
    source         TEXT NOT NULL,     -- e.g. 'X-Wines'
    user_id        TEXT NOT NULL,     -- the source's user id (not a local account)
    wine_id        INTEGER NOT NULL REFERENCES wines(wine_id),
    vintage_id     INTEGER REFERENCES wine_vintages(vintage_id),  -- NULL = year unknown
    score          REAL NOT NULL,
    scale          REAL NOT NULL,     -- 5 for X-Wines
    rated_at       TEXT,              -- ISO 8601
    external_id    TEXT               -- the source's rating id, for safe re-imports
);
CREATE UNIQUE INDEX ux_user_ratings ON user_ratings(source, external_id)
    WHERE external_id IS NOT NULL;
CREATE INDEX ix_user_ratings_wine ON user_ratings(wine_id);
CREATE INDEX ix_user_ratings_user ON user_ratings(source, user_id);

CREATE TABLE wine_prices (
    price_id    INTEGER PRIMARY KEY,
    wine_id     INTEGER NOT NULL REFERENCES wines(wine_id),
    vintage_id  INTEGER REFERENCES wine_vintages(vintage_id),
    price       REAL NOT NULL,
    currency    TEXT NOT NULL,
    retailer    TEXT,
    source_url  TEXT,
    observed_at TEXT,
    -- review / critic_average / catalog / unknown are HISTORICAL; only 'retail' (one
    -- shop, one date) can ever be shown as current. See pricing/rules.py.
    price_type  TEXT NOT NULL DEFAULT 'unknown'
                CHECK (price_type IN ('review', 'critic_average', 'catalog', 'unknown', 'retail')),
    source_name TEXT,      -- who published the price, e.g. 'Wine Enthusiast'
    bottle_ml   INTEGER    -- NULL = the source did not say
);
CREATE INDEX ix_wine_prices_wine ON wine_prices(wine_id);

-- Suspicious prices for review. Flags never change or remove a price.
CREATE TABLE price_flags (
    price_id   INTEGER NOT NULL REFERENCES wine_prices(price_id),
    rule       TEXT NOT NULL,
    severity   TEXT NOT NULL,
    detail     TEXT,
    status     TEXT NOT NULL DEFAULT 'open'
               CHECK (status IN ('open', 'dismissed', 'confirmed', 'cleared')),
    note       TEXT,
    first_seen TEXT NOT NULL,
    last_seen  TEXT NOT NULL,
    PRIMARY KEY (price_id, rule)
);

CREATE TABLE wine_sources (
    source_id            INTEGER PRIMARY KEY,
    wine_id              INTEGER NOT NULL REFERENCES wines(wine_id),
    vintage_id           INTEGER REFERENCES wine_vintages(vintage_id),
    source_name          TEXT NOT NULL,
    external_id          TEXT,         -- X-Wines WineID, or "<report>#<rank>" for lists
    source_url           TEXT,
    rank                 INTEGER,
    tasting_note         TEXT,
    tasting_note_truncated INTEGER NOT NULL DEFAULT 0
);
CREATE UNIQUE INDEX ux_wine_sources ON wine_sources(source_name, external_id)
    WHERE external_id IS NOT NULL;
CREATE INDEX ix_wine_sources_wine ON wine_sources(wine_id);