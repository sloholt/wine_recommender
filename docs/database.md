# Database ER diagram

`data/wines.db` is a SQLite database with 17 tables. `wines` is the center: one row per wine, independent of year. Everything else says where a wine comes from, what it tastes like, or how it is rated and priced.

```mermaid
erDiagram
    countries ||--o{ regions : contains
    regions |o--o{ regions : "parent of"
    regions ||--o{ region_aliases : "also called"
    regions |o--o{ wineries : locates
    regions |o--o{ wines : "origin of"
    wineries |o--o{ wines : makes

    wines ||--o{ wine_vintages : "has years"
    wines ||--o{ wine_grapes : "made from"
    grapes ||--o{ wine_grapes : "used in"
    wines ||--o| wine_sensory : "structure"
    wines ||--o{ wine_aromas : "tastes of"
    wines ||--o{ wine_pairings : "goes with"
    foods ||--o{ wine_pairings : "paired in"

    wines ||--o{ wine_sources : "documented by"
    wines ||--o{ wine_ratings : "rated in"
    wines ||--o{ user_ratings : "rated by users"
    wines ||--o{ wine_prices : "priced in"
    wine_prices ||--o{ price_flags : "flagged by"

    wine_vintages |o--o{ wine_sources : "year of"
    wine_vintages |o--o{ wine_ratings : "year of"
    wine_vintages |o--o{ user_ratings : "year of"
    wine_vintages |o--o{ wine_prices : "year of"

    countries {
        INTEGER country_id PK
        TEXT name UK
        TEXT iso_code
    }
    regions {
        INTEGER region_id PK
        INTEGER country_id FK
        INTEGER parent_region_id FK "nullable"
        TEXT name
        TEXT region_type
    }
    region_aliases {
        INTEGER alias_id PK
        INTEGER region_id FK
        TEXT alias
    }
    wineries {
        INTEGER winery_id PK
        TEXT name
        INTEGER region_id FK "nullable"
        TEXT website
    }
    wines {
        INTEGER wine_id PK
        INTEGER winery_id FK "nullable"
        INTEGER region_id FK "nullable"
        TEXT name "without winery, region or year"
        TEXT full_title "as published"
        TEXT style "NULL = still"
        TEXT color
        INTEGER color_inferred "1 = filled from grapes"
        TEXT varietal "single grape only"
        TEXT blend_type
        REAL abv
        TEXT closure
    }
    wine_vintages {
        INTEGER vintage_id PK
        INTEGER wine_id FK
        INTEGER vintage "nullable"
    }
    grapes {
        INTEGER grape_id PK
        TEXT name UK
    }
    wine_grapes {
        INTEGER wine_id PK, FK
        INTEGER grape_id PK, FK
        REAL blend_percentage
    }
    wine_sensory {
        INTEGER sensory_id PK
        INTEGER wine_id FK, UK
        REAL body
        REAL acidity
        REAL structure
        REAL finish
        REAL balance
        REAL tannin
        REAL sweetness
    }
    wine_aromas {
        INTEGER aroma_id PK
        INTEGER wine_id FK
        TEXT aroma_category
        TEXT aroma_name "unique per wine"
        REAL intensity "share of reviews, 0 to 1"
    }
    foods {
        INTEGER food_id PK
        TEXT name UK
        TEXT category
    }
    wine_pairings {
        INTEGER wine_id PK, FK
        INTEGER food_id PK, FK
        TEXT source
    }
    wine_sources {
        INTEGER source_id PK
        INTEGER wine_id FK
        INTEGER vintage_id FK "nullable"
        TEXT source_name
        TEXT external_id "unique per source"
        TEXT source_url
        INTEGER rank
        TEXT tasting_note
        INTEGER tasting_note_truncated
    }
    wine_ratings {
        INTEGER rating_id PK
        INTEGER wine_id FK
        INTEGER vintage_id FK "NULL = all years"
        REAL score
        REAL scale "100 critics, 5 users"
        INTEGER rating_count
        TEXT reviewer
        TEXT source
        TEXT source_url
        REAL score_pct "computed"
    }
    user_ratings {
        INTEGER user_rating_id PK
        TEXT source
        TEXT user_id "id at the source, no FK"
        INTEGER wine_id FK
        INTEGER vintage_id FK "nullable"
        REAL score
        REAL scale
        TEXT rated_at
        TEXT external_id "unique per source"
    }
    wine_prices {
        INTEGER price_id PK
        INTEGER wine_id FK
        INTEGER vintage_id FK "nullable"
        REAL price
        TEXT currency
        TEXT retailer
        TEXT source_url
        TEXT observed_at
        TEXT price_type "only retail can be current"
        TEXT source_name
        INTEGER bottle_ml
    }
    price_flags {
        INTEGER price_id PK, FK
        TEXT rule PK
        TEXT severity
        TEXT detail
        TEXT status
        TEXT note
        TEXT first_seen
        TEXT last_seen
    }
```

**Reading the lines:** `||` exactly one, `|o` zero or one, `o{` zero or more. PK = primary key, FK = foreign key, UK = unique.

## What each table holds

Row counts as of 2026-11-30.

| Group | Table | Rows | One row is |
|---|---|---:|---|
| Place | `countries` | 65 | a country |
| | `regions` | 2,987 | a region in a country (parent links exist but are not filled in) |
| | `region_aliases` | 0 | another name for a region (not used yet) |
| | `wineries` | 73,369 | a producer |
| Wine | `wines` | 193,327 | a wine, independent of year |
| | `wine_vintages` | 2,269,523 | one year of a wine |
| | `grapes` | 1,049 | a grape variety |
| | `wine_grapes` | 248,802 | one grape in one wine |
| Taste | `wine_sensory` | 161,192 | a wine's body, acidity, tannin and so on |
| | `wine_aromas` | 413,740 | one aroma of one wine |
| | `foods` | 66 | a food |
| | `wine_pairings` | 426,730 | one food that goes with one wine |
| Evidence | `wine_sources` | 254,242 | one source's entry for a wine, with its tasting note if any |
| | `wine_ratings` | 231,589 | a critic score or an average user score |
| | `user_ratings` | 21,012,176 | one person's rating |
| | `wine_prices` | 124,209 | one recorded price |
| | `price_flags` | 1,077 | a warning about a price (never changes it) |

## Schema file and live database

The diagram shows the live database. `backend/src/wine_recommender/database/schema.sql`, used for new databases, also has a `rating_history` table (linked to `wine_ratings`) and two extra columns, `wine_ratings.external_id` and `wine_ratings.review_hash`. Those have not been applied to the live database.
