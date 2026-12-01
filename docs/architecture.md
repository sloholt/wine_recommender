# Project diagram

Scan or type a wine, and get similar wines with reasons. Part 1 of the diagram is done ahead of time; part 2 runs each time someone asks. The tables are in [database.md](database.md).

```mermaid
flowchart TB
    subgraph BUILD["1. Build the data (ahead of time)"]
        SRC["Wine sources<br/>Wine Enthusiast, X-Wines, Vivino,<br/>Wine Information, James Suckling"]
        ING["Import and clean<br/>ingestion/: parse, normalize, match, dedupe"]
        DB[("SQLite database<br/>data/wines.db<br/>193,327 wines")]
        JOB["Build flavor profiles<br/>jobs/review_analytics.py"]
        PROF[("Flavor profiles<br/>artifacts/flavor_profiles/")]
        SRC --> ING --> DB --> JOB --> PROF
    end

    subgraph RUN["2. Answer a request (live)"]
        USER(["User: label photo or wine name"])
        UI["Gradio app<br/>demo/gradio_app.py, demo/ui/"]
        MODE{"Claude<br/>available?"}
        AGENT["Live mode: Claude agent<br/>agent/agent.py"]
        DEMO["Demo mode: keyword rules<br/>run_demo()"]
        API["JSON API for a web frontend<br/>(typed names only)<br/>api/service.py"]
        REC["WineRecommender<br/>recommend/recommender.py"]

        LABEL["Read the label<br/>labels/"]
        MATCH["Match to the catalog<br/>catalog/identify.py"]
        SCORE["Score and rank<br/>55% flavor, 25% grape, 20% region<br/>flavor_profiles.py, scoring.py"]
        CARD["Wine details and reasons<br/>cards.py, explain.py"]
        OUT(["Similar wines (5 by default),<br/>with score, reason and price note"])

        USER --> UI --> MODE
        MODE -- yes --> AGENT
        MODE -- "no, or --demo" --> DEMO
        AGENT --> REC
        DEMO --> REC
        API --> REC
        REC -- photo --> LABEL --> MATCH
        REC -- typed name --> MATCH
        MATCH -- "identified wine or label" --> SCORE
        REC -- filters --> SCORE
        SCORE --> CARD --> OUT
    end

    VISION["Google Cloud Vision<br/>reads the text on every photo"]
    CLAUDE["Claude API (live mode only)<br/>runs the chat; reads the photo<br/>if its text is not enough"]
    PRICE["Price rules<br/>pricing/rules.py"]

    PROF -. loaded at startup .-> REC
    DB -. "wine details, read-only" .-> CARD
    PRICE -. price limits .-> SCORE
    PRICE -. price labels .-> CARD
    LABEL -.-> VISION
    LABEL -.-> CLAUDE
    AGENT -.-> CLAUDE

    classDef store fill:#f3e3d3,stroke:#8a5a2b,color:#2b1a0e
    classDef ext fill:#e3ecf7,stroke:#3b6ea5,color:#10243c
    classDef core fill:#f4dde2,stroke:#8c2f45,color:#3a0d18
    class DB,PROF store
    class VISION,CLAUDE ext
    class REC core
```

**Colors:** tan = stored data, blue = outside services, pink = the part everything goes through. Solid arrows are the main flow; dotted arrows are supporting data or services.

## How a request works

1. **Ask.** The user uploads or takes a label photo, or types a name.
2. **Identify.** Photos are read with Google Cloud Vision and matched to the catalog. In live mode, Claude reads the photo if that text is not enough. If nothing matches, the app offers the closest names; in live mode it can also recommend from the label's grape, region and color.
3. **Rank.** Candidates are scored on flavor (55%), grapes (25%) and region (20%). If the reference wine lacks one of these, it is left out for every candidate. Filters such as color, style and price narrow the list; ratings and prices do not affect the score.
4. **Explain.** Reasons come from recorded facts. A shared flavor is mentioned only when it is documented for both wines. Missing information stays missing.
5. **Show.** In live mode Claude words the chat reply; in demo mode fixed rules write it, with no Claude call. The cards come from the recommender's results in both.

## Folders

| Folder | What it does |
|---|---|
| `demo/` | The Gradio app and its look |
| `frontend/src/styles/` | Shared design tokens (colors, fonts, spacing) |
| `backend/src/wine_recommender/ingestion/` | Imports, cleans and merges the sources |
| `.../database/` | Schema, connection and queries |
| `.../labels/` | Photo preparation, text reading, label extraction |
| `.../catalog/` | Matches a label or typed name to a wine |
| `.../recommend/` | Profiles, scoring, explanations and cards |
| `.../pricing/`, `.../ratings/` | Rules for stored prices and ratings |
| `.../agent/` | The Claude conversation and its two tools |
| `.../api/` | JSON responses for a web frontend |
| `.../jobs/` | Profile building, audits, price tools and one-off fixes |
| `backend/tests/` | Automated tests |
