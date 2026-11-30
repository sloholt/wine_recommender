
Running with the database installed and loaded: 
```bash
pip install -e "./backend[all]"
```
To check the Google Cloud Vision: 
```bash
python -m wine_recommender.labels.ocr data/wine_labels/sancerre.jpeg
```
Note: you may have to sign in with your own Google credentials 

Set your claude key: 
1. Generate a new key from Claude Console 
2. Set your claude key in your environment 
```bash [Environment]::SetEnvironmentVariable("ANTHROPIC_API_KEY", "your-key", "User")```

Run the app: 
```bash
python -m demo.gradio_app           # live
python -m demo.gradio_app --demo    # no Claude
```


Project Setup from Scratch: 
1. Clone and install 
```bash
git clone https://github.com/sloholt/wine_recommender.git
cd wine_recommender
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e "./backend[all]"
```

2. Set up your personal credentials:
```bash
gcloud auth login
gcloud config set project THEIR_PROJECT_ID
gcloud services enable vision.googleapis.com
gcloud auth application-default login
gcloud auth application-default set-quota-project THEIR_PROJECT_ID
[Environment]::SetEnvironmentVariable("ANTHROPIC_API_KEY", "their-key", "User")
```
Note: The Google project needs billing enabled. Open a new terminal afterwards and reactivate .venv. For demo mode with typed names only, skip this step.

3. Get the data: 
| Source | How to get it | Needed? |
|---|---|---|
| Wine Enthusiast | Already in the repo (`data/wines.csv`) | Yes |
| Wine Information | `python -m wine_recommender.ingestion.adapters.wine_info` | Optional |
| Famous wines | `python -m wine_recommender.ingestion.adapters.famous_wines` | Optional |
| Vivino | `python -m wine_recommender.ingestion.adapters.vivino` | Optional |
| X-Wines | Download from its GitHub page into `data/raw/` | Optional; about 100k wines |
| James Suckling | You share `data/raw/top100json/`, or they scrape it | Optional; check the site's terms first |  

4. Create and load the database: (only once)
Note: This will take a long time  
```bash
python -m wine_recommender.database.initialize
Then load in the order your database used, skipping any source they don't have:
python -m wine_recommender.ingestion.run --source top100 --input data/raw/top100json
python -m wine_recommender.ingestion.run --source wineinfo --input data/raw/wine_info
python -m wine_recommender.ingestion.run --source famouswines --input data/raw/famous_wines
python -m wine_recommender.ingestion.run --source wineenthusiast --input data/wines.csv
python -m wine_recommender.ingestion.run --source vivino --input data/raw/vivino
python -m wine_recommender.ingestion.run --source xwines --input data/raw/XWines_Full_100K_wines.csv --ratings data/raw/XWines_Full_21M_ratings.csv
```
The order matters, because later sources are matched against wines already loaded. The last line's ratings file is 1.1 GB and makes up most of the database. Leaving off --ratings ... still works, but X-Wines user scores will be missing

5. Clean and normalize data: 
```bash
python -m wine_recommender.ingestion.dedupe --dry-run
python -m wine_recommender.ingestion.dedupe
python -m wine_recommender.ingestion.reparse_aromas
```
Repeat dedupe until the dry run reports 0 wines to merge, then run reparse_aromas. Each real dedupe run saves a full database copy in data/processed/ (about 3 GB for the full data). On yours, the first merge took 14 minutes after the backup.  

6. Build wine profiles and run:
```bash
python -m wine_recommender.jobs.review_analytics
python -m demo.gradio_app --demo
```


Note: You only need steps 3-6 to rebuild or change the data.  

