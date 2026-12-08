# Flight Price Intelligence System

Predict flight ticket prices and tell travelers whether a current price is **cheap, fair, or expensive** by comparing it with model predictions, historical prices, and current market deals.

- **ML task:** Regression
- **Target:** `price`
- **Features:** airline, source city, destination city, departure time, arrival time, duration, stops, class, days left
- **Presentation:** https://tenkagoken.github.io/flight-price-intelligence-presentation/ (source in `presentation/deck/`, PDF copy included)

## Data sources

| Source | Type | Use |
|---|---|---|
| [Flight Price Prediction (Kaggle)](https://www.kaggle.com/datasets/shubhambathwal/flight-price-prediction) | Primary dataset (CSV) | Historical prices used to train the model |
| [Aviationstack API](https://aviationstack.com/) | REST API | Real-time and historical flight info: airlines, airports, routes, schedules, status |
| I Know The Pilot | Web scraping | Currently published flight deals (market context) |

> Note: The Kaggle data is Indian domestic flights priced in INR. API and scraped data are mostly international and priced in USD/EUR, so they are used as **enrichment and market context**, not as direct training rows.

## Project structure

```
flight-price-intelligence/
├── data/
│   ├── raw/                  # Original Kaggle CSVs (not committed, see "Get the Kaggle data")
│   ├── clean/                # Cleaned datasets ready for modelling
│   └── external/
│       ├── aviationstack/    # API pulls (raw + clean)
│       └── scraped/          # Scraped deals (raw + clean)
│   └── feature_engineering/  # Feature table, its encodings, Aviationstack route features
├── notebooks/                # Run in number order (01-06); model notebooks by Mohammed Ahmed alongside
├── src/
│   ├── data/                 # Kaggle download script
│   ├── api/                  # Aviationstack client
│   ├── scraping/             # I Know The Pilot scraper
│   └── features/             # Feature code shared by notebooks, model pipeline and app
├── models/                   # model.joblib (final pipeline) + its features and metrics
├── app/                      # Streamlit app (cheap / reasonable / expensive)
├── presentation/             # Final_Presentation.pptx, template, and deck/ (HTML slides, also published on GitHub Pages)
├── docs/FINAL_REPORT.md      # Project report
├── reports/                  # Cleaning logs and charts
├── .env.example              # Template for API keys
└── requirements.txt
```

## Setup

```bash
git clone https://github.com/tenkagoken/flight-price-intelligence-team.git
cd flight-price-intelligence-team
python -m venv .venv
# Windows:   .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # then put your own API key in .env (never in .env.example, which is committed)
```

### Get the Kaggle data

```bash
python -m src.data.download_kaggle
```

This uses `kagglehub` and needs no Kaggle account. You can also download the ZIP from the Kaggle page and extract the CSVs into `data/raw/`.

## Cleaned data

| File | Rows | Made by |
|---|---|---|
| `data/clean/flights_clean.csv` | 300,255 | `notebooks/01_kaggle_cleaning.ipynb` |
| `data/external/scraped/iktp_deals_clean.csv` | 724 | `src/scraping/iktp_scraper.py` → `notebooks/03_iktp_deals_cleaning.ipynb` |
| `data/external/aviationstack/flights_clean.csv` | 902 | `src/api/aviationstack_client.py` → `notebooks/02_aviationstack_cleaning.ipynb` |

| `data/feature_engineering/flights_feature_engineering.csv` | 300,255 | `notebooks/05_feature_engineering.ipynb` (rebuilds it exactly) |
| `data/feature_engineering/route_features_api.csv` | 30 routes | `notebooks/05_feature_engineering.ipynb` |

Each notebook shows every cleaning step with its output, explains each decision, and ends with a data dictionary. Counts of what was removed or flagged are saved in `reports/*_cleaning_log.json`.

## Model and app

| Model (same data and 80/20 split) | MAE (₹) | RMSE (₹) | R² |
|---|---|---|---|
| Linear Regression (one-hot) | 4,498 | 6,714 | 0.912 |
| Random Forest | 1,066 | 2,714 | 0.986 |
| **XGBoost (final)** | **1,347** | **2,542** | **0.987** |

`notebooks/06_model_training.ipynb` trains all three and saves XGBoost as `models/model.joblib`: one pipeline that takes the app's raw inputs, adds the route and Aviationstack route features, encodes them and predicts the price in INR. Details and limitations: [`docs/FINAL_REPORT.md`](docs/FINAL_REPORT.md).

Run the app from the repo root:

```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

## Database

All three cleaned datasets also load into one SQLite database with shared `city`, `airline` and `route` tables:

```bash
python -m src.db.build_db      # writes data/db/flights.db (git-ignored, about 34 MB)
```

Schema: `src/db/schema.sql` · SQL queries: `notebooks/07_database.ipynb` · ER diagram: `reports/figures/08_database_erd.png`.

## Documentation

`docs/FINAL_REPORT.md` (PDF: `docs/Flight_Price_Intelligence_Documentation.pdf`) covers project planning, stakeholder analysis, the CRISP-DM phases, database design and UI/UX design.

## Roadmap

- [x] 1. Acquire Kaggle data
- [x] 2. Exploratory data analysis
- [x] 3. Data cleaning (missing values, duplicates, formats, outliers)
- [x] 4. Feature encoding and engineering
- [x] 5. Baseline model, then Random Forest / gradient boosting (MAE, RMSE, R²)
- [x] 6. Aviationstack API integration
- [x] 7. I Know The Pilot scraper (respect robots.txt and rate limits)
- [x] 8. Price-fairness logic (cheap / fair / expensive)
- [x] 9. Report and dashboard
- [x] 10. SQLite database and SQL analysis

## Team workflow

1. Pull before you start: `git pull`
2. Work on a branch: `git checkout -b feature/short-name`
3. Commit small, clear changes.
4. Push and open a Pull Request; get one teammate to review before merging into `main`.
5. **Never commit** raw downloads, `.env`, or API keys.
