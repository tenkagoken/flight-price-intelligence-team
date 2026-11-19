# Flight Price Intelligence System

Predict flight ticket prices and tell travelers whether a current price is **cheap, fair, or expensive** by comparing it with model predictions, historical prices, and current market deals.

- **ML task:** Regression
- **Target:** `price`
- **Features:** airline, source city, destination city, departure time, arrival time, duration, stops, class, days left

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
│   ├── raw/                  # Original Kaggle CSVs (not committed)
│   ├── clean/                # Cleaned datasets (not committed)
│   └── external/
│       ├── aviationstack/    # API pulls (not committed)
│       └── scraped/          # Scraped deals (not committed)
├── notebooks/                # EDA and experiments (prefix with number + initials, e.g. 01_eda_mb.ipynb)
├── src/
│   ├── api/                  # Aviationstack client and standardization
│   ├── scraping/             # I Know The Pilot scraper
│   └── models/               # Feature engineering, training, evaluation
├── models/                   # Saved model files (not committed)
├── reports/figures/          # Charts for the final report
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
cp .env.example .env    # then put your own API key in .env
```

### Get the Kaggle data

Option A: download the ZIP from the Kaggle page and extract the CSVs into `data/raw/`.

Option B: with the Kaggle API (needs `~/.kaggle/kaggle.json`):

```bash
kaggle datasets download -d shubhambathwal/flight-price-prediction -p data/raw --unzip
```

## Roadmap

- [ ] 1. Acquire Kaggle data
- [ ] 2. Exploratory data analysis
- [ ] 3. Data cleaning (missing values, duplicates, formats, outliers)
- [ ] 4. Feature encoding and engineering
- [ ] 5. Baseline model, then Random Forest / gradient boosting (MAE, RMSE, R²)
- [ ] 6. Aviationstack API integration
- [ ] 7. I Know The Pilot scraper (respect robots.txt and rate limits)
- [ ] 8. Price-fairness logic (cheap / fair / expensive)
- [ ] 9. Report and dashboard

## Team workflow

1. Pull before you start: `git pull`
2. Work on a branch: `git checkout -b feature/short-name`
3. Commit small, clear changes.
4. Push and open a Pull Request; get one teammate to review before merging into `main`.
5. **Never commit** data files, `.env`, or API keys.
