# Flight Price Intelligence System: Final Report

**Goal:** predict the price of an Indian domestic flight ticket, then tell a traveller whether the price they see is **cheap, reasonable or expensive** compared with the prediction.

**Task:** regression · **Target:** `price` (INR) · **Final model:** XGBoost pipeline (`models/model.joblib`)

---

## 1. Data

| Source | What we got | Used for |
|---|---|---|
| Kaggle Flight Price Prediction | 300,261 raw bookings → **300,255** after cleaning | Training data (the only source with prices) |
| Aviationstack API | 30 routes, 2,506 records → **902** real flights after removing codeshares | Route features (left join on route) |
| I Know The Pilot (scraped) | 346 pages → **724** deals | Market context only; not used in the model |

The Kaggle flights run from 11 Feb to 31 Mar 2022, and every search was made on 10 Feb 2022. They cover 6 cities, 30 routes and 8 airlines in Economy and Business. Average price: Economy ₹6,571, Business ₹52,540.

## 2. Cleaning (notebooks 01–03)

- Parsed text into numbers: prices (`"5,953"`), durations (`"02h 10m"`) and stops (with stray tab and newline characters).
- Built `days_left` from the flight date.
- Removed **6 rows**: 4 corrupt durations and 2 exact duplicates.
- **Flagged, didn't delete** 17,400 price outliers. They are genuine last-minute and Business fares.
- Every cleaned row passes a consistency check: departure time + duration = arrival time.
- **API:** merged codeshare listings into the real flights, fixed timestamps mislabelled as UTC, and flagged cargo operators.
- **Scraping:** respected `robots.txt`, waited 1.5 s between requests, and took prices from the deal titles (97 cards showed a `$-1` placeholder).

## 3. Exploratory analysis (notebook 04)

- **Class dominates price**, so the distribution has two peaks.
- **Economy fares jump near departure:** ₹14,216 when booked 1–2 days ahead vs ₹4,919 at 31–49 days. Business is almost flat.
- **Weekend Economy flights** (Fri–Sun) cost about 11% more than Mon–Thu.
- **More stops cost more**, and routes differ (Kolkata routes are the most expensive in Economy).

## 4. Feature engineering (notebook 05)

- **The earlier 24-column feature table is now rebuilt from code** and matches the uploaded CSV exactly. Its category codes are saved in `data/feature_engineering/encodings.json`.
- **`route`** = `source_city-destination_city` (30 routes).
- **Aviationstack route features**, left-joined on `route` (all 30 routes matched): flights per day, number of airlines, median departure delay, cancellation rate and scheduled duration.
- **The final model uses the 9 fields the app collects:** airline, source, destination, departure time, arrival time, stops, class, duration and days left. The pipeline adds the route and API features itself, then one-hot encodes the categories. Encoders are fitted on training data only, and unknown categories are ignored.

## 5. Models (notebook 06)

All three models use the same features and the same 80/20 random split (`random_state=42`): 240,204 training and 60,051 test flights.

| Model | MAE (₹) | RMSE (₹) | R² | Size |
|---|---|---|---|---|
| Linear Regression (one-hot) | 4,498 | 6,714 | 0.912 | <1 MB |
| Random Forest (200 trees) | **1,066** | 2,714 | 0.986 | 367 MB |
| **XGBoost (500 trees)** | 1,347 | **2,542** | **0.987** | 2.6 MB |

**Chosen model: XGBoost.** It has the lowest RMSE, which matters most here because large misses cause wrong verdicts, and it's small enough for GitHub. Random Forest has a lower MAE but is 367 MB.

- **Error by class (XGBoost):** Economy ₹839 MAE, Business ₹2,484 MAE.
- **Aviationstack features help only a little:** XGBoost RMSE is 2,576 without them and 2,542 with them.

The original model notebooks (by Mohammed Ahmed) use the 24-column feature table, which has extra inputs like exact clock times. There, XGBoost reaches RMSE 2,084, Random Forest 2,208 and Linear Regression 7,023. Those extra inputs aren't collected by the app, so they can't be used for live predictions.

## 6. Decision logic and app

- **Rule:** `difference % = (current − predicted) / predicted × 100`. Below −10% is **CHEAP**, −10% to +10% is **REASONABLE**, above +10% is **EXPENSIVE**. The band can be changed in the app's sidebar.
- **Check on the test set:** only **65%** of real prices fall within ±10% of the prediction (85% within ±20%). With the default ±10% band, about a third of normal fares would be called cheap or expensive. **A ±15–20% default is easier to defend.**
- **The app** (`app/app.py`) loads `models/model.joblib`. Its dropdowns come from the training data. It warns when a user picks Business class on an airline without it, or a booking window beyond the 49 days the model has seen.

## 7. Limitations

- The data covers only **India, Feb–Mar 2022**. Today's prices and airlines differ (Vistara merged into Air India, GO FIRST stopped flying).
- **The random split is optimistic:** the same flight on nearby days can appear in both training and test data.
- **The API snapshot is from Nov 2026**, was capped at 100 records per route, and has one value per route.
- **The scraped deals aren't used:** they are US routes priced in USD, and most are expired.

## 8. How to reproduce

```bash
pip install -r requirements.txt
python -m src.data.download_kaggle
# run notebooks/01 to 06 in order
pip install -r app/requirements.txt
streamlit run app/app.py
```
