# Flight Price Intelligence: Project Documentation

**DEPI Data Science project.** A regression model that predicts the price of an Indian domestic flight ticket, and a website that tells a traveller whether the fare in front of them is **cheap, reasonable or expensive**, and what to do about it.

| | |
|---|---|
| **Live website** | https://flight-price-intelligence-team.streamlit.app |
| **Slides** | https://tenkagoken.github.io/flight-price-intelligence-presentation/ |
| **Code** | github.com/tenkagoken/flight-price-intelligence-team |
| **Method** | CRISP-DM: Business Understanding → Data Understanding → Data Preparation → Modeling → Evaluation → Deployment |
| **Task** | Regression. Target: `price` in Indian rupees (₹) |
| **Final model** | Tuned XGBoost pipeline (`models/model.joblib`): test MAE ₹1,347, RMSE ₹2,542, R² 0.987 |

**Team and responsibilities**

| Member | Phase | Work |
|---|---|---|
| Mazen Tamer (team lead) | Business Understanding, Data Understanding | Business problem, Kaggle cleaning, EDA, missing-value analysis |
| Amr Mohammed | Data Understanding, Data Preparation | Aviationstack API collection and cleaning, external route features |
| Mohammed Khaled | Data Understanding | Web scraping (I Know The Pilot) |
| Mohammed Ahmed | Data Preparation, Modeling, Evaluation | Feature engineering, encoding and scaling, model training, tuning, overfitting analysis |
| Mayar | Evaluation, Deployment | Decision rule, Streamlit website, deployment |

---

## 1. Business Understanding

### The problem
Airline fares for the **same route and class** vary several-fold. On Delhi → Mumbai in Economy, the cheapest 10% of tickets cost ₹2,410 or less and the priciest 10% cost ₹12,150 or more: about a **5× spread** for the same seat. The price depends on the airline, the time of day, the number of stops and, above all, how many days before departure the ticket is bought. A traveller looking at one fare has no way to tell whether it is a good deal.

### Who loses, and what solving it gains
| Who | What they lose today | What a fair-price check gives them |
|---|---|---|
| **Online travel agency / booking platform** | Customers who can't judge a fare either overpay and lose trust, or leave to compare prices elsewhere and book there. Every abandoned search is a lost booking. | A "fair price" check next to each fare: a reason to book now, on its own site. |
| **Company travel desk** | Employees book at whatever price they see; without a benchmark, travel spend can't be controlled. | An objective number to approve or question a booking. |
| **Traveller** | An Economy ticket bought 1–2 days ahead costs on average about **3× more** than one bought a month ahead (₹14,216 vs ₹4,919). | Knows whether to book now or try another airline, time or date. |

### Target, metrics and decisions
- **Target variable:** `price` (₹). Because it is a number, this is **regression**; classification metrics such as F1, precision and recall don't apply.
- **Metrics:**
  - **MAE** (mean absolute error): the average miss in rupees; the easiest to explain.
  - **RMSE** (root mean squared error): punishes large misses. A large miss is what turns a fair fare into a wrong *cheap* or *expensive* verdict, so **the lowest test RMSE picks the model**.
  - **R²**: the share of price variation the model explains.
- **Decision rule:** `difference % = (offered − predicted) / predicted × 100`, with a default band of ±10% that the user can change from 5% to 25%.

| Verdict | When | Decision for the user |
|---|---|---|
| **CHEAP** | more than 10% below the prediction | **Book now.** Fares rise as departure gets closer, so a low fare is unlikely to come back. |
| **REASONABLE** | within ±10% of the prediction | **Book if the flight suits you.** |
| **EXPENSIVE** | more than 10% above the prediction | **Don't book this fare yet: compare alternatives.** The website lists other airlines the model expects to be cheaper on the same route. |

---

## 2. Data Understanding

### Sources
| Source | Collected by | What we got | Used for |
|---|---|---|---|
| **Kaggle Flight Price Prediction** | Mazen | 300,261 raw bookings → **300,255** after cleaning | Training data (the only source with prices) |
| **Aviationstack API** (external) | Amr | 30 routes, 2,506 records → **902** real flights after removing codeshares | Route features joined on `route` |
| **I Know The Pilot** (web scraping) | Mohammed Khaled | 346 pages → **724** deals | Market context only; not used in the model (US routes, priced in USD) |

The Kaggle flights depart between 11 Feb and 31 Mar 2022 and were all searched on 10 Feb 2022. They cover 6 cities, 30 routes and 8 airlines, in Economy and Business.

### What drives the price (EDA, notebook 04)
- **Class dominates:** Economy averages ₹6,571, Business ₹52,540 (about 8×). Only Air India and Vistara sell Business, so the price distribution has two peaks.
- **Lead time matters most in Economy:** ₹14,216 when booked 1–2 days ahead vs ₹4,919 at 31–49 days. Business fares barely move.
- **More stops cost more** in this data, because multi-stop itineraries are longer trips.
- **Weekend Economy flights** (Friday to Sunday) cost about 11% more than Monday to Thursday.
- **Routes differ:** Kolkata routes are the most expensive in Economy.

![Price vs days left](../reports/eda/06_price_vs_days_left.png)

### Data problems found and fixed (notebooks 01–03)
| Problem | Fix |
|---|---|
| Prices stored as text (`"5,953"`) and durations as text (`"02h 10m"`) | Parsed into numbers |
| Stop labels with stray tab and newline characters | Normalised to 0, 1, 2+ |
| 4 corrupt durations (`1.03h m`) and 2 exact duplicates | Removed (6 rows) |
| 17,400 statistical price outliers | **Flagged, not deleted:** they are genuine last-minute and Business fares |
| API: codeshare listings of the same flight, timestamps mislabelled as UTC, cargo operators | Merged codeshares into real flights, fixed time zones, flagged cargo |
| Scraping: `$-1` placeholder prices on 97 cards | Took the price from the deal title; respected `robots.txt` with a 1.5 s delay |

Every cleaned Kaggle row passes a consistency check: departure time + duration = arrival time.

### Missing values: MCAR, MAR or MNAR
The raw Kaggle files have **no missing values**. Gaps appear in two places:

| Data | Field | Type | Why | Handling |
|---|---|---|---|---|
| Kaggle | `via` (layover city) for 0-stop and 2+-stop flights | **Structural** | A non-stop flight has no layover; the source never names cities for 2-stop trips | Left empty on purpose |
| Kaggle | `via` for 1-stop flights (97% empty) | **MAR** | Depends on an observed column, the **airline**: about 10% of Air India listings name the city, other airlines never do | Not imputed and not used by the model |
| API | Delays and actual times of scheduled, active and cancelled flights | **MAR** | Explained by `flight_status`: the flight hasn't left, hasn't landed, or never will | Not imputed (a delay for a flight that never flew would be invented). Cancellations are measured by `api_cancel_rate` |
| API | Delays of a few landed flights (3 departures, 4 arrivals) | **MCAR** | Gaps in the API feed with no pattern | Left empty; the route feature uses the median of the flights that have a value |
| API | A route with no API data at all | n/a | The website could send an unseen route | The pipeline fills each API column with its median |

No **MNAR** pattern was found, although it can't be fully ruled out for the API (for example, airlines reporting long delays less often).

---

## 3. Data Preparation

### Feature engineering (notebook 05)
- **`route`** = `source_city-destination_city` (30 routes).
- **External features from the Aviationstack API**, left-joined on `route` (all 30 routes matched): flights per day, number of airlines, median departure delay, cancellation rate and scheduled duration.
- **The model takes the 9 fields the website collects:** airline, source city, destination city, departure time, arrival time, stops, class, duration and days left. A custom `FlightFeatures` step (`src/features/build.py`) adds `route` and the API features itself, so the website and the training code can't drift apart.
- The API features lower test RMSE from **₹2,576 to ₹2,542** (MAE ₹1,375 → ₹1,347): a small but consistent gain.

### Cleaning, encoding and scaling
- **Encoding:** one-hot encoding for the 7 categorical columns (airline, source, destination, departure time, arrival time, class, route). Encoders are fitted on training data only, and unknown categories are ignored rather than crashing.
- **Scaling:** `StandardScaler` on the numeric columns, **for the linear models only**. Tree models (Random Forest, XGBoost) split on thresholds, so scaling doesn't change them.
- **Pipeline:** `FlightFeatures → ColumnTransformer (one-hot + scaling) → model`, saved as one file so the website applies exactly the same steps.
- **Split:** 80/20 random split, `random_state=42`: **240,204** training and **60,051** test flights.

---

## 4. Modeling

### Candidates, from simple to complex
1. **Linear Regression**, then **Ridge** (regularised): the baseline.
2. **Random Forest**: non-linear, captures interactions such as class × days left.
3. **XGBoost**: gradient-boosted trees, usually the strongest on tabular data.

### Hyperparameter search
| Model | Method | Settings tried | Folds | Rows | Cross-validated RMSE | Best settings |
|---|---|---|---|---|---|---|
| Ridge | GridSearchCV | 5 | 3 | 240,204 | ₹6,789 | alpha = 0.01 |
| Random Forest | RandomizedSearchCV | 12 | 3 | 60,000 sample | ₹3,313 | 300 trees, max_depth 30, min_samples_leaf 2, max_features 1.0 |
| XGBoost | RandomizedSearchCV | 12 | 3 | 60,000 sample | ₹3,213 | 500 trees, max_depth 8, learning_rate 0.1, subsample 0.8, colsample_bytree 0.8, min_child_weight 1 |

The searches ran on a 60,000-row sample to keep the run time reasonable; the best settings were then retrained on the full training set. Scoring: negative RMSE.

### Training vs test results
| Model | Train RMSE | Test RMSE | Gap | Test MAE | Test R² | Size |
|---|---|---|---|---|---|---|
| Linear Regression | 6,788 | 6,714 | −74 | 4,498 | 0.912 | <1 MB |
| Ridge (tuned) | 6,788 | 6,714 | −74 | 4,498 | 0.912 | <1 MB |
| Random Forest (default) | 1,127 | 2,714 | 1,587 | 1,066 | 0.986 | 367 MB |
| Random Forest (tuned) | 1,684 | 2,621 | 937 | 1,083 | 0.987 | 402 MB |
| XGBoost (default) | 3,253 | 3,303 | 50 | 1,874 | 0.979 | 0.2 MB |
| **XGBoost (tuned)** | **2,217** | **2,542** | **325** | **1,347** | **0.987** | **2.6 MB** |

### Why we moved from one model to the next
- **Linear Regression / Ridge underfits:** the error is high (≈ ₹6,700) and the same on training and test data. Tuning `alpha` changes nothing, because the problem is the straight-line form, not overfitting. Prices depend on interactions (lead time matters in Economy but not in Business), which a linear model can't capture.
- **Random Forest overfits:** with default settings the training error (₹1,127) is far below the test error (₹2,714). Tuning narrows the gap to ₹937 and improves the test RMSE, but the model file is **402 MB**, too large to deploy from GitHub.
- **XGBoost** reaches the **lowest test RMSE (₹2,542)** with a small gap (₹325) and a 2.6 MB file.

![Model results](../reports/figures/06_model_results.png)

---

## 5. Evaluation

### Final model: tuned XGBoost
Chosen because it has the lowest test RMSE, the metric tied to wrong verdicts, a small train–test gap, and a size that deploys easily. Random Forest has a slightly lower MAE but is about 150× larger.

| Test metric | Value |
|---|---|
| MAE | ₹1,347 |
| RMSE | ₹2,542 |
| R² | 0.987 |
| MAE, Economy | ₹839 |
| MAE, Business | ₹2,484 |

### Most important features
Permutation importance on 10,000 test flights (how much the test RMSE rises when one input is shuffled):

| Feature | RMSE increase (₹) |
|---|---|
| class | 27,084 |
| duration | 5,221 |
| source_city | 2,838 |
| destination_city | 2,801 |
| airline | 2,630 |
| days_left | 2,021 |
| arrival_time | 774 |
| departure_time | 756 |
| stops | 552 |

![Feature importance](../reports/figures/06_feature_importance.png)

### Testing the decision band
Share of real test fares that fall within the band around the prediction:

| Band | Share of fares |
|---|---|
| ±10% (default) | 64.7% |
| ±15% | 77.6% |
| ±20% | 85.3% |

With ±10%, about a third of normal fares would be labelled cheap or expensive. A wider band gives fewer false alarms, so the website lets the user choose the band (5–25%).

### Limitations
- The data covers only **India, Feb–Mar 2022**. Prices and airlines have changed since (Vistara merged into Air India; GO FIRST stopped flying).
- **The random split is optimistic:** the same flight on nearby days can appear in both training and test data. A split by date would be stricter.
- The API snapshot is from Nov 2026, capped at 100 records per route, with one value per route.
- The scraped deals aren't used in the model: they are US routes priced in USD, and most have expired.

---

## 6. Deployment

The model is deployed as a public **Streamlit** website on **Streamlit Community Cloud**: https://flight-price-intelligence-team.streamlit.app. It is built from `app/app.py` on the `main` branch (Python 3.13), so every push to `main` redeploys it.

| Page | What it shows |
|---|---|
| **Overview** | The business problem, who loses money, how the system works, and the decision for each verdict |
| **Data insights** | Interactive charts: price by days left, airline, stops, departure time and route, with an Economy/Business switch |
| **Model performance** | Final metrics, why these metrics, training vs test for all models, the hyperparameter search, feature importance |
| **Check a fare** | The user enters a flight and the fare offered; the model predicts the usual price and returns CHEAP / REASONABLE / EXPENSIVE with a decision, plus cheaper airlines the model expects on the same route |

**Example:** Air India, Delhi → Mumbai, Economy, non-stop, 2.5 h, 15 days ahead. The model predicts ₹3,232. Offered ₹5,000 (+55%) → **EXPENSIVE: don't book this fare yet**. Offered ₹2,500 (−23%) → **CHEAP: book now**.

The website warns when a user picks Business class on an airline that doesn't sell it, or books further ahead than the 49 days the model has seen.

---

## 7. How to reproduce

```bash
pip install -r requirements.txt
python -m src.data.download_kaggle
# run notebooks/01 to 06 in order
pip install -r app/requirements.txt
streamlit run app/app.py
```

| Folder | Contents |
|---|---|
| `notebooks/` | 01–03 cleaning, 04 EDA, 05 feature engineering, 06 model training |
| `src/` | Data download, API and scraping scripts, and the `FlightFeatures` pipeline step |
| `models/` | `model.joblib`, `model_metrics.json`, `model_features.json` |
| `app/` | The Streamlit website |
| `reports/` | Cleaning logs, EDA figures, model figures |
| `presentation/` | Slides (HTML, PDF and PPTX) |
