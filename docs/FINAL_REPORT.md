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

**Contents**

| Part | Sections |
|---|---|
| A. Project management | 1. Project Planning · 2. Stakeholder Analysis |
| B. CRISP-DM | 3. Business Understanding · 4. Data Understanding · 5. Data Preparation · 6. Modeling · 7. Evaluation · 8. Deployment |
| C. System design | 9. Database Design · 10. UI/UX Design |
| D. Reference | 11. How to reproduce |

---

# Part A. Project management

## 1. Project Planning

### Scope and goal
Build, in about two weeks, an end-to-end data science product: collect flight data from three sources, clean it, train a price model, and deploy a website that gives a cheap / reasonable / expensive verdict with a clear decision. Out of scope: live airline prices, booking, and payments.

### Method
The project follows **CRISP-DM**. Each phase has an owner and ends in a pull request that another member reviews before it is merged into `main`.

| Phase | Deliverable | Where |
|---|---|---|
| Business Understanding | Problem, stakeholders, target, metrics, decision rule | This document, slides 1–3 |
| Data Understanding | Three cleaned datasets, EDA, missing-value analysis | `notebooks/01`–`04` |
| Data Preparation | Route and API features, encoding and scaling pipeline, SQLite database | `notebooks/05`, `notebooks/07`, `src/` |
| Modeling | Three model families, Grid and Randomized Search | `notebooks/06` |
| Evaluation | Train vs test, overfitting, feature importance, band test | `notebooks/06`, `models/model_metrics.json` |
| Deployment | Public Streamlit website | `app/`, Streamlit Community Cloud |

### Timeline and milestones
The plan was set on 20 Nov 2026 as a day-by-day timeline with four check-ins (22, 24, 26 and 28 Nov), a buffer day and a submission date (full chart: `docs/Team_Timeline.pdf`).

| Milestone | Planned | Delivered (from the git history) |
|---|---|---|
| Data collected and cleaned (Kaggle, Aviationstack, I Know The Pilot) | 19 Nov | 19 Nov (PR #1) |
| EDA notebook | 21–24 Nov | 23–26 Nov (PR #2, weekday fix in PR #3) |
| Feature encoding and baseline model | 21 Nov | 28 Nov |
| Random Forest and XGBoost compared | 24 Nov | 28 Nov |
| Final pipeline, decision logic and app | 26 Nov | 3 Dec (PR #4) |
| Presentation deck | 28 Nov | 3 Dec (PR #5) |
| CRISP-DM review: tuning, train vs test, missing values, multi-page website | — | 3 Dec (PR #6) |
| Website deployed publicly | 26 Nov | 3 Dec (PR #7) |
| Documentation and PPTX | 28 Nov | 7 Dec (PR #8) |
| Database design, planning, stakeholder and UI/UX documentation | 21 Nov (database) | 8 Dec (this version) |

### Changes to the plan
| Planned | What we did | Why |
|---|---|---|
| Model tracking in MLflow, deployment on a Hugging Face Space (Gradio) | Metrics saved to `models/model_metrics.json`; website on **Streamlit Community Cloud** | One Streamlit app could hold the analysis pages and the price check together, and it deploys straight from the GitHub repo |
| Hand-picked model settings | Grid Search and Randomized Search with 3-fold cross-validation | Required by the instructor's CRISP-DM review |
| Single-page app | Four pages: Overview, Data insights, Model performance, Check a fare | The deployment should walk through the project, then let the user try the model |
| Submission on 30 Nov | Discussions scheduled 6–10 Dec | Set by DEPI |

### Risks and how they were handled
| Risk | Impact | Mitigation |
|---|---|---|
| The free API plan returns at most 100 records per route | Thin external features | Used route-level aggregates only; measured the gain honestly (RMSE 2,576 → 2,542) |
| Scraped deals are US routes in USD | Can't be joined to Indian fares | Kept as market context, excluded from the model |
| The model file is too big for GitHub (Random Forest: 402 MB) | Can't deploy | Chose XGBoost (2.6 MB), which also has the lowest test RMSE |
| The free host sleeps after inactivity | Slow first visit | Open the site a few minutes before a demo |
| An API key was committed to `.env.example` on 19 Nov and removed the same day | Key visible in the git history | Key to be regenerated before the repository is made public; keys now live only in the git-ignored `.env` |

### Way of working
* One branch per task (`feature/short-name`), a pull request for every change, and a review before merging (README, "Team workflow").
* Secrets only in `.env`, which git ignores; raw downloads are not committed and can be re-created with `python -m src.data.download_kaggle`.

---

## 2. Stakeholder Analysis

| Stakeholder | Role | Interest | Influence | What they need | How the project serves it |
|---|---|---|---|---|---|
| **Travellers** | End users of the website | High | Low | A quick, trustworthy answer: is this fare fair, and what should I do? | Verdict plus a plain-language decision, cheaper airlines on the same route, a warning when an input is outside what the model knows |
| **Online travel agencies / booking platforms** | Potential client that would embed the price check | High | High | Fewer abandoned searches, more trust, a reason to book on their site | A model behind a simple rule they can tune (the ±% band); a fast, small model (2.6 MB) that is cheap to serve |
| **Company travel desks** | Potential client approving staff bookings | Medium | Medium | An objective benchmark to approve or question a fare | Predicted "usual price" and the % difference for each booking; `prediction_log` table to keep an audit trail |
| **Airlines** | Indirectly affected (their prices are judged) | Medium | Medium | Fair comparison with competitors | The verdict compares like with like: same route, class, times, stops and lead time |
| **DEPI instructors and evaluators** | Assess the project | High | High | CRISP-DM followed end to end, sound methods, clear reasoning and a working deployment | Documentation and slides in CRISP-DM order; tuning, train vs test and missing-value analysis; public website |
| **Project team** | Build and present the project | High | High | Clear ownership, a shared codebase, a project they can explain | Phase owners, pull requests, one pipeline used by both the notebooks and the website |
| **Data providers** (Kaggle, Aviationstack, I Know The Pilot) | Source data | Low | Medium | Terms of use, rate limits, `robots.txt` respected | API key kept out of the code; scraper honours `robots.txt` with a 1.5 s delay between requests |

### Power–interest grid
| | **Low interest** | **High interest** |
|---|---|---|
| **High influence** | Keep satisfied: data providers (access can be withdrawn) | Manage closely: DEPI evaluators, booking platforms, the team |
| **Low influence** | Monitor: airlines | Keep informed: travellers, company travel desks |

### What this means for the design
* Travellers need a **decision**, not just a number, so every verdict comes with an action ("Book now", "Book if it suits you", "Don't book yet: compare alternatives").
* Platforms and travel desks need to control false alarms, so the **reasonable band is adjustable** (5–25%), backed by the band test in section 7.
* Evaluators need to check the work, so every number in the slides and on the website is read from `models/model_metrics.json`, produced by notebook 06.

---

# Part B. CRISP-DM

## 3. Business Understanding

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

## 4. Data Understanding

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

## 5. Data Preparation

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

## 6. Modeling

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

## 7. Evaluation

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

## 8. Deployment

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

---

# Part C. System design

## 9. Database Design

The three cleaned datasets are loaded into one **SQLite** database, `data/db/flights.db` (about 34 MB), so they share the same cities, airlines and routes and can be analysed with SQL.

* **Schema:** `src/db/schema.sql` (tables, primary and foreign keys, `UNIQUE` and `CHECK` constraints, indexes, a view)
* **Loader:** `src/db/build_db.py` (`python -m src.db.build_db`; the database file is git-ignored and rebuilt in seconds)
* **Queries:** `notebooks/07_database.ipynb`

![Entity-relationship diagram](../reports/figures/08_database_erd.png)

### Tables
| Table | Type | Rows | Primary key | Foreign keys | Purpose |
|---|---|---|---|---|---|
| `city` | Lookup | 6 | `city_id` | — | City name and IATA code (DEL, BOM, BLR, MAA, HYD, CCU) |
| `airline` | Lookup | 14 | `airline_id` | — | Airlines from Kaggle and the API, IATA code, cargo flag |
| `route` | Lookup | 30 | `route_id` | `source_city_id`, `destination_city_id` → `city` | Ordered city pair; `name` is the model's `route` feature |
| `route_api_features` | Feature (1:1) | 30 | `route_id` | `route_id` → `route` | External features per route from Aviationstack |
| `fare` | Fact | 300,255 | `fare_id` | `airline_id` → `airline`, `route_id` → `route` | Kaggle bookings with prices: the training data |
| `api_flight` | Fact | 902 | `api_flight_id` | `airline_id` → `airline`, `route_id` → `route` | Real flights from Aviationstack (Nov 2026) |
| `scraped_deal` | Standalone | 724 | `deal_id` | — | I Know The Pilot deals (US routes, USD): no shared keys |
| `prediction_log` | Application | 0 | `prediction_id` | `airline_id` → `airline`, `route_id` → `route` | One row per fare check on the website |

### Relationships
* `city` 1 → N `route`, twice (source and destination).
* `route` 1 → N `fare`, 1 → N `api_flight`, 1 → N `prediction_log`, and 1 → 1 `route_api_features`.
* `airline` 1 → N `fare`, 1 → N `api_flight`, 1 → N `prediction_log`.

### Design decisions
* **Normalised to third normal form.** City and airline names are stored once; a fare stores only `airline_id` and `route_id`. The source/destination pair is a `route`, so the model's `route` feature and the API features attach to one key.
* **Shared lookups join the sources.** Kaggle fares (2022) and API flights (2026) can be compared on the same route and airline through the same keys.
* **Constraints protect the data.** `CHECK` constraints enforce valid values (price > 0, `days_left` 1–49, class Economy or Business, time slots from a fixed list, verdict CHEAP / REASONABLE / EXPENSIVE); `UNIQUE` stops duplicate cities, airlines and routes; a route can't start and end in the same city. Notebook 07 shows an invalid insert being rejected.
* **Indexes for the common queries.** `fare(route_id, travel_class, days_left)` serves "price on this route, in this class, by booking window"; `fare(airline_id)` serves airline comparisons; `api_flight(route_id)` serves route summaries.
* **A view for the model.** `v_fare` joins the tables back into the flat table the notebooks and the model use, with the API features attached.
* **Missing values stay `NULL` on purpose.** `fare.via` and the API delay columns are nullable, matching the MAR/MCAR analysis in section 4; nothing is imputed in the database.
* **`prediction_log` is designed for production.** It would record every fare check for auditing (useful to travel desks) and for monitoring the model over time. The free Streamlit host has no persistent disk, so the hosted demo doesn't write to it; notebook 07 shows an insert and a rollback.
* **Why SQLite.** A single file with no server, built from the repo in seconds, and enough for 300,000 rows. The schema uses standard SQL, so it can move to PostgreSQL for a multi-user deployment.

### Checks (notebook 07)
* `PRAGMA foreign_key_check`: no violations; `PRAGMA integrity_check`: ok; every fare matches a row in `route_api_features`.
* The SQL results match the pandas analysis: Economy averages ₹6,571 and Business ₹52,540; Economy fares bought 1–2 days ahead average ₹14,216 against ₹4,919 at 31–49 days; `via` is empty for 97.1% of one-stop flights.

**Example query:** the most expensive Economy routes.
```sql
SELECT sc.name AS from_city, dc.name AS to_city, ROUND(AVG(f.price_inr)) AS mean_price
FROM fare f
JOIN route r ON r.route_id = f.route_id
JOIN city sc ON sc.city_id = r.source_city_id
JOIN city dc ON dc.city_id = r.destination_city_id
WHERE f.travel_class = 'Economy'
GROUP BY r.route_id ORDER BY mean_price DESC LIMIT 5;
```
Result: Kolkata → Chennai (₹8,012), Chennai → Kolkata (₹7,547), Kolkata → Hyderabad (₹7,489), Kolkata → Bangalore (₹7,472), Kolkata → Mumbai (₹7,406).

---

## 10. UI/UX Design

### Users and their goals
| User | Goal | What the interface gives them |
|---|---|---|
| **Traveller** | "Is this fare OK, and should I book it?" | The Check a fare page: one form, one button, a coloured verdict with an action |
| **Travel desk or booking-platform analyst** | Understand and trust the benchmark | Data insights and Model performance pages: how prices behave, how accurate the model is |
| **Evaluator or engineer** | Follow the project and test the model | The four pages in CRISP-DM order: problem → data → model → try it |

### Information architecture
A sidebar with four pages, in the order of the story:

| Page | Purpose | Main elements |
|---|---|---|
| **Overview** | Why the product exists | Business problem with live figures (₹2,410 vs ₹12,150, 5.0× spread), who loses money, how it works, verdict-to-decision table |
| **Data insights** | What drives the price | Economy / Business switch; charts by days left, airline, stops, departure time; route heatmap; key findings |
| **Model performance** | How good the model is | Four metric cards, why these metrics, train vs test table and chart, search table, feature importance, caveat |
| **Check a fare** | Use the model | Three-column flight form, offered fare, check button, verdict, cheaper alternatives |

### Main user flow: checking a fare
1. Open **Check a fare**. The form is pre-filled with a realistic example (Air India, Delhi → Mumbai, Economy, 15 days ahead, ₹5,000), so the first click already gives a result.
2. Change the flight details: airline, cities, times, stops, class, duration and days before departure.
3. Enter the fare offered, in rupees, and press **Check this fare**.
4. Read the verdict: predicted usual price, your fare, the difference in ₹ and %, and a coloured box with the decision.
5. If the fare is **expensive**, look at the cheaper airlines the model expects on the same route.
6. Optionally widen or narrow the reasonable band with the sidebar slider and check again.

### Design decisions
* **A decision, not just a label.** Each verdict states what to do next, because the user's real question is "should I book?".
* **Colour carries meaning, text carries it too.** Green for CHEAP, blue for REASONABLE, red for EXPENSIVE; the verdict word is always written out, so the result doesn't rely on colour alone.
* **Numbers before conclusions.** The three metric cards (predicted, offered, difference) appear above the verdict so the user can see why.
* **Guard rails instead of silent errors.** Same origin and destination → error. Business class on an airline that doesn't sell it → warning. More than 49 days ahead → the model uses 49 days and says so. Invalid model output → a clear error message.
* **Honest limits on screen.** The help text explains the ±10% band (about 65% of real fares fall inside it), and a note reminds users the estimate comes from 2022 fares.
* **User control.** The band slider (5–25%) lets a cautious user reduce false "expensive" alarms.
* **Consistency.** Wide layout, the same header banner on every page, metric cards for key numbers, and the same rupee formatting throughout.
* **Per-class scales.** Business fares are about 8× Economy fares, so the insights page shows one class at a time; otherwise the Economy patterns would be flattened.

### Screens
![Overview](../reports/figures/09_ui_overview.png)

![Data insights](../reports/figures/09_ui_insights.png)

![Model performance](../reports/figures/09_ui_performance.png)

![Check a fare: the form](../reports/figures/09_ui_predict_form.png)

![Check a fare: the verdict](../reports/figures/09_ui_predict_verdict.png)

### Usability checks
| Scenario | Expected | Result |
|---|---|---|
| Default form, ₹5,000 | EXPENSIVE with "Don't book this fare yet" | Predicted ₹3,232, +54.7%, EXPENSIVE ✓ |
| Same flight, ₹2,500 | CHEAP with "Book now" | −22.6%, CHEAP ✓ |
| Same city as origin and destination | Clear error, no prediction | "From and To must be different cities." ✓ |
| Business class on Indigo | Warning shown | Warning that only Air India and Vistara sell Business ✓ |
| 120 days before departure | Prediction with a warning | Uses 49 days and says so ✓ |

---

# Part D. Reference

## 11. How to reproduce

```bash
pip install -r requirements.txt
python -m src.data.download_kaggle
# run notebooks/01 to 07 in order
python -m src.db.build_db   # optional: SQLite database
pip install -r app/requirements.txt
streamlit run app/app.py
```

| Folder | Contents |
|---|---|
| `notebooks/` | 01–03 cleaning, 04 EDA, 05 feature engineering, 06 model training, 07 database |
| `src/` | Data download, API and scraping scripts, the `FlightFeatures` pipeline step, and the database schema and loader (`src/db/`) |
| `models/` | `model.joblib`, `model_metrics.json`, `model_features.json` |
| `app/` | The Streamlit website |
| `reports/` | Cleaning logs, EDA figures, model figures, ER diagram, website screenshots |
| `presentation/` | Slides (HTML, PDF and PPTX) |
| `docs/` | This documentation (Markdown and PDF) and the team timeline |
