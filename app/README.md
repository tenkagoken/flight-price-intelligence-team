# Flight Price Intelligence System — Part 5

This folder contains the **Decision Making + Streamlit application + presentation template**.

## 1. What this part delivers

- A price-evaluation function: `CHEAP`, `REASONABLE`, or `EXPENSIVE`.
- A Streamlit interface for entering flight features and a current ticket price.
- Model loading from the repo's `models/model.joblib` (made by `notebooks/06_model_training.ipynb`).
- A presentation template with clearly marked placeholders for results that must come from the team.

## Pages

| Page | File | What it shows |
|---|---|---|
| Overview | `views/overview.py` | the business problem, how the app works, and the decision each verdict leads to |
| Data insights | `views/insights.py` | interactive charts of what drives the price (lead time, airline, stops, departure time, route), per class |
| Model performance | `views/performance.py` | train vs test scores of every model, the hyperparameter search, feature importance (from `models/model_metrics.json`) |
| Check a fare | `views/predict.py` | enter a flight and a fare, get the predicted price, the verdict, what to do, and cheaper airlines on the same route |

`app.py` only sets up the navigation; shared loaders and the decision rule live in `common.py`.

## Hosting (Streamlit Community Cloud)

Deployed from this repo with **main file path** `app/app.py` and **Python 3.13**; dependencies come from `app/requirements.txt`. Any push to `main` redeploys it.

## 2. Important integration requirement

The app expects `models/model.joblib` to be a **complete fitted scikit-learn pipeline** that includes preprocessing (for example, categorical encoding) and prediction.

The default feature columns are:

```text
airline, source_city, departure_time, stops, arrival_time,
destination_city, class, duration, days_left
```

If the training team used different feature names or a different feature order, edit `models/model_features.json` to match the exact input columns expected by the saved pipeline.

Example:

```json
{
  "feature_columns": [
    "airline",
    "source_city",
    "departure_time",
    "stops",
    "arrival_time",
    "destination_city",
    "class",
    "duration",
    "days_left"
  ]
}
```

**Do not rename training columns by guessing.** Confirm the exact schema with the model owner. If the model was trained on already encoded columns rather than raw categorical columns, the model owner must export the preprocessing + estimator as one pipeline, or provide a matching transformation function.

## 3. Install and run

From the **repo root** (the model pipeline imports `src/features/build.py`):

```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

The model is already in the repo at `models/model.joblib`; its input columns and the categories the dropdowns offer are in `models/model_features.json`.

## 4. Decision rule

Let:

`difference_pct = ((current_price - predicted_price) / predicted_price) * 100`

Default tolerance = 10%:

- Below -10%: `CHEAP`
- From -10% through +10%: `REASONABLE`
- Above +10%: `EXPENSIVE`

The tolerance is configurable in the sidebar. It is a project decision rule, not a statistically proven market boundary. The team should validate it against held-out data and/or domain reasoning.

## 5. Currency and data limitations

The Kaggle dataset is India-focused and its prices are expected to be handled consistently in INR. The current ticket price entered in the app must use the **same currency and price basis** as the model target. Do not compare values in different currencies.

Aviationstack provides operational flight information, not necessarily ticket fares. I Know The Pilot deals are not automatically fetched by this app. Do not describe the app as live-price connected unless the scraping/API modules are actually integrated and tested.

## 6. GitHub

Suggested repository layout:

```text
Flight-Price-Intelligence/
├── app.py
├── requirements.txt
├── README.md
├── models/
│   ├── model_features.json
│   └── model.joblib       # add the trained model; do not commit if too large/sensitive
└── presentation/
    └── Final_Presentation_Template.pptx
```

Never upload API keys, passwords, personal access tokens, or private credentials. If the model file is too large, use Git LFS or provide a documented download location approved by the team.

## 7. Before final submission

- [x] Replace/add the final trained model pipeline.
- [x] Confirm exact model input columns with the model owner.
- [x] Confirm the model target and currency are INR.
- [x] Test at least three flights with known input values.
- [ ] Confirm the decision threshold and explain it in the presentation.
- [x] Replace all presentation placeholders with actual team results (see presentation/Final_Presentation.pptx; track name and contributions still to confirm).
- [ ] Run the app from a clean environment using `requirements.txt`.
