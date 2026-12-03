import streamlit as st

from common import DECISIONS, hero, load_flights, load_json, METRICS_PATH

hero("✈️ Flight Price Intelligence",
     "Is this fare cheap, reasonable or expensive? A price model for Indian domestic flights.")

df = load_flights()
metrics = load_json(METRICS_PATH)

st.header("The business problem")
eco = df[(df["class"] == "Economy") & (df["source_city"] == "Delhi") & (df["destination_city"] == "Mumbai")]["price"]
p10, p90 = eco.quantile(0.1), eco.quantile(0.9)
c1, c2, c3 = st.columns(3)
c1.metric("Delhi → Mumbai Economy, cheapest 10%", f"≤ ₹{p10:,.0f}")
c2.metric("Delhi → Mumbai Economy, priciest 10%", f"≥ ₹{p90:,.0f}")
c3.metric("Same route, same class", f"{p90 / p10:.1f}× spread")

st.markdown("""
Fares for the **same route and class** vary several-fold depending on the airline, the time of day, the
number of stops and, above all, **how many days before departure** the ticket is bought. A traveller looking at
one fare has no way to tell whether it is a good deal.

**Who has this problem**

* **An online travel agency or booking platform.** Customers who can't judge a fare either overpay and lose
  trust, or leave to compare prices elsewhere and book there. Every abandoned search is a lost booking.
* **A company travel desk.** Employees book trips at whatever price they see; without a benchmark the company
  can't tell a fair fare from an overpriced one, so travel spend is hard to control.
* **The traveller.** Paying an Economy fare bought 1–2 days ahead costs on average **about 3× more** than one
  bought a month ahead (₹14,216 vs ₹4,919 in our data).

**What solving it gives them**

* The platform can show a *fair price* check next to every fare: a reason to book now, on its site.
* The travel desk gets an objective benchmark to approve or question a booking.
* The traveller knows whether to book, or to look at another airline or time instead.
""")

st.header("How it works")
st.markdown(f"""
1. The traveller enters the flight (airline, route, times, stops, class, duration, days before departure) and the
   fare they were offered, in rupees.
2. A **regression model** predicts what that flight normally costs. Target variable: **`price`** in INR.
   Final model: **{metrics.get('model', 'XGBoost')}**, trained on 240,204 real bookings.
3. The offered fare is compared with the prediction. With the default **±10%** band:
""")
st.table({
    "Verdict": ["CHEAP", "REASONABLE", "EXPENSIVE"],
    "When": ["more than 10% below the prediction", "within ±10% of the prediction", "more than 10% above the prediction"],
    "Decision": [DECISIONS[k][0] for k in ("CHEAP", "REASONABLE", "EXPENSIVE")],
})
st.caption("Data: Kaggle Flight Price Prediction (India, Feb–Mar 2022, 300,255 bookings), route features from the "
           "Aviationstack API. Pages on the left: data insights, model performance, and a live fare check.")
