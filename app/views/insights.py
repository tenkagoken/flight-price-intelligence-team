import altair as alt
import streamlit as st

from common import TIMES, hero, load_flights

hero("📊 Data insights", "What drives the price in 300,255 Indian domestic bookings (Feb–Mar 2022).")

df = load_flights()
cls = st.radio("Class", ["Economy", "Business"], horizontal=True,
               help="Business fares are about 8× Economy fares, so each class is shown on its own scale.")
d = df[df["class"] == cls]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Bookings", f"{len(d):,}")
c2.metric("Mean price", f"₹{d['price'].mean():,.0f}")
c3.metric("Median price", f"₹{d['price'].median():,.0f}")
c4.metric("Airlines", d["airline"].nunique())

st.subheader("1. Booking earlier is cheaper, mostly in Economy")
by_day = d.groupby("days_left", as_index=False)["price"].mean()
st.altair_chart(
    alt.Chart(by_day).mark_line(point=True).encode(
        x=alt.X("days_left:Q", title="Days left before departure"),
        y=alt.Y("price:Q", title="Mean price (₹)", scale=alt.Scale(zero=False)),
        tooltip=["days_left", alt.Tooltip("price:Q", format=",.0f")]),
    use_container_width=True)
st.caption(f"Correlation between days left and price: {d['days_left'].corr(d['price']):.2f}. "
           "Economy fares jump in the last two weeks; Business fares barely move.")

left, right = st.columns(2)
with left:
    st.subheader("2. Airline")
    by_air = d.groupby("airline", as_index=False)["price"].mean()
    st.altair_chart(alt.Chart(by_air).mark_bar().encode(
        x=alt.X("price:Q", title="Mean price (₹)"), y=alt.Y("airline:N", sort="-x", title=None),
        tooltip=["airline", alt.Tooltip("price:Q", format=",.0f")]), use_container_width=True)
with right:
    st.subheader("3. Number of stops")
    by_stop = d.groupby("stops_label", as_index=False)["price"].mean()
    st.altair_chart(alt.Chart(by_stop).mark_bar().encode(
        x=alt.X("stops_label:N", title=None, sort=["zero", "one", "two_or_more"]),
        y=alt.Y("price:Q", title="Mean price (₹)"),
        tooltip=["stops_label", alt.Tooltip("price:Q", format=",.0f")]), use_container_width=True)

left, right = st.columns(2)
with left:
    st.subheader("4. Departure time")
    by_time = d.groupby("departure_time", as_index=False)["price"].mean()
    st.altair_chart(alt.Chart(by_time).mark_bar().encode(
        x=alt.X("departure_time:N", sort=TIMES, title=None), y=alt.Y("price:Q", title="Mean price (₹)"),
        tooltip=["departure_time", alt.Tooltip("price:Q", format=",.0f")]), use_container_width=True)
with right:
    st.subheader("5. Route")
    by_route = d.groupby(["source_city", "destination_city"], as_index=False)["price"].mean()
    st.altair_chart(alt.Chart(by_route).mark_rect().encode(
        x=alt.X("destination_city:N", title="To"), y=alt.Y("source_city:N", title="From"),
        color=alt.Color("price:Q", title="Mean ₹", scale=alt.Scale(scheme="blues")),
        tooltip=["source_city", "destination_city", alt.Tooltip("price:Q", format=",.0f")]),
        use_container_width=True)

st.subheader("What the data told us")
st.markdown("""
* **Class dominates**: Economy averages about ₹6,571 and Business about ₹52,540. Only Air India and Vistara sell Business.
* **Lead time** matters most in Economy: 1–2 days ahead averages ₹14,216, 31–49 days ahead ₹4,919.
* **More stops cost more** in this data, because multi-stop itineraries are longer trips.
* **Weekend flights** (Friday to Sunday) cost about 11% more in Economy.

**Data quality.** The raw files had no missing values; the cleaning fixed prices and durations stored as text,
messy stop labels, 4 corrupt rows and 2 duplicates. The only gaps are the layover city (`via`), which is empty by
design for non-stop flights and missing at random (it depends on the airline) for one-stop flights, so it is not
used by the model. Details: notebooks 01 and 04.
""")
