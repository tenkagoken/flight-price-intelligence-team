"""Flight Price Intelligence: Streamlit entry point. Run from the repo root:  streamlit run app/app.py"""
import streamlit as st

st.set_page_config(page_title="Flight Price Intelligence", page_icon="✈️", layout="wide")

pages = [
    st.Page("views/overview.py", title="Overview", icon="🏠", default=True),
    st.Page("views/insights.py", title="Data insights", icon="📊"),
    st.Page("views/performance.py", title="Model performance", icon="🎯"),
    st.Page("views/predict.py", title="Check a fare", icon="✈️"),
]
st.navigation(pages).run()
