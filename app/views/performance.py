import altair as alt
import pandas as pd
import streamlit as st

from common import FIGURES, METRICS_PATH, hero, load_json

hero("🎯 Model performance", "Three models from simple to complex, tuned, and checked for overfitting on 60,051 unseen flights.")

m = load_json(METRICS_PATH)
if not m:
    st.error("models/model_metrics.json is missing: run notebooks/06_model_training.ipynb.")
    st.stop()

test, train = m["test_metrics"], m.get("train_metrics", {})
st.subheader(f"Final model: {m['model']}")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Test MAE", f"₹{test['MAE']:,.0f}", help="Average miss in rupees on flights the model never saw.")
c2.metric("Test RMSE", f"₹{test['RMSE']:,.0f}", help="Like MAE, but big misses count more. This metric picked the model.")
c3.metric("Test R²", f"{test['R2']:.3f}", help="Share of the price variation the model explains.")
within = m.get("prediction_error_on_test", {})
c4.metric("Fares within ±10%", f"{within.get('within_10pct', 0):.0%}",
          help="Share of real test fares within ±10% of the prediction.")

st.markdown("""
**Why these metrics.** The target, `price`, is a number, so this is regression: F1, precision and recall don't apply.
**MAE** is the easiest to explain (average error in ₹). **RMSE** punishes large misses, and a large miss is what
turns a fair fare into a wrong *cheap* or *expensive* verdict, so the lowest test RMSE picks the model.
**R²** shows how much of the price variation is explained.
""")

st.subheader("All models: training vs test")
models = pd.DataFrame(m["all_models"]).set_index("model")
cols = [c for c in ["train_MAE", "test_MAE", "train_RMSE", "test_RMSE", "train_R2", "test_R2",
                    "overfit_gap_RMSE", "train_seconds", "model_size_MB"] if c in models]
fmt = {c: ("{:.3f}" if "R2" in c else "{:,.1f}" if c in ("train_seconds", "model_size_MB") else "{:,.0f}") for c in cols}
st.dataframe(models[cols].style.format(fmt), use_container_width=True)

long = models.reset_index().melt(id_vars="model", value_vars=["train_RMSE", "test_RMSE"], var_name="set", value_name="RMSE")
long["set"] = long["set"].str.replace("_RMSE", "")
st.altair_chart(alt.Chart(long).mark_bar().encode(
    y=alt.Y("model:N", title=None, sort=list(models.index)), x=alt.X("RMSE:Q", title="RMSE (₹, lower is better)"),
    color=alt.Color("set:N", title=None, scale=alt.Scale(domain=["train", "test"], range=["#9fbfc1", "#176b87"])),
    yOffset="set:N", tooltip=["model", "set", alt.Tooltip("RMSE:Q", format=",.0f")]), use_container_width=True)
st.caption("A big gap between the training and test bars means the model memorised the training rows (overfitting).")

if m.get("tuning"):
    st.subheader("Hyperparameter search")
    tune = pd.DataFrame([{"model": k, "method": v["method"], "settings tried": v["candidates"],
                          "folds": v.get("folds", 3), "rows used": f"{v['rows']:,}",
                          "cross-validated RMSE (₹)": f"{v['cv_RMSE']:,.0f}",
                          "best settings": ", ".join(f"{p}={q}" for p, q in v["best_params"].items())}
                         for k, v in m["tuning"].items()])
    st.dataframe(tune, hide_index=True, use_container_width=True)

if m.get("feature_importance_RMSE_increase"):
    st.subheader("Which inputs matter most")
    imp = pd.Series(m["feature_importance_RMSE_increase"]).rename_axis("feature").reset_index(name="RMSE increase")
    st.altair_chart(alt.Chart(imp).mark_bar(color="#176b87").encode(
        x=alt.X("RMSE increase:Q", title="Increase in test RMSE when the input is shuffled (₹)"),
        y=alt.Y("feature:N", sort="-x", title=None),
        tooltip=["feature", alt.Tooltip("RMSE increase:Q", format=",.0f")]), use_container_width=True)
    st.caption("Permutation importance on 10,000 test flights: shuffle one input and see how much worse the predictions get.")

st.subheader("Predictions vs reality")
img = FIGURES / "06_model_results.png"
if img.exists():
    st.image(str(img), use_container_width=True)
by_class = m.get("by_class_MAE", {})
if by_class:
    st.caption(f"Average miss by class: Economy ₹{by_class['Economy']:,.0f}, Business ₹{by_class['Business']:,.0f}.")
st.info("Caveat: the 80/20 split is random, so the same flight on nearby days can appear in both sets. "
        "These scores are therefore optimistic; a split by date would be stricter.")
