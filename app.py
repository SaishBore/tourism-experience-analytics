"""Step 7: Streamlit app. Run with:  streamlit run app.py"""
import calendar

import joblib
import pandas as pd
import streamlit as st

from step6_recommend import build, recommend, similar_attractions

MODES = ["Business", "Couples", "Family", "Friends", "Solo"]
st.set_page_config(page_title="Tourism Experience Analytics", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv("cleaned_data.csv"), pd.read_csv("attraction_catalog.csv")


@st.cache_resource
def load_models():
    data, _ = load_data()
    return (joblib.load("visit_mode_model.joblib"),
            joblib.load("rating_model.joblib"), build(data))


def mode_history(visits, prefix):
    """Share of each visit mode in past visits (all zeros if there are none)."""
    shares = visits["VisitMode"].value_counts(normalize=True)
    row = {prefix + mode: float(shares.get(mode, 0)) for mode in MODES}
    row[prefix + "Visits"] = len(visits)
    return row


data, catalog = load_data()
mode_model, rating_model, recommender = load_models()

st.title("Tourism Experience Analytics")
predict_tab, similar_tab, charts_tab = st.tabs(
    ["Predict and recommend", "Similar attractions", "Insights"])

with predict_tab:
    left, right = st.columns(2)
    with left:
        user_id = st.number_input("User ID (0 if you are new)", min_value=0, step=1)
        record = data[data["UserId"] == user_id]
        if len(record):  # returning user: use the saved location
            continent, region, country = record.iloc[0][["Continent", "Region", "Country"]]
            st.info(f"Saved location: {country}, {region}, {continent}")
            in_continent = data[data["Continent"] == continent]
        else:
            continent = st.selectbox("Continent", sorted(data["Continent"].unique()))
            in_continent = data[data["Continent"] == continent]
            region = st.selectbox("Region", sorted(in_continent["Region"].unique()))
            in_region = in_continent[in_continent["Region"] == region]
            country = st.selectbox("Country", sorted(in_region["Country"].unique()))
    with right:
        attraction = st.selectbox("Attraction you plan to visit",
                                  sorted(data["Attraction"].unique()))
        month = st.selectbox("Month of visit", range(1, 13),
                             format_func=lambda m: calendar.month_name[m])
        preferred = st.selectbox("Preferred visit mode", MODES, index=1)

    if st.button("Predict", type="primary"):
        user_visits = data[data["UserId"] == user_id]
        attraction_visits = data[data["Attraction"] == attraction]
        if user_id and user_visits.empty:
            st.warning("User ID not found, so you are treated as a new user.")

        average = data["Rating"].mean()
        row = {
            "Continent": continent, "Region": region, "Country": country,
            "VisitMode": preferred, "Attraction": attraction,
            "AttractionType": attraction_visits["AttractionType"].iloc[0],
            "VisitYear": data["VisitYear"].max(), "VisitMonth": month,
            "UserPastAvg": user_visits["Rating"].mean() if len(user_visits) else average,
            "UserPastCount": len(user_visits),
            "AttractionPastAvg": attraction_visits["Rating"].mean(),
            "AttractionPastCount": len(attraction_visits),
            **mode_history(user_visits, "User_"),
            **mode_history(attraction_visits, "Attr_"),
        }
        inputs = pd.DataFrame([row])
        chances = pd.Series(mode_model.predict_proba(inputs)[0], index=mode_model.classes_)
        rating = min(max(rating_model.predict(inputs)[0], 1), 5)

        first, second = st.columns(2)
        first.metric("Likely visit mode", chances.idxmax(), f"{chances.max():.0%} probability",
                     delta_color="off")
        second.metric("Expected rating", f"{rating:.1f} / 5")
        st.caption("These are rough estimates: the models have limited accuracy.")
        st.bar_chart(chances)

        st.subheader("Recommended for you")
        if len(user_visits):
            ids = recommend(recommender, user_id)
        else:  # new user: popular with the same continent and preferred visit mode
            similar = in_continent[in_continent["VisitMode"] == preferred]
            if similar.empty:
                similar = data
            ids = similar["AttractionId"].value_counts().head(5).index
        details = data.drop_duplicates("AttractionId").set_index("AttractionId")
        st.dataframe(details.loc[ids, ["Attraction", "AttractionType", "AttractionCity"]],
                     hide_index=True)

with similar_tab:
    chosen = st.selectbox("Pick an attraction you liked",
                          sorted(catalog["Attraction"].unique()))
    st.dataframe(similar_attractions(catalog, chosen, top_n=10), hide_index=True)

with charts_tab:
    st.subheader("Most visited attractions")
    st.bar_chart(data["Attraction"].value_counts().head(10), horizontal=True)
    st.subheader("Top visitor regions")
    st.bar_chart(data["Region"].value_counts().head(10), horizontal=True)
    st.subheader("User segments (visits by mode)")
    st.bar_chart(data["VisitMode"].value_counts())
    st.subheader("Average rating by attraction type")
    st.bar_chart(data.groupby("AttractionType")["Rating"].mean(), horizontal=True)