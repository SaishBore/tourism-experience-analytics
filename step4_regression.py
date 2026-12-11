"""Step 4: predict the rating a user gives to an attraction.

Usage: python step4_regression.py [path/to/cleaned_data.csv]
"""
import sys

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

CATEGORIES = ["Continent", "Region", "Country", "VisitMode", "AttractionType", "Attraction"]
NUMBERS = ["VisitYear", "VisitMonth", "UserPastAvg", "UserPastCount",
           "AttractionPastAvg", "AttractionPastCount"]


def add_history(df, key, prefix):
    """Average rating and visit count from EARLIER months only (no leakage)."""
    period = ["VisitYear", "VisitMonth"]
    monthly = df.groupby([key] + period)["Rating"].agg(["sum", "count"]).sort_index()
    past = monthly.groupby(level=0).cumsum() - monthly  # running total minus this month
    past[prefix + "PastCount"] = past["count"]
    past[prefix + "PastAvg"] = past["sum"] / past["count"]  # empty if no history
    return df.join(past[[prefix + "PastCount", prefix + "PastAvg"]], on=[key] + period)


df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "cleaned_data.csv")
df = add_history(df, "UserId", "User")
df = add_history(df, "AttractionId", "Attraction")

# Train on older visits, test on the newest 20% (like real future predictions)
df = df.sort_values(["VisitYear", "VisitMonth", "TransactionId"])
cut = int(len(df) * 0.8)
train, test = df.iloc[:cut].copy(), df.iloc[cut:].copy()

overall_avg = train["Rating"].mean()
for part in (train, test):
    for column in ["UserPastAvg", "AttractionPastAvg"]:
        part[column] = part[column].fillna(overall_avg)

features = CATEGORIES + NUMBERS
models = {
    "Baseline (always average)": DummyRegressor(),
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, max_depth=10, min_samples_leaf=20, random_state=42, n_jobs=-1),
    "Gradient Boosting": HistGradientBoostingRegressor(
        max_depth=4, learning_rate=0.05, max_iter=200, random_state=42),
}

results, fitted = [], {}
for name, model in models.items():
    encode = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORIES)],
        remainder="passthrough")
    pipe = Pipeline([("encode", encode), ("model", model)]).fit(train[features], train["Rating"])
    predicted = pipe.predict(test[features]).clip(1, 5)
    fitted[name] = pipe
    results.append({
        "Model": name,
        "R2": r2_score(test["Rating"], predicted),
        "MSE": mean_squared_error(test["Rating"], predicted),
        "MAE": mean_absolute_error(test["Rating"], predicted),
    })

results = pd.DataFrame(results).sort_values("MSE")
print(f"Train rows: {len(train)}, test rows: {len(test)}")
print(results.round(3).to_string(index=False))

# Note: picking the winner on the test set is a simplification; mention it in the report
best = results.iloc[0]["Model"]
joblib.dump(fitted[best], "rating_model.joblib")
results.to_csv("regression_results.csv", index=False)
print(f"\nBest model: {best} (saved to rating_model.joblib)")