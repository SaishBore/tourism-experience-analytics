"""Step 5: predict the visit mode (Business, Couples, Family, Friends, Solo).

Usage: python step5_classification.py [path/to/cleaned_data.csv]
"""
import sys

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             precision_recall_fscore_support)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORIES = ["Continent", "Region", "Country", "AttractionType", "Attraction"]
PERIOD = ["VisitYear", "VisitMonth"]


def add_mode_history(df, key, prefix):
    """Share of each visit mode in EARLIER months only (0 if no history)."""
    flags = pd.get_dummies(df["VisitMode"], dtype=float)
    monthly = flags.groupby([df[key], df["VisitYear"], df["VisitMonth"]]).sum().sort_index()
    past = monthly.groupby(level=0).cumsum() - monthly
    total = past.sum(axis=1)
    share = past.div(total.where(total > 0), axis=0).fillna(0).add_prefix(prefix)
    share[prefix + "Visits"] = total
    return df.join(share, on=[key] + PERIOD), list(share.columns)


df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "cleaned_data.csv")
df, user_cols = add_mode_history(df, "UserId", "User_")
df, attraction_cols = add_mode_history(df, "AttractionId", "Attr_")

# Same time-based split as Step 4. Current VisitMode and Rating are NOT inputs.
df = df.sort_values(PERIOD + ["TransactionId"])
cut = int(len(df) * 0.8)
train, test = df.iloc[:cut], df.iloc[cut:]
features = CATEGORIES + PERIOD + user_cols + attraction_cols

models = {
    "Baseline (most common)": DummyClassifier(),
    "Logistic Regression": LogisticRegression(max_iter=3000),
    "Random Forest": RandomForestClassifier(
        n_estimators=150, max_depth=12, min_samples_leaf=10, random_state=42, n_jobs=-1),
    "Random Forest (balanced)": RandomForestClassifier(
        n_estimators=150, max_depth=12, min_samples_leaf=10, random_state=42, n_jobs=-1,
        class_weight="balanced_subsample"),
    "Gradient Boosting": HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.05, max_iter=150, random_state=42),
}

results, fitted, predictions = [], {}, {}
for name, model in models.items():
    encode = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORIES)],
        remainder=StandardScaler())  # scaling helps Logistic Regression
    pipe = Pipeline([("encode", encode), ("model", model)]).fit(train[features], train["VisitMode"])
    predictions[name] = pipe.predict(test[features])
    fitted[name] = pipe
    precision, recall, f1, _ = precision_recall_fscore_support(
        test["VisitMode"], predictions[name], average="macro", zero_division=0)
    results.append({"Model": name,
                    "Accuracy": accuracy_score(test["VisitMode"], predictions[name]),
                    "Precision": precision, "Recall": recall, "F1": f1})

# Macro F1 gives rare classes such as Business the same weight as common ones
results = pd.DataFrame(results).sort_values("F1", ascending=False)
print(results.round(3).to_string(index=False))

best = results.iloc[0]["Model"]
print(f"\nBest model by F1: {best}\n")
print(classification_report(test["VisitMode"], predictions[best], zero_division=0))
joblib.dump(fitted[best], "visit_mode_model.joblib", compress=3)
results.to_csv("classification_results.csv", index=False)