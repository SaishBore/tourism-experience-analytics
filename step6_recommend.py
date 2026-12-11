"""Step 6: recommend attractions and compare the methods.

Usage: python step6_recommend.py [folder containing the two CSV files]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

# Words used in the extra attraction list, mapped to the main type names
TYPE_ALIASES = {"Beach": "Beaches", "Temple": "Religious Sites",
                "Museum": "Speciality Museums", "Market": "Flea & Street Markets"}


def scale(scores):
    """Put scores on a 0-1 scale so that methods can be mixed."""
    return scores / scores.max() if scores.max() > 0 else scores


def build(visits):
    """Prepare everything the recommenders need from a table of visits."""
    matrix = visits.pivot_table(index="UserId", columns="AttractionId",
                                values="Rating", aggfunc="mean", fill_value=0)
    items = matrix.columns
    info = visits.drop_duplicates("AttractionId").set_index("AttractionId").loc[items]
    similarity = cosine_similarity(matrix.T)
    np.fill_diagonal(similarity, 0)
    svd = TruncatedSVD(n_components=min(10, len(items) - 1), random_state=42).fit(matrix.values)
    return {
        "matrix": matrix,
        "items": items,
        "names": info["Attraction"],
        "popularity": scale(visits["AttractionId"].value_counts().loc[items].values.astype(float)),
        "similarity": similarity,
        "content": cosine_similarity(pd.get_dummies(info[["AttractionType", "AttractionCity"]])),
        "svd": svd,
    }


def recommend(model, user_id, method="hybrid", top_n=5):
    """Return the IDs of the top attractions the user has not visited yet."""
    popularity = model["popularity"]
    if user_id not in model["matrix"].index:
        scores = popularity.copy()  # new user: show popular places
    else:
        row = model["matrix"].loc[user_id].values
        if method == "popular":
            scores = popularity.copy()
        elif method == "item_cf":
            scores = model["similarity"] @ row
        elif method == "svd":
            svd = model["svd"]
            scores = svd.inverse_transform(svd.transform(row.reshape(1, -1)))[0]
        elif method == "content":
            scores = model["content"] @ row
        else:  # hybrid: half "people like you", half popularity
            scores = 0.5 * scale(model["similarity"] @ row) + 0.5 * popularity
        scores = np.where(row > 0, -np.inf, scores)  # hide visited places
    order = np.argsort(-scores, kind="stable")[:top_n]
    return list(model["items"][order])


def similar_attractions(catalog, name, top_n=5):
    """Content-based search over the full list: same type first, then same city."""
    kind = catalog["AttractionType"].replace(TYPE_ALIASES)
    target = catalog.index[catalog["Attraction"] == name][0]
    # The original 30 (IDs up to 1297) number their cities differently from the extra
    # list, so city 1 means Bali for them but Douala for the rest. Keep them apart.
    city = np.where(catalog["AttractionId"] <= 1297, "A", "B") + catalog["AttractionCityId"].astype(str)
    score = 2 * (kind == kind[target]) + (city == city[target])
    ranked = catalog.assign(Score=score).drop(index=target)
    ranked = ranked.sort_values(["Score", "HasVisits"], ascending=False, kind="stable")
    return ranked[["Attraction", "AttractionType"]].head(top_n)


def evaluate(df, k=5):
    """Learn from the oldest 80% of visits, then predict new places visited later."""
    df = df.sort_values(["VisitYear", "VisitMonth", "TransactionId"])
    cut = int(len(df) * 0.8)
    model = build(df.iloc[:cut])
    later = df.iloc[cut:].groupby("UserId")["AttractionId"].apply(set)

    truth = {}
    for user, places in later.items():
        if user in model["matrix"].index:
            seen = set(model["items"][model["matrix"].loc[user].values > 0])
            new = (places - seen) & set(model["items"])
            if new:
                truth[user] = new

    results = []
    for method in ["popular", "item_cf", "svd", "content", "hybrid"]:
        average_precisions, hits = [], []
        for user, relevant in truth.items():
            found, precision_sum = 0, 0.0
            for rank, item in enumerate(recommend(model, user, method, k), start=1):
                if item in relevant:
                    found += 1
                    precision_sum += found / rank
            average_precisions.append(precision_sum / min(len(relevant), k))
            hits.append(found > 0)
        results.append({"Method": method, f"MAP@{k}": np.mean(average_precisions),
                        f"HitRate@{k}": np.mean(hits)})
    return pd.DataFrame(results).sort_values(f"MAP@{k}", ascending=False), len(truth)


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    data = pd.read_csv(folder / "cleaned_data.csv")
    catalog = pd.read_csv(folder / "attraction_catalog.csv")

    results, n_users = evaluate(data)
    print(f"Users tested: {n_users}")
    print(results.round(3).to_string(index=False))
    results.to_csv("recommendation_results.csv", index=False)

    model = build(data)
    user = data["UserId"].value_counts().index[0]
    print(f"\nExample for user {user}:")
    print(model["names"].loc[recommend(model, user)].to_string(index=False))
    print("\nSimilar to Sanur Beach:")
    print(similar_attractions(catalog, "Sanur Beach").to_string(index=False))