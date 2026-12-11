"""Step 3: explore cleaned_data.csv and save charts in the 'charts' folder.

Usage: python step3_eda.py [path/to/cleaned_data.csv]
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save charts to files without opening windows
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "cleaned_data.csv")
CHARTS = Path("charts")
CHARTS.mkdir(exist_ok=True)


def save(filename, title, xlabel="", ylabel=""):
    """Label the current chart, save it and close it."""
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(CHARTS / filename, dpi=120)
    plt.close()


# 1. Where do visitors come from?
continents = df.drop_duplicates("UserId")["Continent"].value_counts()
continents.plot.bar(figsize=(8, 5), rot=0)
save("1_users_by_continent.png", "Users by continent", ylabel="Users")

# 2. Which attraction types are most visited?
by_type = df.groupby("AttractionType")["Rating"].agg(["count", "mean"])
by_type["count"].sort_values().plot.barh(figsize=(9, 6))
save("2_visits_by_type.png", "Visits by attraction type", xlabel="Visits")

# 3. How are ratings spread?
df["Rating"].value_counts().sort_index().plot.bar(figsize=(7, 5), rot=0)
save("3_rating_distribution.png", "Rating distribution", "Rating", "Visits")

# 4. Does visit mode differ by continent? (each row adds up to 100%)
mode_share = pd.crosstab(df["Continent"], df["VisitMode"], normalize="index") * 100
mode_share.plot.barh(stacked=True, figsize=(10, 6))
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
save("4_visit_mode_by_continent.png", "Visit mode by continent", xlabel="% of visits")

# 5. How do visits change over the years?
df["VisitYear"].value_counts().sort_index().plot(marker="o", figsize=(9, 5))
save("5_visits_by_year.png", "Visits per year", "Year", "Visits")

# Numbers behind the charts
print("\nUsers by continent:\n", continents)
print("\nAttraction types:\n", by_type.sort_values("count", ascending=False).round(2))
print("\nVisit mode % by continent:\n", mode_share.round(1))
print("\nAverage rating by visit mode:\n", df.groupby("VisitMode")["Rating"].mean().round(2))