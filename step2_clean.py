"""Step 2: clean the tables and join them into one dataset.

Usage: python step2_clean.py            (reads files from ./data)
       python step2_clean.py <folder>   (reads files from another folder)
"""
import sys
from pathlib import Path

import pandas as pd

DATA_DIR = Path(sys.argv[1] if len(sys.argv) > 1 else "data")

# The first 30 attractions use city IDs 1-3, but City.xlsx says those IDs are
# places in Cameroon and Chad. The names and addresses show they are in Indonesia.
ATTRACTION_CITY = {1: "Bali", 2: "Malang", 3: "Yogyakarta"}


def read(name):
    return pd.read_excel(DATA_DIR / f"{name}.xlsx")


def fill_unknown(series):
    """Treat blanks and '-' placeholders as 'Unknown'."""
    return series.fillna("Unknown").replace("-", "Unknown")


# 1. Load
trans, user, item = read("Transaction"), read("User"), read("Item")
city, country, region = read("City"), read("Country"), read("Region")
continent, types, mode = read("Continent"), read("Type"), read("Mode")

# 2. Clean
user["CityId"] = user["CityId"].fillna(0).astype(int)
city["CityName"] = fill_unknown(city["CityName"])
for table, column in [(country, "Country"), (region, "Region"), (continent, "Continent")]:
    table[column] = fill_unknown(table[column])

trans = trans[trans["Rating"].between(1, 5) & trans["VisitMonth"].between(1, 12)]
trans = trans.drop(columns="VisitMode").assign(VisitModeId=trans["VisitMode"])

# 3. Join (left joins keep every transaction)
df = (
    trans.merge(mode, on="VisitModeId", how="left")
    .merge(user, on="UserId", how="left")
    .merge(continent, on="ContinentId", how="left")
    .merge(region[["RegionId", "Region"]], on="RegionId", how="left")
    .merge(country[["CountryId", "Country"]], on="CountryId", how="left")
    .merge(city[["CityId", "CityName"]], on="CityId", how="left")
    .merge(item, on="AttractionId", how="left")
    .merge(types, on="AttractionTypeId", how="left")
)
df = df.rename(columns={"CityName": "UserCity"})
df["AttractionCity"] = df["AttractionCityId"].map(ATTRACTION_CITY)
assert len(df) == len(trans), "A join created duplicate rows"

# 4. Full attraction list (used later for content-based recommendations)
catalog = read("Updated_Item")
type_names = types.set_index("AttractionTypeId")["AttractionType"].to_dict()
# IDs become names; rows that already hold a word (e.g. 'Temple') stay as they are
catalog["AttractionType"] = catalog["AttractionTypeId"].map(
    lambda value: type_names.get(value, value)
)
# Drop the empty "- -" ending left on names whose city is blank
catalog["Attraction"] = catalog["Attraction"].str.replace(r"\s*-\s+-$", "", regex=True)
catalog["HasVisits"] = catalog["AttractionId"].isin(trans["AttractionId"])

# 5. Save
df.to_csv("cleaned_data.csv", index=False)
catalog.to_csv("attraction_catalog.csv", index=False)

print("cleaned_data.csv:", df.shape)
print("attraction_catalog.csv:", catalog.shape)
print("Missing values left:", df.isna().sum()[lambda s: s > 0].to_dict() or "none")
print(df["VisitMode"].value_counts())