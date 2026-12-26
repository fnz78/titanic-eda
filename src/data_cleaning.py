"""Loading, cleaning and feature engineering for the Titanic data."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "train.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "titanic_clean.csv"

COMMON_TITLES = ["Mr", "Mrs", "Miss", "Master"]


def load_data(path: Path = RAW_PATH) -> pd.DataFrame:
    """Read a Titanic CSV file into a DataFrame."""
    return pd.read_csv(path)


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Count and percentage of missing values, for columns that have any."""
    report = pd.DataFrame(
        {"missing": df.isna().sum(), "percent": (df.isna().mean() * 100).round(2)}
    )
    return report[report["missing"] > 0].sort_values("missing", ascending=False)


def extract_title(names: pd.Series) -> pd.Series:
    """Get the title (Mr, Mrs, ...) from names like 'Braund, Mr. Owen'."""
    titles = names.str.extract(r",\s*([^.]+)\.", expand=False).str.strip()
    titles = titles.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    return titles.where(titles.isin(COMMON_TITLES), "Rare")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the data. The input is not modified."""
    clean = df.drop_duplicates().copy()
    clean["Title"] = extract_title(clean["Name"])

    # Age: fill with the median of passengers with the same title and class.
    clean["AgeWasMissing"] = clean["Age"].isna().astype(int)
    group_median = clean.groupby(["Title", "Pclass"])["Age"].transform("median")
    clean["Age"] = clean["Age"].fillna(group_median).fillna(clean["Age"].median())

    # Embarked: very few gaps, so use the most common port.
    clean["Embarked"] = clean["Embarked"].fillna(clean["Embarked"].mode()[0])

    # Cabin: mostly empty, so keep only what it can tell us and drop it.
    clean["HasCabin"] = clean["Cabin"].notna().astype(int)
    clean["Deck"] = clean["Cabin"].str[0].fillna("Unknown")
    clean = clean.drop(columns="Cabin")

    clean["FamilySize"] = clean["SibSp"] + clean["Parch"] + 1
    clean["AgeGroup"] = pd.cut(
        clean["Age"],
        bins=[0, 12, 18, 35, 60, 120],
        labels=["Child", "Teen", "Young adult", "Adult", "Senior"],
    )
    return clean


def save_data(df: pd.DataFrame, path: Path = CLEAN_PATH) -> None:
    """Write the cleaned data to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


if __name__ == "__main__":
    cleaned = clean_data(load_data())
    save_data(cleaned)
    print(f"Saved {len(cleaned)} rows to {CLEAN_PATH.relative_to(ROOT)}")
