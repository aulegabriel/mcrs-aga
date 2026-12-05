"""Dataset loading, validation and splitting (Section 3.6)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CRITERIA = ["Story", "Acting", "Direction", "Visuals"]
REQUIRED = ["UserID", "ItemID", "overall"] + CRITERIA
RATING_MIN, RATING_MAX = 1, 5


def load_dataset(path_or_file):
    """Load the multi-criteria CSV and return (clean_df, report)."""
    df = pd.read_csv(path_or_file)
    df.columns = [c.strip() for c in df.columns]
    lower = {c.lower(): c for c in df.columns}
    rename = {lower[r.lower()]: r for r in REQUIRED if r.lower() in lower}
    df = df.rename(columns=rename)
    missing_cols = [c for c in REQUIRED if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing_cols)}")

    df = df[REQUIRED].copy()
    report = {"rows_loaded": int(len(df))}

    for c in REQUIRED:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    report["missing_values"] = int(df.isna().any(axis=1).sum())
    df = df.dropna()

    rating_cols = ["overall"] + CRITERIA
    invalid = ~df[rating_cols].apply(lambda s: s.between(RATING_MIN, RATING_MAX)).all(axis=1)
    report["invalid_ratings"] = int(invalid.sum())
    df = df[~invalid]

    dup = df.duplicated(subset=["UserID", "ItemID"], keep="first")
    report["duplicates"] = int(dup.sum())
    df = df[~dup]

    df["UserID"] = df["UserID"].astype(np.int64)
    df["ItemID"] = df["ItemID"].astype(np.int64)
    df = df.reset_index(drop=True)

    n_users, n_items = df["UserID"].nunique(), df["ItemID"].nunique()
    report.update({
        "rows_clean": int(len(df)),
        "users": int(n_users),
        "items": int(n_items),
        "sparsity": float(1 - len(df) / (n_users * n_items)) if n_users and n_items else 0.0,
        "means": {c: round(float(df[c].mean()), 3) for c in rating_cols},
    })
    return df, report


def split_dataset(df, test_size=0.2, val_size=0.2, seed=42):
    """80% development / 20% held-out test, then a validation slice of the
    development data for AGA fitness. The test set is never used in optimisation."""
    dev, test = train_test_split(df, test_size=test_size, random_state=seed)
    train, val = train_test_split(dev, test_size=val_size, random_state=seed)
    return (train.reset_index(drop=True), val.reset_index(drop=True),
            test.reset_index(drop=True), dev.reset_index(drop=True))
