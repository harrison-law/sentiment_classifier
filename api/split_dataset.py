import io
from pathlib import Path

import pandas as pd
import requests

from api.labels import LABEL_ORDER, to_text_labels
from api.sentiment_eval import SPLITS, split_path

REPO = Path(__file__).resolve().parent.parent

# Columns written to the split files (those missing from the dataset are skipped).
SPLIT_COLUMNS = ["comment_id", "text", "polarity", "updated_at"]


def load_csv(path):
    """
    Read a CSV from a local path or an http(s) URL.

    Args:
        path (str or Path): A URL, or a path relative to the current folder or, if it does
            not exist there, to the sentiment_classifier folder.

    Returns:
        pd.DataFrame: The contents of the CSV.
    """
    if str(path).startswith(("http://", "https://")):
        resp = requests.get(path, timeout=60)  # follows GitHub's redirect to the file
        resp.raise_for_status()
        return pd.read_csv(io.BytesIO(resp.content))
    path = Path(path)
    return pd.read_csv(path if path.is_absolute() or path.exists() else REPO / path)


def split_dataset(df, val_frac=0.1, test_frac=0.2, gap=pd.Timedelta(0)):
    """
    Chronological train/validate/test split of a dataset.

    Args:
        df (pd.DataFrame): The input DataFrame to split.
        val_frac (float): Fraction of the dataset to use for validation.
        test_frac (float): Fraction of the dataset to use for testing.
        gap (pd.Timedelta, optional): Time span dropped just before the val and test
            boundaries (by 'updated_at') to avoid data leakage between splits.

    Returns:
        tuple: Three DataFrames corresponding to the training, validation, and test sets.
    """

    if df['updated_at'].isna().any():
        raise ValueError("The 'updated_at' column contains missing timestamps.")
    if not 0 < val_frac + test_frac < 1:
        raise ValueError("The sum of val_frac and test_frac must be between 0 and 1.")
    
    df = df.copy()
    df['updated_at'] = pd.to_datetime(df['updated_at'])
    if df['updated_at'].isna().any():
        raise ValueError("The 'updated_at' column contains invalid timestamps.")
    df = df.sort_values('updated_at', kind='stable').reset_index(drop=True)

    n = len(df)
    # Pick cutoffs from row positions, then split on the timestamp VALUE,
    # so rows sharing a timestamp can never straddle a boundary.
    val_start = df['updated_at'].iloc[int(n * (1 - val_frac - test_frac))]
    test_start = df['updated_at'].iloc[int(n * (1 - test_frac))]

    t = df['updated_at']
    train = df[t < val_start - gap]
    val = df[(t >= val_start) & (t < test_start - gap)]
    test = df[t >= test_start]

    if min(len(train), len(val), len(test)) == 0:
        raise ValueError("A split is empty; too many ties or too little data")
    assert train['updated_at'].max() < val['updated_at'].min() <= val['updated_at'].max() < test['updated_at'].min()
    return train, val, test


def create_splits(dataset_path, splits_dir, val_frac=0.1, test_frac=0.2, gap=pd.Timedelta(0), force=False):
    """
    Split a labeled dataset with split_dataset and save train.csv, val.csv and test.csv,
    with text labels.

    Args:
        dataset_path (str or Path): Labeled CSV (path or URL, see load_csv) with 'text',
            'polarity' and 'updated_at' columns.
        splits_dir (str or Path): Folder for the split files. Created if needed.
        val_frac, test_frac, gap: See split_dataset.
        force (bool): Replace existing split files.

    Returns:
        dict: The saved DataFrames, by split name ("train", "val" and "test").

    Raises:
        FileExistsError: If any of the split files already exists and force is False.
    """
    existing = [str(split_path(splits_dir, name)) for name in SPLITS if split_path(splits_dir, name).exists()]
    if existing and not force:
        raise FileExistsError(f"Split files already exist: {existing}")

    df = load_csv(dataset_path)
    df["polarity"] = to_text_labels(df["polarity"])
    columns = [column for column in SPLIT_COLUMNS if column in df.columns]
    parts = split_dataset(df, val_frac=val_frac, test_frac=test_frac, gap=gap)
    splits = {name: part[columns] for name, part in zip(SPLITS, parts)}

    Path(splits_dir).mkdir(parents=True, exist_ok=True)
    for name, split_df in splits.items():
        split_df.to_csv(split_path(splits_dir, name), index=False)
    return splits


def describe_split(name, split_df):
    """Return one line with the number of rows of a split, in total and per label."""
    counts = split_df["polarity"].value_counts().reindex(LABEL_ORDER, fill_value=0).to_dict()
    return f"{name}: {len(split_df)} rows {counts}"
