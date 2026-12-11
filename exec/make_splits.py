"""
Split a labeled dataset into train.csv, val.csv and test.csv, once, with text labels.

Every model is trained and judged on these same files, which keeps comparisons fair.

Example:
    python exec/make_splits.py --input <labeled.csv> --output_dir <splits folder>
"""
import sys
import os
import argparse

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from api.sentiment_eval import split_path
from api.split_dataset import create_splits, describe_split

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Labeled CSV (path or URL) with text, polarity and updated_at columns")
    parser.add_argument("--output_dir", required=True, help="Folder for train.csv, val.csv and test.csv")
    parser.add_argument("--force", action="store_true", help="Replace existing split files")
    return parser.parse_args()

def main():
    args = parse_args()

    # Default split settings, the same as exec/train_model.py, so the rows match models trained with --input.
    try:
        splits = create_splits(args.input, args.output_dir, force=args.force)
    except FileExistsError as error:
        sys.exit(f"{error}\nUse --force to replace them.")

    for name, split_df in splits.items():
        print(f"{describe_split(name, split_df)} -> {split_path(args.output_dir, name)}")

if __name__ == "__main__":
    main()
