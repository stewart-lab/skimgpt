#!/usr/bin/env python
"""Compile per-year unfiltered kmGPT debug outputs into a single km_hyp.txt.

For each output_<run>_cy<YEAR>/debug/km_with_gpt_*_output.tsv (the unfiltered file,
not the *_filtered.tsv ones), rows are reformatted to match the km_hyp.txt layout:

Date  A Term  A Count  B Term  B Count  AB Count  AB PMIDS  AB Pred Score  AB Pvalue  AB Sort Ratio  Total_count

Usage:
    conda activate kmgpt
    python compile_km_hyp.py <kmgpt_output_dir> [-o OUT_FILE]
"""
import argparse
import glob
import os
import re
import sys

import pandas as pd

COLUMN_MAP = {
    "a_term": "A Term",
    "a_count": "A Count",
    "b_term": "B Term",
    "b_count": "B Count",
    "ab_count": "AB Count",
    "ab_pmid_intersection": "AB PMIDS",
    "ab_pred_score": "AB Pred Score",
    "ab_pvalue": "AB Pvalue",
    "ab_sort_ratio": "AB Sort Ratio",
    "total_count": "Total_count",
}
OUT_COLUMNS = ["Date"] + list(COLUMN_MAP.values())


def find_unfiltered_tsv(debug_dir):
    candidates = [
        f for f in glob.glob(os.path.join(debug_dir, "km_with_gpt_*_output.tsv"))
        if "filtered" not in os.path.basename(f)
    ]
    if len(candidates) != 1:
        raise RuntimeError(f"Expected 1 unfiltered TSV in {debug_dir}, found {candidates}")
    return candidates[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output_dir", help="kmGPT run 'output' folder containing output_*_cy<YEAR> dirs")
    parser.add_argument("-o", "--out", help="Output file (default: <output_dir>/km_hyp.txt)")
    args = parser.parse_args()

    out_file = args.out or os.path.join(args.output_dir, "km_hyp.txt")

    year_dirs = []
    for d in os.listdir(args.output_dir):
        m = re.search(r"_cy(\d{4})$", d)
        if m and os.path.isdir(os.path.join(args.output_dir, d)):
            year_dirs.append((int(m.group(1)), os.path.join(args.output_dir, d)))
    year_dirs.sort()
    if not year_dirs:
        sys.exit(f"No *_cy<YEAR> folders found in {args.output_dir}")

    frames = []
    for year, d in year_dirs:
        tsv = find_unfiltered_tsv(os.path.join(d, "debug"))
        df = pd.read_csv(tsv, sep="\t", dtype=str, keep_default_na=False)
        missing = set(COLUMN_MAP) - set(df.columns)
        if missing:
            raise RuntimeError(f"{tsv} is missing columns: {missing}")
        df = df.rename(columns=COLUMN_MAP)
        df.insert(0, "Date", year)
        frames.append(df[OUT_COLUMNS])
        print(f"{year}: {len(df)} rows from {tsv}")

    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(out_file, sep="\t", index=False)
    print(f"\nWrote {len(combined)} rows ({len(year_dirs)} years) to {out_file}")


if __name__ == "__main__":
    main()
