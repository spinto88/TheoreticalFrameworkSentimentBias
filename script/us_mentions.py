"""Write the US mention counts in a layout the package reads directly.

``data/DataUS/data<year>.csv`` has one row per outlet, with the counts in
``<candidate>_<sentiment>`` columns next to the Media Bias / Fact Check
rating. This script rewrites the counts alone as ``data/DataUS/mentions<year>.csv``,
one row per (outlet, candidate) pair:

    outlet,subject,negative,neutral,positive

so that ``sb.read_csv("data/DataUS/mentions2024.csv")`` returns the mention
tensor with no reshaping. The original files are left untouched; the MB/FC
labels are still read from them.

Usage (from any directory, with the virtual environment activated):

    python script/us_mentions.py
"""

import argparse

import numpy as np
import pandas as pd

import sentiment_bias as sb
from us_common import DATA_DIR, SENTIMENTS, YEARS


def mentions(year: int) -> pd.DataFrame:
    """Counts of ``data<year>.csv`` as one row per (outlet, candidate) pair."""
    df = pd.read_csv(DATA_DIR / f"data{year}.csv").rename(columns={"page_name": "outlet"})
    count_columns = [c for c in df.columns if c.rsplit("_", 1)[-1] in SENTIMENTS]
    long = df.melt(id_vars="outlet", value_vars=count_columns, value_name="count")
    long[["subject", "sentiment"]] = long["variable"].str.rsplit("_", n=1, expand=True)
    wide = long.pivot_table(index=["outlet", "subject"], columns="sentiment", values="count",
                            aggfunc="sum", fill_value=0)
    return wide[list(SENTIMENTS)].astype(int).reset_index().rename_axis(columns=None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()
    for year in YEARS:
        table = mentions(year)
        path = DATA_DIR / f"mentions{year}.csv"
        table.to_csv(path, index=False)
        tensor = sb.read_csv(path)
        print(f"{path.name}: {tensor.n_outlets} outlets x {tensor.n_subjects} candidates,"
              f" {tensor.n_mentions} mentions")
        assert np.array_equal(tensor.counts, sb.from_wide(table).counts)


if __name__ == "__main__":
    main()
