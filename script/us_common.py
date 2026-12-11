"""Data and constants shared by the US scripts (2016, 2020, 2024).

Reads the mention counts from ``data/DataUS/mentions<year>.csv`` (one row
per outlet-candidate pair, read directly by ``sb.read_csv``) and the Media
Bias / Fact Check rating from ``data/DataUS/data<year>.csv`` (one row per
outlet; the original files, from which ``us_mentions.py`` derives the
former). The sign reference outlet (Breitbart, present in all three years) gets z > 0, so
that Republican candidates have a > 0 and Democratic candidates a < 0.
"""

from pathlib import Path

import pandas as pd

import sentiment_bias as sb

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "DataUS"
OUTPUT = ROOT / "script" / "output"
YEARS = (2016, 2020, 2024)

# With fit's default tolerance (1e-6) L-BFGS-B stops short of the optimum and
# the restarts differ slightly; with 1e-14 they agree (|Δz| < 1e-6).
TOL = 1e-14

SIGN_REFERENCE = "Breitbart"
REPUBLICANS = {"Trump", "Pence", "Vance"}
DEMOCRATS = {"Clinton", "Kaine", "Biden", "Kamala", "Walz"}
SENTIMENTS = ("negative", "neutral", "positive")

MARKERS = {
    "far left": "<", "left": "<", "left-center": "<",
    "least biased": "s",
    "right-center": ">", "right": ">", "far right": ">", "extreme right": ">",
}
COLORS = {
    "far left": "darkblue", "left": "blue", "left-center": "lightblue",
    "least biased": "gray",
    "right-center": "lightcoral", "right": "red", "far right": "darkred", "extreme right": "darkred",
}


def load(year: int) -> tuple[sb.MentionTensor, pd.DataFrame]:
    """Mention tensor and MB/FC table (indexed by outlet) for one year."""
    tensor = sb.read_csv(DATA_DIR / f"mentions{year}.csv")
    df = pd.read_csv(DATA_DIR / f"data{year}.csv").rename(columns={"page_name": "outlet"})
    mbfc = df.set_index("outlet")[["media_bias", "bias_value"]]
    return tensor, mbfc
