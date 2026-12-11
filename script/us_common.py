"""Datos y constantes compartidos por los scripts de EE.UU. (2016, 2020, 2024).

Lee ``data/DataUS/data<año>.csv``: una fila por medio, columnas
``<candidato>_<sentimiento>`` más la clasificación de Media Bias / Fact
Check. El medio de referencia para el signo (Breitbart, presente los tres
años) queda con z > 0, de modo que los candidatos republicanos tienen a > 0
y los demócratas a < 0.
"""

from pathlib import Path

import pandas as pd

import sentiment_bias as sb

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "DataUS"
OUTPUT = ROOT / "script" / "output"
YEARS = (2016, 2020, 2024)

# Con la tolerancia por defecto de fit (1e-6) L-BFGS-B se detiene antes del
# óptimo y los restarts difieren levemente; con 1e-14 coinciden (|Δz| < 1e-6).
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
    """Tensor de menciones y tabla MB/FC (indexada por medio) de un año."""
    df = pd.read_csv(DATA_DIR / f"data{year}.csv").rename(columns={"page_name": "outlet"})
    count_columns = [c for c in df.columns if c.rsplit("_", 1)[-1] in SENTIMENTS]
    long = df.melt(id_vars="outlet", value_vars=count_columns, value_name="amount_of_mentions")
    long[["subject", "mention_type"]] = long["variable"].str.rsplit("_", n=1, expand=True)
    tensor = sb.to_tensor(long[["outlet", "subject", "mention_type", "amount_of_mentions"]])
    mbfc = df.set_index("outlet")[["media_bias", "bias_value"]]
    return tensor, mbfc
