"""Lógica compartida por los scripts 1D de EE.UU. (2016, 2020, 2024).

Lee ``data/DataUS/data<año>.csv`` (una fila por medio, columnas
``<candidato>_<sentimiento>`` más la clasificación de Media Bias / Fact
Check), ajusta el modelo 1D con la convención del paper y verifica:

    sum_i z_i = 0,   sum_i z_i^2 = 1,   b_j = (1/m) sum_i q_ij,
    a_j^2 = sum_i (q_ij - b_j)^2,

y el signo: el medio de referencia (Breitbart, presente los tres años) queda
con z > 0, de modo que los candidatos republicanos tienen a > 0 y los
demócratas a < 0.
"""

import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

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


def fit(tensor: sb.MentionTensor, restarts: int = 10, seed: int = 0) -> sb.BiasFit:
    """Ajuste 1D con la convención de signo del paper."""
    return sb.fit(
        tensor,
        n_dimensions=1,
        n_restarts=restarts,
        sign_reference_outlet=SIGN_REFERENCE,
        tol=TOL,
        seed=seed,
    )


def check_conventions(result: sb.BiasFit) -> None:
    """Falla con AssertionError si el ajuste no respeta las convenciones."""
    z = result.z["dim_1"]
    a = result.a["dim_1"]
    b = result.b
    q = result.log_odds()

    assert np.isclose(z.sum(), 0, atol=1e-10), f"sum(z) = {z.sum():.3e}"
    assert np.isclose((z**2).sum(), 1, atol=1e-10), f"sum(z^2) = {(z**2).sum():.10f}"
    assert np.allclose(b, q.mean(axis=0), atol=1e-10), "b_j != promedio_i q_ij"
    assert np.allclose(a**2, ((q - b) ** 2).sum(axis=0), atol=1e-10), "a_j^2 != sum_i (q_ij - b_j)^2"

    unknown = set(a.index) - REPUBLICANS - DEMOCRATS
    assert not unknown, f"Candidatos sin partido asignado: {unknown}"
    assert z[SIGN_REFERENCE] > 0, f"z[{SIGN_REFERENCE}] = {z[SIGN_REFERENCE]:+.4f}"
    republicans, democrats = a[a.index.isin(REPUBLICANS)], a[a.index.isin(DEMOCRATS)]
    assert (republicans > 0).all(), f"a republicanos: {republicans.to_dict()}"
    assert (democrats < 0).all(), f"a demócratas: {democrats.to_dict()}"

    print("  Convenciones verificadas:")
    print(f"    sum(z) = {z.sum():+.1e}   sum(z^2) = {(z**2).sum():.10f}"
          f"   max|b - <q>_i| = {np.abs(b - q.mean(axis=0)).max():.1e}")
    print(f"    z[{SIGN_REFERENCE}] = {z[SIGN_REFERENCE]:+.4f}")
    print(f"    a = {a.round(3).to_dict()}")
    print(f"    b = {b.round(3).to_dict()}")


def fit_year(year: int, restarts: int = 10, seed: int = 0) -> tuple[sb.BiasFit, pd.DataFrame]:
    """Carga, ajusta y verifica un año. Devuelve el ajuste y la tabla MB/FC."""
    tensor, mbfc = load(year)
    print(f"{year}: {tensor.n_outlets} medios x {tensor.n_subjects} candidatos, {tensor.n_mentions} menciones")
    result = fit(tensor, restarts, seed)
    print(f"  Rango de pérdidas entre restarts: {np.ptp(result.losses):.2e}")
    check_conventions(result)
    return result, mbfc


def bar_panel(values, labels, colors, ylabel, figsize, label_size, ylabel_size, path):
    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    ax.bar(range(len(values)), values, color=colors, linewidth=0.75, edgecolor="k")
    ax.set_xticks(range(len(values)), labels, rotation=90, size=label_size)
    ax.axhline(0.0, color="grey", linewidth=0.75, alpha=0.75)
    ax.set_ylabel(ylabel, size=ylabel_size, rotation=0, labelpad=8)
    ax.grid(True, alpha=0.15)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


COMPOSE_TEMPLATE = r"""
\documentclass[border=0pt]{standalone}
\usepackage{graphicx}
\begin{document}
\begin{tabular}{@{}c@{}}
  \includegraphics[width=576bp]{top.pdf} \\[4.8bp]
  \includegraphics[width=288bp]{bottom_left.pdf}%
  \includegraphics[width=288bp]{bottom_right.pdf}
\end{tabular}
\end{document}
"""


def compose_panels(top: Path, bottom_left: Path, bottom_right: Path, path: Path) -> None:
    """Arma la figura compuesta como en el paper, con pdflatex (sigue vectorial)."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for src, name in [(top, "top.pdf"), (bottom_left, "bottom_left.pdf"), (bottom_right, "bottom_right.pdf")]:
            shutil.copy(src, tmp / name)
        (tmp / "figure.tex").write_text(COMPOSE_TEMPLATE)
        run = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "figure.tex"],
            cwd=tmp, capture_output=True, text=True,
        )
        if run.returncode != 0:
            raise SystemExit(f"pdflatex falló:\n{run.stdout[-2000:]}")
        shutil.copy(tmp / "figure.pdf", path)


def plot_parameters(result: sb.BiasFit, outdir: Path, name: str) -> Path:
    """Figura de parámetros (z arriba, a y b abajo): tres paneles y la compuesta.

    Guarda ``<name>_top.pdf``, ``<name>_bottom_left.pdf``,
    ``<name>_bottom_right.pdf`` y ``<name>.pdf``.
    """
    z = result.z["dim_1"].sort_values()
    a = result.a["dim_1"].sort_values()
    b = result.b[a.index]  # mismo orden que a, para que los paneles de abajo compartan eje

    # Escala de color simétrica según el máximo de cada panel: el blanco cae en cero.
    zmax, amax = np.abs(z).max(), np.abs(a).max()
    panels = [outdir / f"{name}_{p}.pdf" for p in ("top", "bottom_left", "bottom_right")]
    bar_panel(z.to_numpy(), z.index, plt.cm.bwr(plt.Normalize(-zmax, zmax)(z.to_numpy())),
          "z", (8, 3.5), 10, 24, panels[0])
    bar_panel(a.to_numpy(), a.index, plt.cm.bwr(plt.Normalize(-amax, amax)(a.to_numpy())),
          "a", (3, 2), 8, 16, panels[1])
    bar_panel(b.to_numpy(), b.index, "lightgray", "b", (3, 2), 8, 16, panels[2])
    compose_panels(*panels, outdir / f"{name}.pdf")
    return outdir / f"{name}.pdf"


def plot_mbfc(result: sb.BiasFit, mbfc: pd.DataFrame, outdir: Path, name: str) -> float:
    """Dispersión de z contra el sesgo MB/FC. Devuelve la Spearman."""
    table = mbfc.join(result.z["dim_1"].rename("z")).dropna(subset=["bias_value"])
    unknown = set(table["media_bias"]) - set(MARKERS)
    assert not unknown, f"Etiquetas MB/FC sin estilo asignado: {unknown}"
    dropped = sorted(set(mbfc.index) - set(table.index))
    rho = spearmanr(table["z"], table["bias_value"]).statistic
    print(f"  MB/FC: {len(table)} medios con bias_value (sin dato: {', '.join(dropped) or 'ninguno'})")
    print(f"  Spearman(z, MB/FC) = {rho:.4f}")

    fig, ax = plt.subplots(figsize=(5, 3), dpi=300)
    for label, group in table.groupby("media_bias"):
        ax.scatter(group["z"], group["bias_value"], marker=MARKERS[label],
                   color=COLORS[label], s=75, alpha=0.65)
    zlim = 1.1 * np.abs(table["z"]).max()
    ax.set_xlim(-zlim, zlim)
    ax.set_ylim(-10, 10)
    ax.set_xlabel("z", size=30, labelpad=-2)
    ax.set_ylabel("MB/FC bias value", size=15)
    ax.tick_params(axis="x", labelsize=10)
    ax.tick_params(axis="y", labelsize=12)
    ax.grid(True, alpha=0.15)
    ax.set_title(f"Spearman coefficient: {rho:.2f}", size=10)
    fig.tight_layout()
    fig.savefig(outdir / f"{name}.pdf")
    plt.close(fig)
    return float(rho)
