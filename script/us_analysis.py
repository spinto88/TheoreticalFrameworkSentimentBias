"""EE.UU. 2016, 2020 y 2024 con el modelo definitivo del paper.

Modelo (1D), con ``sb.fit_neutral(..., outlet_tone=True)``:

    signo        q_ij   = a_j z_i + b_j + v_i     P(+ | evaluativa) = expit(2 q_ij)
    evaluativo   xi_ij  = xi0 + u_i + t_j         P(evaluativa)     = expit(xi_ij)

    z_i  posición ideológica del medio       a_j  posición del candidato
    v_i  tono del medio (igual con todos)    b_j  contexto del candidato
    u_i  propensión evaluativa del medio     t_j  carga evaluativa del candidato

Convenciones (verificadas): sum(z) = 0, sum(z^2) = 1, Breitbart con z > 0,
sum(a) = 0, sum(v) = 0, sum(u) = 0, sum(t) = 0. Con ellas b_j = <q_ij>_i,
v_i = <q_ij - b_j>_j y a_j z_i = q_ij - b_j - v_i. Se verifica además que
los republicanos tengan a > 0 y los demócratas a < 0.

Los parámetros que no son ideológicos se grafican como factores de odds,
todos positivos y con 1 como referencia, en ejes logarítmicos:

    e^{2v_i}, e^{2b_j}   odds positiva/negativa (2q es ese log-odds): tono del
                         medio respecto del promedio y contexto del candidato
    e^{u_i},  e^{t_j}    odds evaluativa/neutra respecto del medio y del
                         candidato promedio

Por año, en ``script/output/us/<año>/``:

    Figure2.pdf           alineación ideológica: z por medio en barras, con a por
                          candidato en un inset
    Figure2_tone.pdf      e^{2v} de cada medio
    Figure2_neutral.pdf   e^{u} de cada medio y e^{t} de cada candidato, en una fila
    FigureS_outlets.pdf   SM, medios: e^{2v} (arriba) y e^{u} (abajo)
    FigureS_candidates.pdf SM, candidatos: e^{2b} y e^{t}
    Figure_u_factual.pdf  e^{u} contra la confiabilidad MB/FC, con la Spearman
    Figure_evaluative.pdf  parámetros del bloque de signo: z, e^{2v}, a y e^{2b}
    Figure_neutral_all.pdf parámetros del bloque evaluativo en una fila: e^{u} y e^{t}
    Figure3.pdf           validación con MB/FC: z contra el sesgo (izquierda) y
                          e^{u} contra la confiabilidad (derecha), con las Spearman
    Figure_z_v.pdf         medios en el plano (z, e^{2v}), coloreados por z
    Figure_a_b.pdf         candidatos en el plano (a, e^{2b}), coloreados por partido
    medios.csv            z, v, u, e^{2v}, e^{u} por medio, con menciones y etiquetas MB/FC
    candidatos.csv        a, b, t, e^{2b}, e^{t} por candidato
    resumen.csv           xi0, log-verosimilitudes, robustez y validación

y ``script/output/us/parametros.md`` con todos los parámetros de los años
corridos. Las figuras del suplementario se copian además, con nombres únicos,
a ``script/output/Supplementary_material/``: FigureS_outlets.pdf y
FigureS_candidates.pdf (2024), FigureS_alignment_<año>.pdf y
FigureS_validation_<año>.pdf (2016 y 2020). Reporta también:

    - robustez ante la inicialización: ``--n-inits`` ajustes de un restart,
      máxima diferencia en z y q con el ajuste de referencia;
    - justificación del tono: cociente de verosimilitud del bloque de signo
      contra el mismo modelo sin v_i (Δp = m - 2).

Uso (desde cualquier directorio, con el virtualenv activado):

    python script/us_analysis.py                 # los tres años
    python script/us_analysis.py --years 2024
"""

import argparse
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from scipy.stats import chi2, spearmanr

import sentiment_bias as sb
from us_common import (
    COLORS,
    DATA_DIR,
    DEMOCRATS,
    MARKERS,
    OUTPUT,
    REPUBLICANS,
    SIGN_REFERENCE,
    TOL,
    YEARS,
    load,
)

OUTDIR = OUTPUT / "us"
# Copia de las figuras del suplementario con nombres únicos, como en la carpeta
# Supplementary_material del proyecto de Overleaf.
SM_DIR = OUTPUT / "Supplementary_material"
PAPER_YEAR = 2024

# Medios que se rotulan en el plano (z, v): LABELS_PER_SIDE de cada lado de
# z = 0, empezando por los extremos y siguiendo por REPRESENTATIVE (si están
# en el año) y por los de más menciones.
REPRESENTATIVE = ["Breitbart", "nytimes", "FoxNews", "politifact"]
LABELS_PER_SIDE = 4
CANDIDATE_NAMES = {"Kamala": "Harris"}  # en los datos, Kamala Harris figura como "Kamala"
PARTY_COLORS = {**{c: "red" for c in REPUBLICANS}, **{c: "blue" for c in DEMOCRATS}}


def fit(tensor: sb.MentionTensor, restarts: int, seed: int, outlet_tone: bool = True) -> sb.NeutralFit:
    """El modelo del paper: 1D, neutros, tono por medio, Breitbart con z > 0."""
    return sb.fit_neutral(
        tensor, n_dimensions=1, n_restarts=restarts, sign_reference_outlet=SIGN_REFERENCE,
        tol=TOL, seed=seed, outlet_tone=outlet_tone,
    )


def check_conventions(result: sb.NeutralFit) -> None:
    """Falla con AssertionError si el ajuste no respeta las convenciones del paper."""
    z, a, b, v = result.z["dim_1"], result.a["dim_1"], result.b, result.v
    q = result.log_odds()
    assert np.isclose(z.sum(), 0, atol=1e-10), f"sum(z) = {z.sum():.3e}"
    assert np.isclose((z**2).sum(), 1, atol=1e-10), f"sum(z^2) = {(z**2).sum():.10f}"
    assert np.isclose(a.sum(), 0, atol=1e-10), f"sum(a) = {a.sum():.3e}"
    assert np.isclose(v.sum(), 0, atol=1e-10), f"sum(v) = {v.sum():.3e}"
    assert np.isclose(result.u.sum(), 0, atol=1e-10), f"sum(u) = {result.u.sum():.3e}"
    assert np.isclose(result.t.sum(), 0, atol=1e-10), f"sum(t) = {result.t.sum():.3e}"
    assert np.allclose(b, q.mean(axis=0), atol=1e-10), "b_j != <q_ij>_i"
    assert np.allclose(v, (q - b).mean(axis=1), atol=1e-10), "v_i != <q_ij - b_j>_j"
    assert np.allclose(q.sub(b, axis=1).sub(v, axis=0), np.outer(z, a), atol=1e-10), "q - b - v != z a"
    assert z[SIGN_REFERENCE] > 0, f"z[{SIGN_REFERENCE}] = {z[SIGN_REFERENCE]:+.4f}"
    republicans, democrats = a[a.index.isin(REPUBLICANS)], a[a.index.isin(DEMOCRATS)]
    unknown = set(a.index) - REPUBLICANS - DEMOCRATS
    assert not unknown, f"Candidatos sin partido asignado: {unknown}"
    assert (republicans > 0).all() and (democrats < 0).all(), f"a = {a.to_dict()}"
    print("  Convenciones verificadas: sum(z) = sum(a) = sum(v) = sum(u) = sum(t) = 0, sum(z^2) = 1,"
          f" z[{SIGN_REFERENCE}] > 0, a(R) > 0 > a(D)")


def initialization_check(tensor, reference: sb.NeutralFit, n_inits: int) -> tuple[float, float]:
    """Máxima diferencia en z y q entre ``n_inits`` ajustes de un restart y la referencia."""
    fits = [fit(tensor, restarts=1, seed=1000 + s) for s in range(n_inits)]
    dz = max(np.abs(f.z.to_numpy() - reference.z.to_numpy()).max() for f in fits)
    dq = max(np.abs(f.log_odds().to_numpy() - reference.log_odds().to_numpy()).max() for f in fits)
    return float(dz), float(dq)


ODDS_TICKS = [1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4, 8, 16]
FINE_ODDS_TICKS = [0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.1, 1.25, 1.5, 2]


def odds_label(x: float, _=None) -> str:
    """Factores menores que 1 como fracción si son potencias de 2 (1/4), el resto decimal."""
    if x < 1 and np.isclose(np.log2(1 / x) % 1, 0):
        return f"1/{round(1 / x)}"
    return f"{x:g}"


def odds_axis(axis, limits) -> None:
    """Eje logarítmico de odds: potencias de 2 o, si el rango es chico, marcas más finas."""
    low, high = limits
    ticks = [x for x in ODDS_TICKS if low <= x <= high]
    if len(ticks) < 3:
        ticks = [x for x in FINE_ODDS_TICKS if low <= x <= high]
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(odds_label))
    axis.set_minor_locator(NullLocator())


def odds_limits(odds, margin: float = 1.15) -> tuple[float, float]:
    """Límites de un eje de odds que incluyen el 1 y todos los valores, con un margen multiplicativo."""
    return min(np.min(odds), 1) / margin, max(np.max(odds), 1) * margin


def odds_bars(ax, log_values: pd.Series, label: str, cmap, size: float, factor: float = 1.0) -> None:
    """Barras de exp(factor * log_values) sobre un eje logarítmico, saliendo de 1.

    El color sigue la escala simétrica del parámetro, centrada en 1 (= 0 en
    log). ``factor`` es 2 para v y b, cuyos odds positiva/negativa son e^{2v}
    y e^{2b}, y 1 para u y t.
    """
    values = log_values.sort_values()
    odds = np.exp(factor * values.to_numpy())
    vmax = np.abs(values).max()
    ax.bar(range(len(values)), odds - 1, bottom=1, linewidth=0.6, edgecolor="k",
           color=cmap(plt.Normalize(-vmax, vmax)(values.to_numpy())))
    ax.set_yscale("log")
    limits = odds_limits(odds)
    ax.set_ylim(*limits)
    odds_axis(ax.yaxis, limits)
    ax.set_xticks(range(len(values)), values.index, rotation=90, size=size)
    ax.set_xlim(-0.6, len(values) - 0.4)
    ax.axhline(1.0, color="k", linewidth=0.6)
    set_odds_label(ax, label)
    ax.tick_params(axis="y", labelsize=9)
    ax.grid(True, axis="y", alpha=0.2)
    ax.set_axisbelow(True)


def set_odds_label(ax, label: str) -> None:
    """Sólo la fórmula va horizontal; con nombre ("Tone ($e^{2v_i}$)") va vertical."""
    if label.startswith("$"):
        ax.set_ylabel(label, size=14, rotation=0, labelpad=16)
    else:
        ax.set_ylabel(label, size=11)


def plot_tone(result: sb.NeutralFit, path: Path) -> None:
    """e^{2v_i}: cuántas veces más (o menos) positivas que negativas que el medio promedio."""
    fig, ax = plt.subplots(figsize=(8, 3.5), dpi=300)
    odds_bars(ax, result.v, r"$e^{2v_i}$", plt.cm.RdYlGn, 9 if len(result.v) > 30 else 10, factor=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_neutral(result: sb.NeutralFit, path: Path) -> None:
    """e^{u_i} de cada medio (izquierda) y e^{t_j} de cada candidato (derecha), en una fila."""
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(7, 2.8), dpi=300, gridspec_kw={"width_ratios": [len(result.u), 3 * len(result.t)]},
    )
    odds_bars(left, result.u, r"$e^{u_i}$", plt.cm.PuOr, 7)
    odds_bars(right, result.t.rename(CANDIDATE_NAMES), r"$e^{t_j}$", plt.cm.PuOr, 8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_factual(result: sb.NeutralFit, raw: pd.DataFrame, path: Path) -> tuple[float, int]:
    """e^{u_i} contra la confiabilidad MB/FC (0 = muy confiable, 10 = nada). Devuelve Spearman y n."""
    fig, ax = plt.subplots(figsize=(5, 3.2), dpi=300)
    rho, n = scatter_mbfc(ax, result.u, raw, "factual_value", r"Odds valenced/neutral ($e^{u_i}$)",
                          "MB/FC factual value", (-0.4, 10.4), log_odds=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return rho, n


def bars(ax, values: pd.Series, label: str, cmap, size: float) -> None:
    """Barras ordenadas con escala de color simétrica en cero."""
    values = values.sort_values()
    vmax = np.abs(values).max()
    ax.bar(range(len(values)), values.to_numpy(), linewidth=0.6, edgecolor="k",
           color=cmap(plt.Normalize(-vmax, vmax)(values.to_numpy())))
    ax.set_xticks(range(len(values)), values.index, rotation=90, size=size)
    ax.set_xlim(-0.6, len(values) - 0.4)
    ax.axhline(0.0, color="grey", linewidth=0.75, alpha=0.75)
    ax.set_ylabel(label, size=16, rotation=0, labelpad=10)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(True, alpha=0.15)


def scatter_mbfc(ax, x: pd.Series, raw: pd.DataFrame, column: str, xlabel: str, ylabel: str, ylim,
                 log_odds: bool = False) -> tuple[float, int]:
    """x contra una columna de MB/FC, con el estilo de la Figura 3. Devuelve la Spearman y n.

    Con ``log_odds``, ``x`` es un log-odds y se grafica e^x en un eje
    logarítmico centrado en 1; la Spearman no cambia, porque exp es monótona.
    """
    table = raw[["media_bias", column]].join(x.rename("x"), how="inner").dropna(subset=[column])
    rho = spearmanr(table["x"], table[column]).statistic
    values = np.exp(table["x"]) if log_odds else table["x"]
    for label, group in table.groupby("media_bias"):
        ax.scatter(values[group.index], group[column], marker=MARKERS[label], color=COLORS[label],
                   s=55, alpha=0.65)
    lim = 1.1 * np.abs(table["x"]).max()
    if log_odds:
        ax.set_xscale("log")
        limits = odds_limits(values, 1.2)
        ax.set_xlim(*limits)
        odds_axis(ax.xaxis, limits)
        ax.axvline(1.0, color="grey", linewidth=0.75, alpha=0.75)
    else:
        ax.set_xlim(-lim, lim)
    ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel, size=12)
    ax.set_ylabel(ylabel, size=12)
    ax.tick_params(labelsize=11)
    ax.grid(True, alpha=0.15)
    ax.set_title(f"Spearman: {rho:.2f}", size=11)
    return float(rho), len(table)


def tag(ax, letter: str) -> None:
    ax.text(-0.02, 1.04, f"({letter})", transform=ax.transAxes, size=11, fontweight="bold", ha="right")


def plot_evaluative_composite(result: sb.NeutralFit, raw: pd.DataFrame, year: int, path: Path) -> None:
    """Bloque de signo: z y e^{2v} por medio (filas de barras), a y e^{2b} por candidato abajo."""
    m = len(result.z)
    label_size = 7 if m > 30 else 8
    fig = plt.figure(figsize=(8.5, 9.5), dpi=300)
    grid = fig.add_gridspec(3, 4, height_ratios=[1.25, 1.25, 1.0], hspace=0.95, wspace=1.1)
    ax_z, ax_v = fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, :])
    ax_a, ax_b = fig.add_subplot(grid[2, :2]), fig.add_subplot(grid[2, 2:])
    bars(ax_z, result.z["dim_1"], "z", plt.cm.bwr, label_size)
    odds_bars(ax_v, result.v, r"$e^{2v}$", plt.cm.RdYlGn, label_size, factor=2)
    order = result.a["dim_1"].sort_values().index
    names = [CANDIDATE_NAMES.get(s, s) for s in order]
    amax = np.abs(result.a["dim_1"]).max()
    ax_a.bar(range(len(order)), result.a["dim_1"][order], linewidth=0.6, edgecolor="k",
             color=plt.cm.bwr(plt.Normalize(-amax, amax)(result.a["dim_1"][order].to_numpy())))
    ax_a.set_xticks(range(len(order)), names, rotation=90, size=8)
    ax_a.axhline(0.0, color="grey", linewidth=0.75, alpha=0.75)
    ax_a.set_ylabel("a", size=16, rotation=0, labelpad=10)
    ax_a.tick_params(axis="y", labelsize=8)
    ax_a.grid(True, alpha=0.15)
    plot_context(ax_b, result)
    for ax, letter in zip([ax_z, ax_v, ax_a, ax_b], "abcd"):
        tag(ax, letter)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_context(ax, result: sb.NeutralFit) -> None:
    """e^{2b_j}: odds positiva/negativa del medio promedio con cada candidato, en barras desde 1."""
    b = result.b[result.a["dim_1"].sort_values().index]
    odds = np.exp(2 * b.to_numpy())
    ax.bar(range(len(b)), odds - 1, bottom=1, linewidth=0.6, edgecolor="k", color="lightgray")
    ax.set_yscale("log")
    limits = odds_limits(odds, 1.3)
    ax.set_ylim(*limits)
    odds_axis(ax.yaxis, limits)
    ax.set_xticks(range(len(b)), [CANDIDATE_NAMES.get(s, s) for s in b.index], rotation=90, size=8)
    ax.axhline(1.0, color="k", linewidth=0.6)
    ax.set_ylabel(r"$e^{2b_j}$", size=14, rotation=0, labelpad=14)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(True, axis="y", alpha=0.2)


def plot_neutral_composite(result: sb.NeutralFit, raw: pd.DataFrame, year: int, path: Path) -> None:
    """Bloque evaluativo en una fila: e^{u} por medio (izquierda) y e^{t} por candidato (derecha)."""
    m = len(result.u)
    # Ejes ubicados en pulgadas: t es un cuadrado de lado `side` y u tiene la
    # misma altura, así que los bordes superior e inferior coinciden.
    side, width_u, gap = 2.3, 5.4, 0.8
    left, bottom, top, right = 0.55, 1.1, 0.08, 0.05
    fig_w, fig_h = left + width_u + gap + side + right, bottom + side + top
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)
    ax_u = fig.add_axes([left / fig_w, bottom / fig_h, width_u / fig_w, side / fig_h])
    ax_t = fig.add_axes([(left + width_u + gap) / fig_w, bottom / fig_h, side / fig_w, side / fig_h])
    odds_bars(ax_u, result.u, r"$e^{u}$", plt.cm.PuOr, 5.5 if m > 30 else 7)
    # Los medios están ordenados por u: hacia la derecha, más evaluativos
    # (menos menciones neutras). La esquina superior izquierda queda libre.
    ax_u.annotate("", xy=(0.36, 0.80), xytext=(0.03, 0.80), xycoords="axes fraction",
                  arrowprops=dict(arrowstyle="-|>", color="k", linewidth=1.0, mutation_scale=10))
    ax_u.text(0.03, 0.86, "More valenced", transform=ax_u.transAxes, size=8, va="bottom", ha="left")
    ax_u.text(0.03, 0.74, "(fewer neutral mentions)", transform=ax_u.transAxes, size=6.5,
              va="top", ha="left", color="0.3")
    odds_bars(ax_t, result.t.rename(CANDIDATE_NAMES), r"$e^{t}$", plt.cm.PuOr, 9)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_validation(result: sb.NeutralFit, raw: pd.DataFrame, year: int, path: Path) -> float:
    """Fig. 3, validación con MB/FC: z contra el sesgo y e^{u} contra la confiabilidad. Devuelve la Spearman de z."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.8), dpi=300)
    rho, _ = scatter_mbfc(left, result.z["dim_1"], raw, "bias_value",
                          "Ideological position ($z_i$)", "MB/FC bias value", (-10.6, 10.6))
    scatter_mbfc(right, result.u, raw, "factual_value",
                 r"Odds valenced/neutral ($e^{u_i}$)", "MB/FC factual value", (-0.4, 10.4), log_odds=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return rho


def validation_stats(result: sb.NeutralFit, plain: sb.NeutralFit, raw: pd.DataFrame) -> dict[str, float]:
    """Números de la validación con MB/FC que cita el texto, además de las Spearman de la Fig. 3.

    - z sin tono: Spearman con el sesgo del mismo modelo sin v_i;
    - e^{u} contra la confiabilidad, por separado entre los medios con sesgo
      MB/FC negativo (izquierda) y no negativo (derecha y centro);
    - confiabilidad contra |sesgo|, la asociación que impide separar ambas;
    - e^{u} medio (geométrico) por categoría de confiabilidad MB/FC.
    """
    table = raw[["bias_value", "factual_value", "factual_reporting"]].join(
        pd.DataFrame({"z": result.z["dim_1"], "z_plain": plain.z["dim_1"], "u": result.u}), how="inner")
    bias = table.dropna(subset=["bias_value"])
    factual = table.dropna(subset=["factual_value"])
    both = table.dropna(subset=["bias_value", "factual_value"])
    left, right = factual[factual["bias_value"] < 0], factual[factual["bias_value"] >= 0]
    stats = {
        "n_bias": len(bias),
        "spearman_z_mbfc_sin_tono": spearmanr(bias["z_plain"], bias["bias_value"]).statistic,
        "n_factual": len(factual),
        "spearman_u_factual_izquierda": spearmanr(left["u"], left["factual_value"]).statistic,
        "n_factual_izquierda": len(left),
        "spearman_u_factual_derecha": spearmanr(right["u"], right["factual_value"]).statistic,
        "n_factual_derecha": len(right),
        "spearman_factual_abs_bias": spearmanr(both["factual_value"], both["bias_value"].abs()).statistic,
    }
    for category, group in table.dropna(subset=["factual_reporting"]).groupby("factual_reporting"):
        stats[f"e^u_medio_{category.replace(' ', '_')}"] = float(np.exp(group["u"].mean()))
        stats[f"n_{category.replace(' ', '_')}"] = len(group)
    return stats


def outlets_to_label(result: sb.NeutralFit, tensor: sb.MentionTensor, per_side: int = LABELS_PER_SIDE) -> list[str]:
    """Medios a rotular en el plano (z, v): ``per_side`` con z < 0 y otros tantos con z > 0.

    En cada lado, primero los extremos (el z más extremo, el tono más alto y el
    más bajo), después los de REPRESENTATIVE presentes y por último los de más
    menciones.
    """
    z, v = result.z["dim_1"], result.v
    mentions = pd.Series(tensor.counts.sum(axis=(1, 2)), index=tensor.outlets)
    chosen = []
    for side in (z[z < 0].index, z[z >= 0].index):
        if len(side) == 0:
            continue
        zs, vs = z[side], v[side]
        extremes = [zs.abs().idxmax(), vs.idxmax(), vs.idxmin()]
        representative = [o for o in REPRESENTATIVE if o in side]
        by_mentions = list(mentions[side].sort_values(ascending=False).index)
        chosen += list(dict.fromkeys(extremes + representative + by_mentions))[:per_side]
    return chosen


def separate_labels(fig, texts, step: float = 0.5, iterations: int = 400) -> None:
    """Corre verticalmente, de a poco, las etiquetas que se superponen entre sí."""
    renderer = fig.canvas.get_renderer()
    for _ in range(iterations):
        boxes = [t.get_window_extent(renderer).expanded(1.0, 1.15) for t in texts]
        moved = False
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                if boxes[i].overlaps(boxes[j]):
                    upper, lower = (i, j) if boxes[i].y0 >= boxes[j].y0 else (j, i)
                    for k, sign in [(upper, 1), (lower, -1)]:
                        x, y = texts[k].xyann
                        texts[k].xyann = (x, y + sign * step)
                    moved = True
        if not moved:
            break


def plot_z_v(result: sb.NeutralFit, tensor: sb.MentionTensor, year: int, path: Path) -> None:
    """Medios en el plano (z, v): posición ideológica contra tono, coloreados por z."""
    z, v = result.z["dim_1"], result.v
    zmax = np.abs(z).max()
    fig, ax = plt.subplots(figsize=(6.0, 4.4), dpi=300)
    ax.axhline(0, color="grey", linewidth=0.75, alpha=0.75)
    ax.axvline(0, color="grey", linewidth=0.75, alpha=0.75)
    v = np.exp(2 * v)  # odds positiva/negativa respecto del medio promedio
    ax.scatter(z, v, c=plt.cm.bwr(plt.Normalize(-zmax, zmax)(z.to_numpy())), s=40,
               edgecolor="k", linewidth=0.5, zorder=3)
    ax.set_xlim(-1.9 * zmax, 1.9 * zmax)  # margen para los nombres hacia afuera
    ax.set_yscale("log")
    limits = odds_limits(v, 1.25)
    ax.set_ylim(*limits)
    odds_axis(ax.yaxis, limits)
    ax.set_xlabel("Ideological position ($z_i$)", size=11)
    ax.set_ylabel(r"Outlet tone ($e^{2v_i}$)", size=11)
    ax.grid(True, alpha=0.15)
    fig.tight_layout()
    texts = []
    for name in outlets_to_label(result, tensor):
        outward = 1 if z[name] >= 0 else -1  # el nombre hacia afuera del gráfico
        texts.append(ax.annotate(
            name, (z[name], v[name]), xytext=(outward * 5, 0), textcoords="offset points",
            ha="left" if outward > 0 else "right", va="center", size=9,
        ))
    separate_labels(fig, texts)
    fig.savefig(path)
    plt.close(fig)


def plot_figure2(result: sb.NeutralFit, path: Path) -> None:
    """Fig. 2, alineación ideológica: z por medio en barras y, en un inset, a por candidato.

    Con los medios ordenados por z, la esquina inferior derecha (debajo del
    cero, donde las barras son positivas) queda libre. El eje y se extiende
    hacia abajo lo necesario para que el cero quede a ~60 % de la altura y
    el inset entre ahí con los nombres de los candidatos debajo. Barras e
    inset comparten la escala de color: rojo para z > 0 (más favorable a los
    republicanos), azul para z < 0.
    """
    z, a = result.z["dim_1"].sort_values(), result.a["dim_1"].sort_values()
    m = len(z)
    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=300)
    zmax = np.abs(z).max()
    ax.bar(range(m), z.to_numpy(), width=0.8, linewidth=0.5, edgecolor="k",
           color=plt.cm.bwr(plt.Normalize(-zmax, zmax)(z.to_numpy())))
    ax.set_xticks(range(m), z.index, rotation=90, size=8.5 if m > 30 else 10)
    ax.tick_params(axis="x", length=2, pad=2)
    ax.set_xlim(-0.7, m - 0.3)
    ax.axhline(0.0, color="k", linewidth=0.6)
    ax.set_ylabel(r"$z_i$", size=18, rotation=0, labelpad=12)
    ax.tick_params(axis="y", labelsize=11)
    ax.grid(True, axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    top = 1.08 * z.max()
    bottom = min(1.08 * z.min(), -top * 0.60 / 0.40)
    ax.set_ylim(bottom, top)

    zero = -bottom / (top - bottom)  # altura del cero, en fracción de los ejes
    inset = ax.inset_axes([0.635, 0.13, 0.345, zero - 0.17])
    names = [CANDIDATE_NAMES.get(s, s) for s in a.index]
    amax = np.abs(a).max()
    inset.bar(range(len(a)), a.to_numpy(), width=0.7, linewidth=0.5, edgecolor="k",
              color=plt.cm.bwr(plt.Normalize(-amax, amax)(a.to_numpy())))
    inset.axhline(0.0, color="k", linewidth=0.6)
    inset.set_xticks(range(len(a)), names, size=10.5)
    inset.tick_params(axis="x", length=0, pad=3)
    inset.tick_params(axis="y", labelsize=9.5)
    inset.set_ylim(-1.15 * amax, 1.15 * amax)
    inset.set_ylabel(r"$a_j$", size=15, rotation=0, labelpad=10)
    inset.grid(True, axis="y", alpha=0.2)
    inset.set_axisbelow(True)
    inset.set_facecolor("white")
    fig.tight_layout(pad=0.3)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def plot_a_b(result: sb.NeutralFit, year: int, path: Path) -> None:
    """Candidatos en el plano (a, e^{2b}): posición contra contexto, coloreados por partido."""
    a, b = result.a["dim_1"], np.exp(2 * result.b)
    fig, ax = plt.subplots(figsize=(4.2, 3.6), dpi=300)
    ax.axhline(1, color="grey", linewidth=0.75, alpha=0.75)
    ax.axvline(0, color="grey", linewidth=0.75, alpha=0.75)
    for name in a.index:
        ax.scatter(a[name], b[name], color=PARTY_COLORS[name], s=80, marker="s", edgecolor="k", zorder=3)
        ax.annotate(CANDIDATE_NAMES.get(name, name), (a[name], b[name]), xytext=(6, 4),
                    textcoords="offset points", size=9)
    alim = 1.25 * np.abs(a).max()
    ax.set_xlim(-alim, alim)
    ax.set_yscale("log")
    limits = odds_limits(b, 1.5)
    ax.set_ylim(*limits)
    odds_axis(ax.yaxis, limits)
    ax.set_xlabel("Candidate position ($a_j$)", size=11)
    ax.set_ylabel(r"Context ($e^{2b_j}$)", size=11)
    ax.grid(True, alpha=0.15)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_outlet_odds(result: sb.NeutralFit, path: Path) -> None:
    """Fig. del SM, medios: tono e^{2v_i} (arriba) y propensión evaluativa e^{u_i} (abajo), cada uno ordenado."""
    m = len(result.z)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7.2), dpi=300)
    odds_bars(top, result.v, r"Tone ($e^{2v_i}$)", plt.cm.RdYlGn, 8.5 if m > 30 else 10, factor=2)
    odds_bars(bottom, result.u, r"Valence propensity ($e^{u_i}$)", plt.cm.PuOr, 8.5 if m > 30 else 10)
    for ax, letter in zip((top, bottom), "ab"):  # adentro: el nombre del eje y llega hasta arriba
        ax.text(0.01, 0.96, f"({letter})", transform=ax.transAxes, size=11, fontweight="bold", va="top")
    fig.tight_layout(h_pad=1.5)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_subject_odds(result: sb.NeutralFit, path: Path) -> None:
    """Fig. del SM, candidatos: contexto e^{2b_j} (izquierda) y carga evaluativa e^{t_j} (derecha).

    Los candidatos van en el mismo orden en los dos paneles (por a_j), con el
    color de su partido.
    """
    order = result.a["dim_1"].sort_values().index
    names = [CANDIDATE_NAMES.get(s, s) for s in order]
    colors = [PARTY_COLORS[s] for s in order]
    fig, axes = plt.subplots(1, 2, figsize=(7, 3), dpi=300)
    for ax, values, factor, label, letter in [
        (axes[0], result.b, 2, r"Context ($e^{2b_j}$)", "a"),
        (axes[1], result.t, 1, r"Valence load ($e^{t_j}$)", "b"),
    ]:
        odds = np.exp(factor * values[order].to_numpy())
        ax.bar(range(len(order)), odds - 1, bottom=1, width=0.65, linewidth=0.6, edgecolor="k",
               color=colors, alpha=0.75)
        ax.set_yscale("log")
        limits = odds_limits(odds, 1.3)
        ax.set_ylim(*limits)
        odds_axis(ax.yaxis, limits)
        ax.set_xticks(range(len(order)), names, size=10)
        ax.axhline(1.0, color="k", linewidth=0.6)
        set_odds_label(ax, label)
        ax.tick_params(axis="y", labelsize=9)
        ax.grid(True, axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        tag(ax, letter)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def export_supplementary(year: int, outdir: Path) -> None:
    """Copia a SM_DIR las figuras de ``year`` que van al suplementario.

    Del año del paper, las de los parámetros que no entran en el texto
    principal; de los otros años, los análogos de las Figs. 2 y 3.
    """
    SM_DIR.mkdir(parents=True, exist_ok=True)
    if year == PAPER_YEAR:
        names = {"FigureS_outlets.pdf": "FigureS_outlets.pdf", "FigureS_candidates.pdf": "FigureS_candidates.pdf"}
    else:
        names = {"Figure2.pdf": f"FigureS_alignment_{year}.pdf", "Figure3.pdf": f"FigureS_validation_{year}.pdf"}
    for source, target in names.items():
        shutil.copy(outdir / source, SM_DIR / target)


def outlet_table(result: sb.NeutralFit, tensor: sb.MentionTensor, raw: pd.DataFrame) -> pd.DataFrame:
    counts = tensor.counts
    table = pd.DataFrame({
        "z": result.z["dim_1"],
        "v": result.v,
        "u": result.u,
        "e^2v": np.exp(2 * result.v),
        "e^u": np.exp(result.u),
        "menciones": counts.sum(axis=(1, 2)),
        "fraccion_neutras": counts[..., 1].sum(axis=1) / counts.sum(axis=(1, 2)),
    }, index=result.z.index)
    labels = raw[["media_bias", "bias_value", "factual_reporting", "factual_value"]]
    return table.join(labels).sort_values("z")


def subject_table(result: sb.NeutralFit, tensor: sb.MentionTensor) -> pd.DataFrame:
    counts = tensor.counts
    return pd.DataFrame({
        "a": result.a["dim_1"],
        "b": result.b,
        "t": result.t,
        "e^2b": np.exp(2 * result.b),
        "e^t": np.exp(result.t),
        "menciones": counts.sum(axis=(0, 2)),
        "fraccion_neutras": counts[..., 1].sum(axis=0) / counts.sum(axis=(0, 2)),
    }, index=result.a.index).sort_values("a")


def markdown_table(df: pd.DataFrame) -> str:
    """Tabla markdown sin depender de tabulate; floats con tres decimales."""
    def cell(x) -> str:
        if isinstance(x, (float, np.floating)):
            return "" if np.isnan(x) else f"{x:.3f}"
        return str(x)
    header = [df.index.name or ""] + list(df.columns)
    rows = [[str(i)] + [cell(x) for x in row] for i, row in zip(df.index, df.itertuples(index=False))]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def markdown(year: int, summary: dict, outlets: pd.DataFrame, subjects: pd.DataFrame) -> str:
    fmt = markdown_table
    return (
        f"## {year}\n\n"
        f"{summary['medios']} medios x {summary['candidatos']} candidatos, {summary['menciones']} menciones"
        f" ({summary['fraccion_neutras']:.1%} neutras). xi0 = {summary['xi0']:.3f}.\n\n"
        f"### Candidatos\n\n{fmt(subjects)}\n\n"
        f"### Medios (ordenados por z)\n\n"
        f"{fmt(outlets[['z', 'v', 'u', 'e^2v', 'e^u', 'menciones', 'fraccion_neutras', 'media_bias', 'bias_value', 'factual_value']])}\n\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", type=int, nargs="+", default=list(YEARS), choices=YEARS)
    parser.add_argument("--restarts", type=int, default=10)
    parser.add_argument("--n-inits", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    sections, summaries = [], []
    for year in args.years:
        outdir = OUTDIR / str(year)
        outdir.mkdir(parents=True, exist_ok=True)
        tensor, mbfc = load(year)
        raw = pd.read_csv(DATA_DIR / f"data{year}.csv").set_index("page_name")
        counts = tensor.counts
        print(f"{year}: {tensor.n_outlets} medios x {tensor.n_subjects} candidatos, {tensor.n_mentions} menciones,"
              f" {counts[..., 1].sum() / counts.sum():.1%} neutras")

        result = fit(tensor, args.restarts, args.seed)
        print(f"  Rango de pérdidas entre restarts (bloque de signo): {np.ptp(result.losses):.1e}")
        check_conventions(result)
        dz, dq = initialization_check(tensor, result, args.n_inits)
        print(f"  {args.n_inits} inicializaciones: max|Δz| = {dz:.1e}, max|Δq| = {dq:.1e}")

        plain = fit(tensor, args.restarts, args.seed, outlet_tone=False)
        lr = 2 * (result.log_likelihood_sign - plain.log_likelihood_sign)
        dp = tensor.n_outlets - 2
        print(f"  Tono: 2Δlog-verosimilitud = {lr:.1f}, Δp = {dp}, p = {chi2.sf(lr, dp):.1e}")

        plot_tone(result, outdir / "Figure2_tone.pdf")
        plot_neutral(result, outdir / "Figure2_neutral.pdf")
        rho_factual, n_factual = plot_factual(result, raw, outdir / "Figure_u_factual.pdf")
        plot_evaluative_composite(result, raw, year, outdir / "Figure_evaluative.pdf")
        plot_neutral_composite(result, raw, year, outdir / "Figure_neutral_all.pdf")
        rho_bias = plot_validation(result, raw, year, outdir / "Figure3.pdf")
        plot_outlet_odds(result, outdir / "FigureS_outlets.pdf")
        plot_subject_odds(result, outdir / "FigureS_candidates.pdf")
        validation = validation_stats(result, plain, raw)
        for key, value in validation.items():
            print(f"  {key} = {value:.4g}")
        plot_figure2(result, outdir / "Figure2.pdf")
        export_supplementary(year, outdir)  # después de Figure2.pdf, que copia en los años del SM
        plot_z_v(result, tensor, year, outdir / "Figure_z_v.pdf")
        plot_a_b(result, year, outdir / "Figure_a_b.pdf")
        print(f"  Spearman(u, confiabilidad MB/FC) = {rho_factual:.4f} ({n_factual} medios)")

        outlets = outlet_table(result, tensor, raw)
        subjects = subject_table(result, tensor)
        outlets.to_csv(outdir / "medios.csv")
        subjects.to_csv(outdir / "candidatos.csv")
        summary = {
            "año": year,
            "medios": tensor.n_outlets,
            "candidatos": tensor.n_subjects,
            "menciones": tensor.n_mentions,
            "fraccion_neutras": counts[..., 1].sum() / counts.sum(),
            "xi0": result.xi0,
            "e^xi0": np.exp(result.xi0),
            "log_likelihood": result.log_likelihood,
            "log_likelihood_signo": result.log_likelihood_sign,
            "log_likelihood_evaluativo": result.log_likelihood_evaluative,
            "inits_max_dz": dz,
            "inits_max_dq": dq,
            "tono_2dlogl": lr,
            "tono_dp": dp,
            "tono_p": chi2.sf(lr, dp),
            "spearman_z_mbfc": rho_bias,
            **validation,
            "spearman_u_factual": rho_factual,
            "spearman_z_v": spearmanr(result.z["dim_1"], result.v).statistic,
            "spearman_z_u": spearmanr(result.z["dim_1"], result.u).statistic,
            "spearman_v_u": spearmanr(result.v, result.u).statistic,
        }
        pd.Series(summary).to_csv(outdir / "resumen.csv", header=False)
        summaries.append(summary)
        sections.append(markdown(year, summary, outlets, subjects))
        print()

    path = OUTDIR / "parametros.md"
    path.write_text(
        "# Parámetros inferidos, EE.UU.\n\n"
        "Modelo: q_ij = a_j z_i + b_j + v_i (signo) y xi_ij = xi0 + u_i + t_j (evaluativo), 1D.\n"
        "Convenciones: sum(z) = sum(a) = sum(v) = sum(u) = sum(t) = 0, sum(z^2) = 1, Breitbart con z > 0.\n\n"
        + "".join(sections)
    )
    print("Resumen:")
    print(pd.DataFrame(summaries).set_index("año").T.to_string(float_format=lambda x: f"{x:.4g}"))
    print(f"\nTablas y figuras en {OUTDIR}; todos los parámetros en {path}")


if __name__ == "__main__":
    main()
