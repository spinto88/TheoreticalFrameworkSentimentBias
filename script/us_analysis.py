"""United States 2016, 2020 and 2024 with the model of the paper.

Model (1D), fitted with ``sb.fit(..., outlet_tone=True)``:

    sign         q_ij   = a_j z_i + b_j + v_i     P(+ | evaluative) = expit(2 q_ij)
    evaluative   xi_ij  = xi0 + u_i + t_j         P(evaluative)     = expit(xi_ij)

    z_i  ideological position of the outlet   a_j  position of the candidate
    v_i  outlet tone (same for every subject) b_j  context of the candidate
    u_i  valence propensity of the outlet     t_j  valence load of the candidate

Conventions (checked): sum(z) = 0, sum(z^2) = 1, Breitbart with z > 0,
sum(a) = 0, sum(v) = 0, sum(u) = 0, sum(t) = 0. With them b_j = <q_ij>_i,
v_i = <q_ij - b_j>_j and a_j z_i = q_ij - b_j - v_i. It is also checked that
Republicans have a > 0 and Democrats a < 0.

The non-ideological parameters are plotted as odds factors, all positive and
with 1 as the reference, on logarithmic axes:

    e^{2v_i}, e^{2b_j}   positive/negative odds (2q is that log-odds): tone of
                         the outlet relative to the average outlet, and
                         context of the candidate
    e^{u_i},  e^{t_j}    evaluative/neutral odds relative to the average
                         outlet and candidate

For each year, in ``script/output/us/<year>/``:

    Figure2.pdf            ideological alignment: z per outlet as bars, with a
                           per candidate in an inset
    Figure2_tone.pdf       e^{2v} of each outlet
    Figure2_neutral.pdf    e^{u} of each outlet and e^{t} of each candidate, in a row
    FigureS_outlets.pdf    SM, outlets: e^{2v} (top) and e^{u} (bottom)
    FigureS_candidates.pdf SM, candidates: e^{2b} and e^{t}
    Figure_u_factual.pdf   e^{u} against MB/FC factual reporting, with the Spearman
    Figure_evaluative.pdf  sign-block parameters: z, e^{2v}, a and e^{2b}
    Figure_neutral_all.pdf evaluative-block parameters in a row: e^{u} and e^{t}
    Figure3.pdf            validation with MB/FC: z against bias (left) and e^{u}
                           against factual reporting (right), with the Spearman
    Figure_z_v.pdf         outlets in the (z, e^{2v}) plane, coloured by z
    Figure_a_b.pdf         candidates in the (a, e^{2b}) plane, coloured by party
    outlets.csv            z, v, u, e^{2v}, e^{u} per outlet, with mentions and MB/FC labels
    candidates.csv         a, b, t, e^{2b}, e^{t} per candidate
    summary.csv            xi0, log-likelihoods, robustness and validation

and ``script/output/us/parameters.md`` with every parameter of the years run.
The supplementary figures are also copied, with unique names, to
``script/output/Supplementary_material/``: FigureS_outlets.pdf and
FigureS_candidates.pdf (2024), FigureS_alignment_<year>.pdf and
FigureS_validation_<year>.pdf (2016 and 2020). It also reports:

    - robustness to the initialisation: ``--n-inits`` single-restart fits,
      maximum difference in z and q with the reference fit;
    - justification of the tone: likelihood ratio of the sign block against
      the same model without v_i (Δp = m - 2).

Usage (from any directory, with the virtual environment activated):

    python script/us_analysis.py                 # all three years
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
# Copies of the supplementary figures under unique names, as in the
# Supplementary_material folder of the manuscript.
SM_DIR = OUTPUT / "Supplementary_material"
PAPER_YEAR = 2024

# Outlets labelled in the (z, v) plane: LABELS_PER_SIDE on each side of z = 0,
# starting with the extremes, then REPRESENTATIVE (if present that year) and
# then those with the most mentions.
REPRESENTATIVE = ["Breitbart", "nytimes", "FoxNews", "politifact"]
LABELS_PER_SIDE = 4
CANDIDATE_NAMES = {"Kamala": "Harris"}  # in the data, Kamala Harris appears as "Kamala"
PARTY_COLORS = {**{c: "red" for c in REPUBLICANS}, **{c: "blue" for c in DEMOCRATS}}


def fit(tensor: sb.MentionTensor, restarts: int, seed: int, outlet_tone: bool = True) -> sb.BiasFit:
    """The model of the paper: 1D, neutral mentions, outlet tone, Breitbart with z > 0."""
    return sb.fit(
        tensor, n_dimensions=1, n_restarts=restarts, sign_reference_outlet=SIGN_REFERENCE,
        tol=TOL, seed=seed, outlet_tone=outlet_tone,
    )


def check_conventions(result: sb.BiasFit) -> None:
    """Raise AssertionError if the fit does not follow the conventions of the paper."""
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
    assert not unknown, f"Candidates without an assigned party: {unknown}"
    assert (republicans > 0).all() and (democrats < 0).all(), f"a = {a.to_dict()}"
    print("  Conventions checked: sum(z) = sum(a) = sum(v) = sum(u) = sum(t) = 0, sum(z^2) = 1,"
          f" z[{SIGN_REFERENCE}] > 0, a(R) > 0 > a(D)")


def initialization_check(tensor, reference: sb.BiasFit, n_inits: int) -> tuple[float, float]:
    """Maximum difference in z and q between ``n_inits`` single-restart fits and the reference."""
    fits = [fit(tensor, restarts=1, seed=1000 + s) for s in range(n_inits)]
    dz = max(np.abs(f.z.to_numpy() - reference.z.to_numpy()).max() for f in fits)
    dq = max(np.abs(f.log_odds().to_numpy() - reference.log_odds().to_numpy()).max() for f in fits)
    return float(dz), float(dq)


ODDS_TICKS = [1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4, 8, 16]
FINE_ODDS_TICKS = [0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.1, 1.25, 1.5, 2]


def odds_label(x: float, _=None) -> str:
    """Factors below 1 as a fraction if they are powers of 2 (1/4), the rest as decimals."""
    if x < 1 and np.isclose(np.log2(1 / x) % 1, 0):
        return f"1/{round(1 / x)}"
    return f"{x:g}"


def odds_axis(axis, limits) -> None:
    """Logarithmic odds axis: powers of 2 or, if the range is small, finer ticks."""
    low, high = limits
    ticks = [x for x in ODDS_TICKS if low <= x <= high]
    if len(ticks) < 3:
        ticks = [x for x in FINE_ODDS_TICKS if low <= x <= high]
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(odds_label))
    axis.set_minor_locator(NullLocator())


def odds_limits(odds, margin: float = 1.15) -> tuple[float, float]:
    """Limits of an odds axis that include 1 and every value, with a multiplicative margin."""
    return min(np.min(odds), 1) / margin, max(np.max(odds), 1) * margin


def odds_bars(ax, log_values: pd.Series, label: str, cmap, size: float, factor: float = 1.0) -> None:
    """Bars of exp(factor * log_values) on a logarithmic axis, starting at 1.

    The colour follows the symmetric scale of the parameter, centred at 1
    (= 0 in log). ``factor`` is 2 for v and b, whose positive/negative odds
    are e^{2v} and e^{2b}, and 1 for u and t.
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
    """A bare formula is horizontal; with a name ("Tone ($e^{2v_i}$)") it is vertical."""
    if label.startswith("$"):
        ax.set_ylabel(label, size=14, rotation=0, labelpad=16)
    else:
        ax.set_ylabel(label, size=11)


def plot_tone(result: sb.BiasFit, path: Path) -> None:
    """e^{2v_i}: how many times more (or less) positive than negative than the average outlet."""
    fig, ax = plt.subplots(figsize=(8, 3.5), dpi=300)
    odds_bars(ax, result.v, r"$e^{2v_i}$", plt.cm.RdYlGn, 9 if len(result.v) > 30 else 10, factor=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_neutral(result: sb.BiasFit, path: Path) -> None:
    """e^{u_i} of each outlet (left) and e^{t_j} of each candidate (right), in a row."""
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(7, 2.8), dpi=300, gridspec_kw={"width_ratios": [len(result.u), 3 * len(result.t)]},
    )
    odds_bars(left, result.u, r"$e^{u_i}$", plt.cm.PuOr, 7)
    odds_bars(right, result.t.rename(CANDIDATE_NAMES), r"$e^{t_j}$", plt.cm.PuOr, 8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_factual(result: sb.BiasFit, raw: pd.DataFrame, path: Path) -> tuple[float, int]:
    """e^{u_i} against MB/FC factual reporting (0 = very high, 10 = very low). Returns the Spearman and n."""
    fig, ax = plt.subplots(figsize=(5, 3.2), dpi=300)
    rho, n = scatter_mbfc(ax, result.u, raw, "factual_value", r"Odds valenced/neutral ($e^{u_i}$)",
                          "MB/FC factual value", (-0.4, 10.4), log_odds=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return rho, n


def bars(ax, values: pd.Series, label: str, cmap, size: float) -> None:
    """Sorted bars with a colour scale symmetric about zero."""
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
    """x against an MB/FC column, in the style of Figure 3. Returns the Spearman and n.

    With ``log_odds``, ``x`` is a log-odds and e^x is plotted on a logarithmic
    axis centred at 1; the Spearman is unchanged, since exp is monotonic.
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


def plot_evaluative_composite(result: sb.BiasFit, raw: pd.DataFrame, year: int, path: Path) -> None:
    """Sign block: z and e^{2v} per outlet (rows of bars), a and e^{2b} per candidate below."""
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


def plot_context(ax, result: sb.BiasFit) -> None:
    """e^{2b_j}: positive/negative odds of the average outlet for each candidate, as bars from 1."""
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


def plot_neutral_composite(result: sb.BiasFit, raw: pd.DataFrame, year: int, path: Path) -> None:
    """Evaluative block in a row: e^{u} per outlet (left) and e^{t} per candidate (right)."""
    m = len(result.u)
    # Axes placed in inches: t is a square of side `side` and u has the same
    # height, so their top and bottom edges line up.
    side, width_u, gap = 2.3, 5.4, 0.8
    left, bottom, top, right = 0.55, 1.1, 0.08, 0.05
    fig_w, fig_h = left + width_u + gap + side + right, bottom + side + top
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)
    ax_u = fig.add_axes([left / fig_w, bottom / fig_h, width_u / fig_w, side / fig_h])
    ax_t = fig.add_axes([(left + width_u + gap) / fig_w, bottom / fig_h, side / fig_w, side / fig_h])
    odds_bars(ax_u, result.u, r"$e^{u}$", plt.cm.PuOr, 5.5 if m > 30 else 7)
    # The outlets are sorted by u: to the right, more evaluative (fewer
    # neutral mentions). The top-left corner is free.
    ax_u.annotate("", xy=(0.36, 0.80), xytext=(0.03, 0.80), xycoords="axes fraction",
                  arrowprops=dict(arrowstyle="-|>", color="k", linewidth=1.0, mutation_scale=10))
    ax_u.text(0.03, 0.86, "More valenced", transform=ax_u.transAxes, size=8, va="bottom", ha="left")
    ax_u.text(0.03, 0.74, "(fewer neutral mentions)", transform=ax_u.transAxes, size=6.5,
              va="top", ha="left", color="0.3")
    odds_bars(ax_t, result.t.rename(CANDIDATE_NAMES), r"$e^{t}$", plt.cm.PuOr, 9)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_validation(result: sb.BiasFit, raw: pd.DataFrame, year: int, path: Path) -> float:
    """Fig. 3, validation with MB/FC: z against bias and e^{u} against factual reporting. Returns the Spearman of z."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.8), dpi=300)
    rho, _ = scatter_mbfc(left, result.z["dim_1"], raw, "bias_value",
                          "Ideological position ($z_i$)", "MB/FC bias value", (-10.6, 10.6))
    scatter_mbfc(right, result.u, raw, "factual_value",
                 r"Odds valenced/neutral ($e^{u_i}$)", "MB/FC factual value", (-0.4, 10.4), log_odds=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return rho


def validation_stats(result: sb.BiasFit, plain: sb.BiasFit, raw: pd.DataFrame) -> dict[str, float]:
    """Numbers of the MB/FC validation quoted in the text, besides the Spearman of Fig. 3.

    - z without tone: Spearman with bias of the same model without v_i;
    - e^{u} against factual reporting, separately for outlets with negative
      (left) and non-negative (right and centre) MB/FC bias;
    - factual reporting against |bias|, the association that prevents
      separating the two;
    - mean (geometric) e^{u} per MB/FC factual-reporting category.
    """
    table = raw[["bias_value", "factual_value", "factual_reporting"]].join(
        pd.DataFrame({"z": result.z["dim_1"], "z_plain": plain.z["dim_1"], "u": result.u}), how="inner")
    bias = table.dropna(subset=["bias_value"])
    factual = table.dropna(subset=["factual_value"])
    both = table.dropna(subset=["bias_value", "factual_value"])
    left, right = factual[factual["bias_value"] < 0], factual[factual["bias_value"] >= 0]
    stats = {
        "n_bias": len(bias),
        "spearman_z_mbfc_no_tone": spearmanr(bias["z_plain"], bias["bias_value"]).statistic,
        "n_factual": len(factual),
        "spearman_u_factual_left": spearmanr(left["u"], left["factual_value"]).statistic,
        "n_factual_left": len(left),
        "spearman_u_factual_right": spearmanr(right["u"], right["factual_value"]).statistic,
        "n_factual_right": len(right),
        "spearman_factual_abs_bias": spearmanr(both["factual_value"], both["bias_value"].abs()).statistic,
    }
    for category, group in table.dropna(subset=["factual_reporting"]).groupby("factual_reporting"):
        stats[f"e^u_mean_{category.replace(' ', '_')}"] = float(np.exp(group["u"].mean()))
        stats[f"n_{category.replace(' ', '_')}"] = len(group)
    return stats


def outlets_to_label(result: sb.BiasFit, tensor: sb.MentionTensor, per_side: int = LABELS_PER_SIDE) -> list[str]:
    """Outlets to label in the (z, v) plane: ``per_side`` with z < 0 and as many with z > 0.

    On each side, first the extremes (the most extreme z, the highest and the
    lowest tone), then those of REPRESENTATIVE present and finally those with
    the most mentions.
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
    """Move overlapping labels apart vertically, a little at a time."""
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


def plot_z_v(result: sb.BiasFit, tensor: sb.MentionTensor, year: int, path: Path) -> None:
    """Outlets in the (z, v) plane: ideological position against tone, coloured by z."""
    z, v = result.z["dim_1"], result.v
    zmax = np.abs(z).max()
    fig, ax = plt.subplots(figsize=(6.0, 4.4), dpi=300)
    ax.axhline(0, color="grey", linewidth=0.75, alpha=0.75)
    ax.axvline(0, color="grey", linewidth=0.75, alpha=0.75)
    v = np.exp(2 * v)  # positive/negative odds relative to the average outlet
    ax.scatter(z, v, c=plt.cm.bwr(plt.Normalize(-zmax, zmax)(z.to_numpy())), s=40,
               edgecolor="k", linewidth=0.5, zorder=3)
    ax.set_xlim(-1.9 * zmax, 1.9 * zmax)  # room for the names, which point outwards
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
        outward = 1 if z[name] >= 0 else -1  # the name points out of the plot
        texts.append(ax.annotate(
            name, (z[name], v[name]), xytext=(outward * 5, 0), textcoords="offset points",
            ha="left" if outward > 0 else "right", va="center", size=9,
        ))
    separate_labels(fig, texts)
    fig.savefig(path)
    plt.close(fig)


def plot_figure2(result: sb.BiasFit, path: Path) -> None:
    """Fig. 2, ideological alignment: z per outlet as bars and, in an inset, a per candidate.

    With the outlets sorted by z, the bottom-right corner (below zero, where
    the bars are positive) is free. The y axis extends downwards as far as
    needed for zero to sit at ~60 % of the height and the inset to fit there
    with the candidate names below it. Bars and inset share the colour scale:
    red for z > 0 (more favourable to Republicans), blue for z < 0.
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

    zero = -bottom / (top - bottom)  # height of zero, as a fraction of the axes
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


def plot_a_b(result: sb.BiasFit, year: int, path: Path) -> None:
    """Candidates in the (a, e^{2b}) plane: position against context, coloured by party."""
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


def plot_outlet_odds(result: sb.BiasFit, path: Path) -> None:
    """SM figure, outlets: tone e^{2v_i} (top) and valence propensity e^{u_i} (bottom), each sorted."""
    m = len(result.z)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7.2), dpi=300)
    odds_bars(top, result.v, r"Tone ($e^{2v_i}$)", plt.cm.RdYlGn, 8.5 if m > 30 else 10, factor=2)
    odds_bars(bottom, result.u, r"Valence propensity ($e^{u_i}$)", plt.cm.PuOr, 8.5 if m > 30 else 10)
    for ax, letter in zip((top, bottom), "ab"):  # inside: the y-axis label reaches the top
        ax.text(0.01, 0.96, f"({letter})", transform=ax.transAxes, size=11, fontweight="bold", va="top")
    fig.tight_layout(h_pad=1.5)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_subject_odds(result: sb.BiasFit, path: Path) -> None:
    """SM figure, candidates: context e^{2b_j} (left) and valence load e^{t_j} (right).

    The candidates are in the same order in both panels (by a_j), in the
    colour of their party.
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
    """Copy to SM_DIR the figures of ``year`` that go into the supplementary material.

    For the year of the paper, those of the parameters that are not in the
    main text; for the other years, the analogues of Figs. 2 and 3.
    """
    SM_DIR.mkdir(parents=True, exist_ok=True)
    if year == PAPER_YEAR:
        names = {"FigureS_outlets.pdf": "FigureS_outlets.pdf", "FigureS_candidates.pdf": "FigureS_candidates.pdf"}
    else:
        names = {"Figure2.pdf": f"FigureS_alignment_{year}.pdf", "Figure3.pdf": f"FigureS_validation_{year}.pdf"}
    for source, target in names.items():
        shutil.copy(outdir / source, SM_DIR / target)


def outlet_table(result: sb.BiasFit, tensor: sb.MentionTensor, raw: pd.DataFrame) -> pd.DataFrame:
    counts = tensor.counts
    table = pd.DataFrame({
        "z": result.z["dim_1"],
        "v": result.v,
        "u": result.u,
        "e^2v": np.exp(2 * result.v),
        "e^u": np.exp(result.u),
        "mentions": counts.sum(axis=(1, 2)),
        "neutral_fraction": counts[..., 1].sum(axis=1) / counts.sum(axis=(1, 2)),
    }, index=result.z.index)
    labels = raw[["media_bias", "bias_value", "factual_reporting", "factual_value"]]
    return table.join(labels).sort_values("z")


def subject_table(result: sb.BiasFit, tensor: sb.MentionTensor) -> pd.DataFrame:
    counts = tensor.counts
    return pd.DataFrame({
        "a": result.a["dim_1"],
        "b": result.b,
        "t": result.t,
        "e^2b": np.exp(2 * result.b),
        "e^t": np.exp(result.t),
        "mentions": counts.sum(axis=(0, 2)),
        "neutral_fraction": counts[..., 1].sum(axis=0) / counts.sum(axis=(0, 2)),
    }, index=result.a.index).sort_values("a")


def markdown_table(df: pd.DataFrame) -> str:
    """Markdown table without depending on tabulate; floats with three decimals."""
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
        f"{summary['outlets']} outlets x {summary['candidates']} candidates, {summary['mentions']} mentions"
        f" ({summary['neutral_fraction']:.1%} neutral). xi0 = {summary['xi0']:.3f}.\n\n"
        f"### Candidates\n\n{fmt(subjects)}\n\n"
        f"### Outlets (sorted by z)\n\n"
        f"{fmt(outlets[['z', 'v', 'u', 'e^2v', 'e^u', 'mentions', 'neutral_fraction', 'media_bias', 'bias_value', 'factual_value']])}\n\n"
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
        print(f"{year}: {tensor.n_outlets} outlets x {tensor.n_subjects} candidates, {tensor.n_mentions} mentions,"
              f" {counts[..., 1].sum() / counts.sum():.1%} neutral")

        result = fit(tensor, args.restarts, args.seed)
        print(f"  Spread of losses across restarts (sign block): {np.ptp(result.losses):.1e}")
        check_conventions(result)
        dz, dq = initialization_check(tensor, result, args.n_inits)
        print(f"  {args.n_inits} initialisations: max|Δz| = {dz:.1e}, max|Δq| = {dq:.1e}")

        plain = fit(tensor, args.restarts, args.seed, outlet_tone=False)
        lr = 2 * (result.log_likelihood_sign - plain.log_likelihood_sign)
        dp = tensor.n_outlets - 2
        print(f"  Tone: 2Δlog-likelihood = {lr:.1f}, Δp = {dp}, p = {chi2.sf(lr, dp):.1e}")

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
        export_supplementary(year, outdir)  # after Figure2.pdf, which it copies in the SM years
        plot_z_v(result, tensor, year, outdir / "Figure_z_v.pdf")
        plot_a_b(result, year, outdir / "Figure_a_b.pdf")
        print(f"  Spearman(u, MB/FC factual reporting) = {rho_factual:.4f} ({n_factual} outlets)")

        outlets = outlet_table(result, tensor, raw)
        subjects = subject_table(result, tensor)
        outlets.to_csv(outdir / "outlets.csv")
        subjects.to_csv(outdir / "candidates.csv")
        summary = {
            "year": year,
            "outlets": tensor.n_outlets,
            "candidates": tensor.n_subjects,
            "mentions": tensor.n_mentions,
            "neutral_fraction": counts[..., 1].sum() / counts.sum(),
            "xi0": result.xi0,
            "e^xi0": np.exp(result.xi0),
            "log_likelihood": result.log_likelihood,
            "log_likelihood_sign": result.log_likelihood_sign,
            "log_likelihood_evaluative": result.log_likelihood_evaluative,
            "inits_max_dz": dz,
            "inits_max_dq": dq,
            "tone_2dlogl": lr,
            "tone_dp": dp,
            "tone_p": chi2.sf(lr, dp),
            "spearman_z_mbfc": rho_bias,
            **validation,
            "spearman_u_factual": rho_factual,
            "spearman_z_v": spearmanr(result.z["dim_1"], result.v).statistic,
            "spearman_z_u": spearmanr(result.z["dim_1"], result.u).statistic,
            "spearman_v_u": spearmanr(result.v, result.u).statistic,
        }
        pd.Series(summary).to_csv(outdir / "summary.csv", header=False)
        summaries.append(summary)
        sections.append(markdown(year, summary, outlets, subjects))
        print()

    path = OUTDIR / "parameters.md"
    path.write_text(
        "# Inferred parameters, United States\n\n"
        "Model: q_ij = a_j z_i + b_j + v_i (sign) and xi_ij = xi0 + u_i + t_j (evaluative), 1D.\n"
        "Conventions: sum(z) = sum(a) = sum(v) = sum(u) = sum(t) = 0, sum(z^2) = 1, Breitbart with z > 0.\n\n"
        + "".join(sections)
    )
    print("Summary:")
    print(pd.DataFrame(summaries).set_index("year").T.to_string(float_format=lambda x: f"{x:.4g}"))
    print(f"\nTables and figures in {OUTDIR}; all parameters in {path}")


if __name__ == "__main__":
    main()
