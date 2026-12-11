"""Argentina 2023: how the candidate each outlet favours changes from one election to the next.

Flow (Sankey) diagram across the three elections, with the 2D fits of
``arg_analysis.py`` (which must be run first):

    primary (5 candidates) -> general (3) -> runoff (2)

In each election, each outlet is assigned to the candidate it has the
highest affinity with, argmax_j z_i . a_j = q_ij - <q_.j> - v_i: the one it
treats better than the average outlet does, beyond its tone. The bands join
the assignments of the same outlet in two consecutive elections, with a
width proportional to the number of outlets.

Two caveats for reading it:

- The assignment is relative: the affinities of each outlet sum to zero, so
  every outlet favours someone, even if only slightly. Outlets with a small
  maximum affinity may switch candidate because of noise (in the 2D general
  election, 66-86 % of the assignments survive subsampling).
- The 2D runoff is overparametrised (two candidates, sum(a) = 0): only one
  direction of the plane carries information, and its affinities match
  those of the 1D fit (correlation 0.997).

Weighted version (``Figure_sankey_weighted.pdf``): in each election, each
outlet is weighted by its distance to the frontier between candidates, the
difference between its largest and second-largest affinities, normalised by
the largest in that election (the fits have different scales). An outlet
almost tied between two candidates weighs almost nothing. Since the weight
of an outlet changes from one election to the next, each band has one width
at its start (the summed weights of its outlets in the source election) and
another at its end (in the target election), and the height of each node is
the summed weight of its outlets.

Writes to ``script/output/arg/sankey/``: ``Figure_sankey.pdf``,
``Figure_sankey_weighted.pdf`` and ``assignments.csv`` (favoured candidate
and weight per outlet in each election).

Usage (from any directory, with the virtual environment activated):

    python script/arg_sankey.py
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MplPath

from arg_analysis import COLORS, LABELS, OUTPUT, case_dir

STAGES = [("primary", "PASO\n(Aug 13)"), ("general", "General election\n(Oct 22)"), ("runoff", "Runoff\n(Nov 19)")]
ORDER = ["massa", "grabois", "milei", "bullrich", "larreta"]  # from top to bottom
NODE_WIDTH = 0.12
GAP = 1.2  # gap between nodes, in outlets


def assignments() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Candidate favoured by each outlet in each election, and its weight (distance to the frontier)."""
    names = {v: k for k, v in LABELS.items()}
    favored, weights = {}, {}
    for case, _ in STAGES:
        path = case_dir(case, 2) / "outlets.csv"
        if not path.exists():
            raise SystemExit(f"Missing {path}: run script/arg_analysis.py first")
        table = pd.read_csv(path, index_col=0)
        favored[case] = table["favored_candidate"].map(names)
        affinities = np.sort(table.filter(like="affinity_").to_numpy(), axis=1)
        margin = affinities[:, -1] - affinities[:, -2]
        weights[case] = pd.Series(margin / margin.max(), index=table.index)
    return pd.DataFrame(favored), pd.DataFrame(weights)


def node_positions(sizes: pd.Series, gap: float) -> dict[str, tuple[float, float]]:
    """(base, height) of each node of a column, stacked from top to bottom."""
    positions, top = {}, 0.0
    for subject in [s for s in ORDER if s in sizes.index]:
        positions[subject] = (top - sizes[subject], sizes[subject])
        top -= sizes[subject] + gap
    return positions


def band(ax, x0, y0, h0, x1, y1, h1, color) -> None:
    """Curved band from (x0, y0) with width h0 to (x1, y1) with width h1; y is the base of the band."""
    xm = (x0 + x1) / 2
    vertices = [(x0, y0), (xm, y0), (xm, y1), (x1, y1), (x1, y1 + h1),
                (xm, y1 + h1), (xm, y0 + h0), (x0, y0 + h0), (x0, y0)]
    codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.LINETO,
             MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(vertices, codes), facecolor=color, edgecolor="none", alpha=0.35))


def plot(favored: pd.DataFrame, weights: pd.DataFrame, path, weighted: bool) -> None:
    """Sankey across elections; with ``weighted``, each outlet is weighted by its distance to the frontier."""
    if not weighted:
        weights = pd.DataFrame(1.0, index=favored.index, columns=favored.columns)
    gap = GAP * weights.sum().max() / len(favored)  # the same relative gap in both versions
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=300)
    columns = [case for case, _ in STAGES]
    positions = {case: node_positions(weights[case].groupby(favored[case]).sum(), gap) for case in columns}

    for x, (left, right) in enumerate(zip(columns, columns[1:])):
        pairs = favored[[left, right]].assign(w_left=weights[left], w_right=weights[right])
        flows = pairs.groupby([left, right])[["w_left", "w_right"]].sum()
        # Each node fills from top to bottom: outflows sorted by target and inflows
        # by source, so that the bands do not cross inside a node.
        out_base = {s: b + h for s, (b, h) in positions[left].items()}
        in_base = {s: b + h for s, (b, h) in positions[right].items()}
        starts, ends = {}, {}
        for source in ORDER:
            for target in ORDER:
                if (source, target) in flows.index:
                    out_base[source] -= flows.loc[(source, target), "w_left"]
                    starts[(source, target)] = out_base[source]
        for target in ORDER:
            for source in ORDER:
                if (source, target) in flows.index:
                    in_base[target] -= flows.loc[(source, target), "w_right"]
                    ends[(source, target)] = in_base[target]
        for (source, target), row in flows.iterrows():
            band(ax, x + NODE_WIDTH / 2, starts[(source, target)], row["w_left"],
                 x + 1 - NODE_WIDTH / 2, ends[(source, target)], row["w_right"], COLORS[source])

    for x, (case, title) in enumerate(STAGES):
        counts = favored[case].value_counts()
        for subject, (base, height) in positions[case].items():
            ax.add_patch(Rectangle((x - NODE_WIDTH / 2, base), NODE_WIDTH, height,
                                   facecolor=COLORS[subject], edgecolor="k", linewidth=0.6))
            label = f"{LABELS[subject]} ({counts[subject]})"
            if weighted:
                label = f"{LABELS[subject]} ({counts[subject]}; {height:.1f})"
            side = -1 if x == 0 else 1
            ax.text(x + side * (NODE_WIDTH / 2 + 0.04), base + height / 2, label,
                    ha="right" if side < 0 else "left", va="center", size=9, color=COLORS[subject],
                    fontweight="bold")
        ax.text(x, 1.5 * gap, title, ha="center", va="bottom", size=10)

    bottom = min(b for p in positions.values() for b, _ in p.values())
    ax.set_xlim(-0.75, len(STAGES) - 0.25)
    ax.set_ylim(bottom - gap, 4.5 * gap)
    ax.axis("off")
    if weighted:
        ax.text(0.5, -0.02, "Node labels: (number of outlets; summed weight). Each outlet is weighted by its distance "
                "to the frontier,\nthe difference between its two largest affinities, relative to the largest in "
                "that election.", transform=ax.transAxes, ha="center", va="top", size=7.5, color="0.35")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()
    outdir = OUTPUT / "sankey"
    outdir.mkdir(parents=True, exist_ok=True)

    favored, weights = assignments()
    titles = {case: title.split("\n")[0] for case, title in STAGES}
    table = favored.apply(lambda c: c.map(LABELS)).rename(columns=titles).join(
        weights.round(3).rename(columns=lambda c: f"weight {titles[c]}"))
    table.to_csv(outdir / "assignments.csv")
    for left, right in [("primary", "general"), ("general", "runoff")]:
        pairs = favored[[left, right]].assign(w_left=weights[left], w_right=weights[right])
        flows = pairs.groupby([left, right]).agg(outlets=("w_left", "size"), source_weight=("w_left", "sum"),
                                                 target_weight=("w_right", "sum")).rename(index=LABELS)
        print(f"{left} -> {right}:")
        print(flows.round(2).to_string())
        print()
    plot(favored, weights, outdir / "Figure_sankey.pdf", weighted=False)
    plot(favored, weights, outdir / "Figure_sankey_weighted.pdf", weighted=True)
    print(f"Figures and table in {outdir}")


if __name__ == "__main__":
    main()
