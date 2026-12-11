"""Argentina 2023 with the model of the paper: primaries, general election and runoff.

Model, fitted with ``sb.fit(..., outlet_tone=True)``:

    sign         q_ij   = a_j . z_i + b_j + v_i
    evaluative   xi_ij  = xi0 + u_i + t_j

Cases, in chronological order, and the dimensions fitted:

    primary     August 13 (PASO), 5 candidates (Bullrich, Grabois, Larreta,
                Massa, Milei)                                      1D and 2D
    general     October 22, 3 candidates (Bullrich, Massa, Milei)  1D and 2D
    runoff      November 19, 2 candidates (Massa, Milei)           1D and 2D

The sign block is saturated when k <= d + 1 (general election in 2D, runoff
in 1D): it is then a reparametrisation of the observed q_ij (smoothed by the
priors) that separates the tone of each outlet, v_i, from how it treats each
candidate, z_i . a_j = q_ij - <q_.j> - v_i.

Conventions (checked): sum(z) = 0, sum|z|^2 = 1, z^T z diagonal and
decreasing, Página/12 with z_1 < 0, sum(a) = 0, sum(v) = sum(u) = sum(t) = 0.
With them b_j = <q_ij>_i and v_i = <q_ij - b_j>_j. The non-ideological
parameters are plotted as odds factors, as for the United States: e^{2v_i}
and e^{2b_j} (positive/negative), e^{u_i} and e^{t_j} (evaluative/neutral).

Validation against the external labels of the Reuters Institute Digital News
Report 2023 (7 outlets: 3 supportive of the Fernández government, whose
candidate was Massa, and 4 critical of it): if the model captures
ideological structure, outlets with the same label should be closer to each
other than expected by chance. Statistic: mean Euclidean distance between
the affinity profiles (z_i . a_j)_j of the pairs of outlets with the same
label. Since z_i . a_j = q_ij - <q_.j> - v_i, the distance between two
profiles is that between the rows of q centred on their mean over
candidates: it depends only on the fitted q_ij and on no convention (origin,
scale, rotation or reflection of the axes). In 1D it is proportional to
|z_i - z_k|.

Null model: assign the labels at random among the 7 outlets, keeping how
many are pro-government (3) and how many critical (4). There are
C(7, 3) = 35 assignments, so all are enumerated and the p-value is exact.

For each case and dimension, in ``script/output/arg/<case>/<d>d/``:

    Figure_alignment.pdf   1D: z per outlet as bars, with a per candidate in
                           an inset. 2D: latent plane with the z of each
                           outlet and the direction of each a_j
    Figure_alignment_affinity.pdf  the same, with each outlet coloured by the
                           candidate it has the highest affinity with
                           (intensity proportional to that affinity)
    Figure_favored.pdf     outlets grouped by the candidate they favour most
                           relative to the average outlet and beyond their
                           tone, argmax_j z_i . a_j (positive affinities only)
    Figure_outlets.pdf     e^{2v} (top) and e^{u} (bottom) per outlet
    Figure_candidates.pdf  e^{2b} and e^{t} per candidate
    Figure_validation.pdf  exact null distribution of the test statistic,
                           with the observed value
    outlets.csv            z, v, u, e^{2v}, e^{u}, affinities, most favoured
                           candidate and external label
    candidates.csv         a, b, t, e^{2b}, e^{t}
    summary.csv            mentions, xi0, likelihoods and validation

and ``script/output/arg/parameters.md`` with the parameters of every fit.

Usage (from any directory, with the virtual environment activated):

    python script/arg_analysis.py
    python script/arg_analysis.py --cases general --dimensions 2
"""

import argparse
import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch

import sentiment_bias as sb
from us_analysis import markdown_table, odds_axis, odds_limits, plot_outlet_odds, set_odds_label, tag

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "DataArg"
OUTPUT = ROOT / "script" / "output" / "arg"

CASES = {  # name: (file, dimensions)
    "primary": ("primary.json", (1, 2)),
    "general": ("general.json", (1, 2)),
    "runoff": ("runoff.json", (1, 2)),
}
DATA = DATA_DIR / CASES["general"][0]  # the case of the main text

# With the default tolerance (1e-6) L-BFGS-B stops short of the optimum and in
# 2D the principal axes rotate between runs; with 1e-14 they agree.
TOL = 1e-14
SIGN_REFERENCE = "Pagina12ok"
COLORS = {"bullrich": "goldenrod", "larreta": "sandybrown", "massa": "steelblue",
          "grabois": "seagreen", "milei": "darkviolet"}
LABELS = {"bullrich": "Bullrich", "larreta": "Larreta", "massa": "Massa", "grabois": "Grabois", "milei": "Milei"}

# External labels: Reuters Institute Digital News Report 2023, Argentina
# chapter (Mitchelstein and Boczkowski, p. 110). Clarín, La Nación and their
# cable channels (TN, LN+) "have been critical of" Fernández and Kirchner;
# Página/12 and C5N "have been supportive of the government", and TV Pública
# is perceived as "biased in favour of the government". Massa was the
# government's candidate. They replace the media-group labels (Media
# Ownership Monitor), which the DNR does not support in several cases (e.g.,
# Infobae as Left).
GOVERNMENT = ["Pagina12ok", "C5N.Noticias", "TVPublica"]
OPPOSITION = ["clarincom", "todonoticias", "lanacion", "lanacionmas"]
LABEL_COLORS = {"Critical of the government": "red", "Supportive of the government": "blue", "Unclassified": "gray"}


def case_dir(case: str, dimensions: int) -> Path:
    return OUTPUT / case / f"{dimensions}d"


def load(case: str) -> sb.MentionTensor:
    return sb.read_json(DATA_DIR / CASES[case][0])


def fit(tensor: sb.MentionTensor, restarts: int, seed: int, dimensions: int = 2) -> sb.BiasFit:
    return sb.fit(
        tensor, n_dimensions=dimensions, n_restarts=restarts, sign_reference_outlet=SIGN_REFERENCE,
        sign_reference_positive=False, tol=TOL, seed=seed, outlet_tone=True,
    )


def check_conventions(result: sb.BiasFit) -> None:
    z, a, b, v = result.z.to_numpy(), result.a.to_numpy(), result.b.to_numpy(), result.v.to_numpy()
    q = result.log_odds().to_numpy()
    gram = z.T @ z
    assert np.allclose(z.sum(axis=0), 0, atol=1e-10), f"sum(z) = {z.sum(axis=0)}"
    assert np.isclose((z**2).sum(), 1, atol=1e-10), f"sum|z|^2 = {(z**2).sum():.10f}"
    off_diagonal = gram - np.diag(np.diag(gram))
    assert np.allclose(off_diagonal, 0, atol=1e-10) and np.all(np.diff(np.diag(gram)) <= 0), \
        "z^T z is not diagonal and decreasing"
    assert np.allclose(a.sum(axis=0), 0, atol=1e-10), f"sum(a) = {a.sum(axis=0)}"
    for name, values in [("v", v), ("u", result.u), ("t", result.t)]:
        assert np.isclose(np.sum(values), 0, atol=1e-10), f"sum({name}) = {np.sum(values):.3e}"
    assert np.allclose(b, q.mean(axis=0), atol=1e-10), "b_j != <q_ij>_i"
    assert np.allclose(v, (q - b).mean(axis=1), atol=1e-10), "v_i != <q_ij - b_j>_j"
    assert np.allclose(q - b - v[:, None], z @ a.T, atol=1e-10), "q - b - v != z a"
    assert result.z.loc[SIGN_REFERENCE, "dim_1"] < 0, f"z_1[{SIGN_REFERENCE}] >= 0"
    print(f"  Conventions checked; z^T z = diag({', '.join(f'{x:.3f}' for x in np.diag(gram))})")


def affinity(result: sb.BiasFit) -> pd.DataFrame:
    """z_i . a_j = q_ij - <q_.j>_i - v_i: how much more favourable than average, beyond the tone."""
    q = result.log_odds()
    values = (q - q.mean(axis=0)).sub(result.v, axis=0)
    assert np.allclose(values, result.z.to_numpy() @ result.a.to_numpy().T, atol=1e-10)
    return values


# --- Validation --------------------------------------------------------------


def permutation_test(distances: np.ndarray, n_left: int) -> tuple[float, np.ndarray, float]:
    """Mean distance between pairs with the same label, its exact null and the p-value.

    The first ``n_left`` outlets of ``distances`` are the pro-government ones;
    the p-value is the fraction of assignments with a smaller or equal mean
    distance.
    """
    n = len(distances)
    upper = np.triu_indices(n, 1)
    pair_distances = distances[upper]

    def statistic(left: tuple[int, ...]) -> float:
        is_left = np.isin(np.arange(n), left)
        same = (is_left[:, None] == is_left[None, :])[upper]
        return float(pair_distances[same].mean())

    observed = statistic(tuple(range(n_left)))
    null = np.array([statistic(c) for c in itertools.combinations(range(n), n_left)])
    return observed, null, float((null <= observed).mean())


def validation(result: sb.BiasFit) -> tuple[float, np.ndarray, float]:
    """Exact test of the government/opposition labels on the affinity profiles: observed, null and p."""
    labelled = GOVERNMENT + OPPOSITION
    missing = set(labelled) - set(result.z.index)
    assert not missing, f"Labelled outlets missing from the fit: {missing}"
    profiles = affinity(result).loc[labelled].to_numpy()
    distances = np.linalg.norm(profiles[:, None, :] - profiles[None, :, :], axis=2)
    observed, null, p = permutation_test(distances, len(GOVERNMENT))
    print(f"  Validation: observed {observed:.3f}, null mean {null.mean():.3f}, p = {p:.4f}")
    return observed, null, p


def plot_validation(test: tuple[float, np.ndarray, float], path: Path) -> None:
    observed, null, p = test
    fig, ax = plt.subplots(figsize=(4.5, 3), dpi=300)
    ax.hist(null, bins=15, weights=np.full(len(null), 1 / len(null)), color="tab:blue", alpha=0.8)
    ax.axvline(observed, color="red", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Mean distance between affinity profiles\nof outlets with the same label", size=10)
    ax.set_ylabel("Fraction of label permutations", size=10)
    ax.set_title(f"p = {p:.3f}" if p >= 0.001 else f"p = {p:.1e}", size=10)
    ax.grid(True, alpha=0.15)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --- Figures ------------------------------------------------------------------


def plot_favored(result: sb.BiasFit, path: Path) -> None:
    """Each outlet in the panel of the candidate it favours most, sorted from most to least affine."""
    values = affinity(result)
    best = values.idxmax(axis=1)
    groups = {s: values.loc[best == s, s].sort_values() for s in values.columns}
    excluded = sorted(o for g in groups.values() for o in g.index[g <= 0])
    groups = {s: g[g > 0] for s, g in groups.items() if (g > 0).any()}
    for s, g in groups.items():
        print(f"    {LABELS[s]} ({len(g)}): {', '.join(g.index[::-1])}")
    if excluded:
        print(f"    No positive affinity with anyone ({len(excluded)}): {', '.join(excluded)}")

    sizes = [len(g) for g in groups.values()]
    fig, axes = plt.subplots(len(groups), 1, figsize=(5, 0.24 * sum(sizes) + 2.2), dpi=300, sharex=True,
                             gridspec_kw={"height_ratios": sizes}, squeeze=False)
    for ax, (subject, g) in zip(axes[:, 0], groups.items()):
        rows = np.arange(len(g))  # the most affine at the top
        ax.barh(rows, g.to_numpy(), color=COLORS[subject], edgecolor="k", linewidth=0.5, alpha=0.85)
        ax.set_yticks(rows, g.index, size=8)
        ax.set_ylim(-0.6, len(g) - 0.4)
        ax.axvline(0, color="grey", linewidth=0.75, alpha=0.75)
        ax.set_title(f"{LABELS[subject]} ({len(g)})", color=COLORS[subject], fontweight="bold", size=11)
        ax.grid(True, axis="x", alpha=0.15)
    axes[-1, 0].set_xlabel(r"$z_i \cdot a_j$", size=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def outlet_colors(result: sb.BiasFit, index, by_affinity: bool, alpha: float) -> tuple[list, list]:
    """Colours of the outlets in ``index`` and legend entries.

    Without ``by_affinity``, by the external label (government/opposition).
    With ``by_affinity``, by the candidate each outlet has the highest
    affinity z_i . a_j with, with an intensity proportional to that affinity
    (the highest in the sample is opaque).
    """
    if not by_affinity:
        labels = {**{o: "Supportive of the government" for o in GOVERNMENT}, **{o: "Critical of the government" for o in OPPOSITION}}
        colors = [to_rgba(LABEL_COLORS[labels.get(o, "Unclassified")], alpha) for o in index]
        return colors, [Patch(color=c, alpha=alpha, label=l) for l, c in LABEL_COLORS.items()]
    values = affinity(result)
    best, strength = values.idxmax(axis=1), values.max(axis=1)
    strength = strength / strength.max()
    colors = [to_rgba(COLORS[best[o]], 0.25 + 0.75 * strength[o]) for o in index]
    present = [s for s in values.columns if (best == s).any()]
    return colors, [Patch(color=COLORS[s], label=f"{LABELS[s]} ({int((best == s).sum())})") for s in present]


def plot_alignment_1d(result: sb.BiasFit, path: Path, by_affinity: bool = False) -> None:
    """1D: z per outlet as bars, with a per candidate in an inset.

    The outlets are coloured by the external label or, with ``by_affinity``,
    by the candidate they have the highest affinity with.
    """
    z, a = result.z["dim_1"].sort_values(), result.a["dim_1"].sort_values()
    m = len(z)
    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=300)
    colors, handles = outlet_colors(result, z.index, by_affinity, 0.8)
    ax.bar(range(m), z.to_numpy(), width=0.8, linewidth=0.5, edgecolor="k", color=colors)
    ax.set_xticks(range(m), z.index, rotation=90, size=8.5)
    ax.tick_params(axis="x", length=2, pad=2)
    ax.set_xlim(-0.7, m - 0.3)
    ax.axhline(0.0, color="k", linewidth=0.6)
    ax.set_ylabel(r"$z_i$", size=18, rotation=0, labelpad=12)
    ax.tick_params(axis="y", labelsize=11)
    ax.grid(True, axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(handles=handles, fontsize=9, loc="upper left")
    top = 1.08 * z.max()
    bottom = min(1.08 * z.min(), -top * 0.60 / 0.40)
    ax.set_ylim(bottom, top)

    zero = -bottom / (top - bottom)  # height of zero, as a fraction of the axes
    inset = ax.inset_axes([0.60, 0.13, 0.38, zero - 0.17])
    amax = np.abs(a).max()
    inset.bar(range(len(a)), a.to_numpy(), width=0.7, linewidth=0.5, edgecolor="k",
              color=[COLORS[s] for s in a.index], alpha=0.85)
    inset.axhline(0.0, color="k", linewidth=0.6)
    inset.set_xticks(range(len(a)), [LABELS[s] for s in a.index], size=9.5 if len(a) > 3 else 10.5)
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


def plot_alignment_2d(result: sb.BiasFit, path: Path, by_affinity: bool = False) -> None:
    """2D: latent plane with the z of each outlet and the direction of each a_j.

    The outlets are coloured by the external label or, with ``by_affinity``,
    by the candidate they have the highest affinity with.
    """
    fig, ax = plt.subplots(figsize=(4.8, 4.8), dpi=300)
    zs = result.z.to_numpy() / np.abs(result.z.to_numpy()).max()
    directions = result.a.div(np.linalg.norm(result.a.to_numpy(), axis=1), axis=0)
    ax.axhline(0, color="grey", linewidth=0.75, alpha=0.75)
    ax.axvline(0, color="grey", linewidth=0.75, alpha=0.75)
    colors, handles = outlet_colors(result, result.z.index, by_affinity, 0.75)
    ax.scatter(zs[:, 0], zs[:, 1], c=colors, s=30, edgecolor="k", linewidth=0.5, zorder=3)
    for subject, (x, y) in directions.iterrows():
        ax.annotate("", xy=(x, y), xytext=(0, 0), zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=COLORS[subject], linewidth=1.5, mutation_scale=12))
        ax.annotate(LABELS[subject], (x, y), xytext=(4 * np.sign(x), 4 * np.sign(y)), textcoords="offset points",
                    ha="left" if x >= 0 else "right", va="bottom" if y >= 0 else "top",
                    color=COLORS[subject], fontsize=8, fontweight="bold")
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$z_1 \,\backslash\, a_1$", size=14)
    ax.set_ylabel(r"$z_2 \,\backslash\, a_2$", size=14)
    ax.legend(handles=handles, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15),
              ncol=1 if max(len(h.get_label()) for h in handles) > 15 else min(len(handles), 3), frameon=False)
    ax.grid(True, alpha=0.15)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_candidate_odds(result: sb.BiasFit, path: Path) -> None:
    """Context e^{2b_j} (left) and valence load e^{t_j} (right), in the same order (by a_1)."""
    order = result.a["dim_1"].sort_values().index
    fig, axes = plt.subplots(1, 2, figsize=(7.5 if len(order) > 3 else 7, 3), dpi=300)
    for ax, values, factor, label, letter in [
        (axes[0], result.b, 2, r"Context ($e^{2b_j}$)", "a"),
        (axes[1], result.t, 1, r"Valence load ($e^{t_j}$)", "b"),
    ]:
        odds = np.exp(factor * values[order].to_numpy())
        ax.bar(range(len(order)), odds - 1, bottom=1, width=0.65, linewidth=0.6, edgecolor="k",
               color=[COLORS[s] for s in order], alpha=0.85)
        ax.set_yscale("log")
        limits = odds_limits(odds, 1.3)
        ax.set_ylim(*limits)
        odds_axis(ax.yaxis, limits)
        ax.set_xticks(range(len(order)), [LABELS[s] for s in order], size=9 if len(order) > 3 else 10)
        ax.axhline(1.0, color="k", linewidth=0.6)
        set_odds_label(ax, label)
        ax.tick_params(axis="y", labelsize=9)
        ax.grid(True, axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        tag(ax, letter)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# --- Tables -------------------------------------------------------------------


def outlet_table(result: sb.BiasFit, tensor: sb.MentionTensor) -> pd.DataFrame:
    counts = tensor.counts
    labels = {**{o: "Supportive of the government" for o in GOVERNMENT}, **{o: "Critical of the government" for o in OPPOSITION}}
    d = result.n_dimensions
    table = pd.DataFrame({f"z_{k + 1}": result.z[f"dim_{k + 1}"] for k in range(d)})
    table = table.assign(v=result.v, u=result.u, **{"e^2v": np.exp(2 * result.v), "e^u": np.exp(result.u)})
    values = affinity(result)
    table = table.join(values.add_prefix("affinity_"))
    table["favored_candidate"] = values.idxmax(axis=1).map(LABELS)
    table["label"] = [labels.get(o, "") for o in table.index]
    table["mentions"] = counts.sum(axis=(1, 2))
    table["neutral_fraction"] = counts[..., 1].sum(axis=1) / counts.sum(axis=(1, 2))
    return table.sort_values("z_1")


def subject_table(result: sb.BiasFit, tensor: sb.MentionTensor) -> pd.DataFrame:
    counts = tensor.counts
    d = result.n_dimensions
    table = pd.DataFrame({f"a_{k + 1}": result.a[f"dim_{k + 1}"] for k in range(d)})
    table = table.assign(b=result.b, t=result.t, **{"e^2b": np.exp(2 * result.b), "e^t": np.exp(result.t)})
    table["mentions"] = counts.sum(axis=(0, 2))
    table["neutral_fraction"] = counts[..., 1].sum(axis=0) / counts.sum(axis=(0, 2))
    return table.rename(index=LABELS).sort_values("a_1")


def run(case: str, dimensions: int, restarts: int, seed: int) -> tuple[dict, str]:
    outdir = case_dir(case, dimensions)
    outdir.mkdir(parents=True, exist_ok=True)
    tensor = load(case)
    counts = tensor.counts
    k = tensor.n_subjects
    saturated = k <= dimensions + 1
    print(f"{case} {dimensions}D: {tensor.n_outlets} outlets x {k} candidates, {tensor.n_mentions} mentions,"
          f" {counts[..., 1].sum() / counts.sum():.1%} neutral{' (saturated)' if saturated else ''}")
    result = fit(tensor, restarts, seed, dimensions)
    print(f"  Spread of losses across restarts (sign block): {np.ptp(result.losses):.1e}")
    check_conventions(result)

    print("  Candidate each outlet favours most (z_i . a_j):")
    plot_favored(result, outdir / "Figure_favored.pdf")
    if dimensions == 1:
        plot_alignment_1d(result, outdir / "Figure_alignment.pdf")
        plot_alignment_1d(result, outdir / "Figure_alignment_affinity.pdf", by_affinity=True)
    else:
        plot_alignment_2d(result, outdir / "Figure_alignment.pdf")
        plot_alignment_2d(result, outdir / "Figure_alignment_affinity.pdf", by_affinity=True)
    plot_outlet_odds(result, outdir / "Figure_outlets.pdf")
    plot_candidate_odds(result, outdir / "Figure_candidates.pdf")
    test = validation(result)
    plot_validation(test, outdir / "Figure_validation.pdf")

    outlets, subjects = outlet_table(result, tensor), subject_table(result, tensor)
    outlets.to_csv(outdir / "outlets.csv")
    subjects.to_csv(outdir / "candidates.csv")
    favored = outlets["favored_candidate"].value_counts()
    summary = {
        "case": case,
        "dimensions": dimensions,
        "outlets": tensor.n_outlets,
        "candidates": k,
        "saturated": saturated,
        "mentions": tensor.n_mentions,
        "neutral_fraction": counts[..., 1].sum() / counts.sum(),
        "xi0": result.xi0,
        "e^xi0": np.exp(result.xi0),
        "log_likelihood_sign": result.log_likelihood_sign,
        "log_likelihood_evaluative": result.log_likelihood_evaluative,
        "variance_fraction_axis_1": float(np.diag(result.z.to_numpy().T @ result.z.to_numpy())[0]),
        "p_validation": test[2],
        **{f"outlets_favoring_{s}": int(favored.get(s, 0)) for s in subjects.index},
    }
    pd.Series(summary).to_csv(outdir / "summary.csv", header=False)
    print(f"  xi0 = {result.xi0:.3f}")
    print(subjects.round(3).to_string())
    print(f"  Figures and tables in {outdir}\n")
    section = (
        f"## {case}, {dimensions}D\n\n"
        f"{tensor.n_outlets} outlets x {k} candidates, {tensor.n_mentions} mentions"
        f" ({summary['neutral_fraction']:.1%} neutral){', saturated' if saturated else ''}."
        f" xi0 = {result.xi0:.3f} (e^xi0 = {np.exp(result.xi0):.3f})."
        f" Government/opposition validation: p = {test[2]:.4f}.\n\n"
        f"### Candidates\n\n{markdown_table(subjects)}\n\n### Outlets (sorted by z_1)\n\n"
        f"{markdown_table(outlets.drop(columns=[c for c in outlets.columns if c.startswith('affinity_')]))}\n\n"
    )
    return summary, section


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", nargs="+", default=list(CASES), choices=list(CASES))
    parser.add_argument("--dimensions", type=int, nargs="+", default=[1, 2], choices=(1, 2))
    parser.add_argument("--restarts", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    summaries, sections = [], []
    for case in args.cases:
        for d in CASES[case][1]:
            if d in args.dimensions:
                summary, section = run(case, d, args.restarts, args.seed)
                summaries.append(summary)
                sections.append(section)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "parameters.md"
    path.write_text(
        "# Inferred parameters, Argentina 2023\n\n"
        "Model: q_ij = a_j . z_i + b_j + v_i (sign) and xi_ij = xi0 + u_i + t_j (evaluative).\n"
        "Conventions: sum(z) = sum(a) = sum(v) = sum(u) = sum(t) = 0, sum|z|^2 = 1, z^T z diagonal"
        " and decreasing, Página/12 with z_1 < 0.\n\n" + "".join(sections)
    )
    print("Summary:")
    print(pd.DataFrame(summaries).set_index(["case", "dimensions"]).T.to_string(float_format=lambda x: f"{x:.4g}"))
    print(f"\nAll parameters in {path}")


if __name__ == "__main__":
    main()
