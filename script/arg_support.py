"""Argentina 2023: distribution of media support among candidates and its transfer between rounds.

For each outlet i and candidate j, the support share is

    s_ij = e^{2 q_ij} / sum_k e^{2 q_ik},        sum_j s_ij = 1,

with q_ij = a_j . z_i + b_j + v_i. It includes the ideological alignment and
the context b_j (the climate of the whole press towards the candidate). The
outlet tone, v_i, cancels out: it adds the same to every q_ij of an outlet,
so it does not change how the outlet splits its support. Only differences
q_ij - q_ik within an outlet enter, and they depend on no convention.
Interpretation: if the outlet publishes one evaluative mention of each
candidate and exactly one is positive, s_ij is the probability that it is
the one about j.

Support of the media system: S_j = (1/m) sum_i s_ij (every outlet weighs the
same). Transfer between one round and the next:

    F_jk = (1/m) sum_i s_ij s'_ik,     sum_k F_jk = S_j,  sum_j F_jk = S'_k,

that is, the support each outlet gave j is redistributed as that outlet
splits its support in the next round. The lift, (F_jk / S_j) / S'_k, is > 1
if the support of j goes to k more than the average support of the system.

Uncertainty: parametric bootstrap of the mentions. In each replicate, the
counts of each (i, j) pair are resampled from a multinomial with the
observed proportions and the model is refitted; the 2.5 and 97.5
percentiles are reported.

Uses the 2D fits of ``arg_analysis.py`` (the same model and conventions) in
the three rounds: primary (5 candidates), general (3) and runoff (2).

Writes to ``script/output/arg/support/``:

    Figure_support.pdf/.png   S_j per round, with 95 % CI
    Figure_flows.pdf/.png     Sankey of the transfers F_jk
    support.csv               S_j with CI per round
    flows.csv                 F_jk with CI, the fraction of the support of j
                              that goes to k (F_jk / S_j) and the lift, per
                              pair of rounds
    support_by_outlet.csv     s_ij per outlet and round

Usage (from any directory, with the virtual environment activated; takes a
few minutes):

    python script/arg_support.py
    python script/arg_support.py --n-boot 200
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from scipy.special import softmax

import sentiment_bias as sb
from arg_analysis import COLORS, LABELS, OUTPUT, fit, load
from arg_sankey import NODE_WIDTH, ORDER, STAGES, band, node_positions

OUTDIR = OUTPUT / "support"


def shares(result: sb.BiasFit) -> pd.DataFrame:
    """s_ij = e^{2 q_ij} / sum_k e^{2 q_ik} of a fit, outlets x candidates."""
    q = result.log_odds()
    return pd.DataFrame(softmax(2 * q.to_numpy(), axis=1), index=q.index, columns=q.columns)


def resample(tensor: sb.MentionTensor, rng: np.random.Generator) -> sb.MentionTensor:
    """Resample the counts of each pair from a multinomial with the observed proportions."""
    counts = tensor.counts
    totals = counts.sum(axis=2)
    out = np.zeros_like(counts)
    for i, j in zip(*np.nonzero(totals)):
        out[i, j] = rng.multinomial(totals[i, j], counts[i, j] / totals[i, j])
    return sb.from_array(out, outlets=tensor.outlets, subjects=tensor.subjects)


def flows(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    """F_jk = (1/m) sum_i s_ij s'_ik: transfer of support from each candidate j to each k."""
    right = right.loc[left.index]
    return pd.DataFrame(left.to_numpy().T @ right.to_numpy() / len(left), index=left.columns, columns=right.columns)


def interval(samples: list[pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    stack = np.stack([s.to_numpy() for s in samples])
    like = samples[0]
    low, high = np.percentile(stack, [2.5, 97.5], axis=0)
    return pd.DataFrame(low, index=like.index, columns=like.columns), pd.DataFrame(high, index=like.index, columns=like.columns)


def plot_support(table: pd.DataFrame, path) -> None:
    """S_j per round, with 95 % CI."""
    fig, axes = plt.subplots(1, len(STAGES), figsize=(10, 3.4), dpi=300,
                             gridspec_kw={"width_ratios": [5, 3, 2]}, sharey=True)
    for ax, (case, title) in zip(axes, STAGES):
        r = table[table["round"] == case].set_index("candidate")
        subjects = [s for s in ORDER if s in r.index]
        r = r.loc[subjects]
        x = np.arange(len(subjects))
        ax.bar(x, 100 * r["S"], width=0.6, color=[COLORS[s] for s in subjects], edgecolor="k", linewidth=0.5,
               alpha=0.9)
        # The percentile need not contain the point estimate: clip at zero.
        yerr = [100 * (r["S"] - r["low"]).clip(lower=0), 100 * (r["high"] - r["S"]).clip(lower=0)]
        ax.errorbar(x, 100 * r["S"], yerr=yerr, fmt="none", ecolor="k", elinewidth=0.8, capsize=3)
        ax.axhline(100 / len(subjects), color="grey", linestyle="--", linewidth=0.8)
        ax.set_xticks(x, [LABELS[s] for s in subjects], size=9)
        ax.set_title(title.replace("\n", " "), size=10)
        ax.grid(True, axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Media support (%)", size=11)
    fig.legend(handles=[plt.Line2D([], [], color="grey", linestyle="--", label="Equal split")],
               loc="lower center", fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for suffix in (".pdf", ".png"):
        fig.savefig(path.with_suffix(suffix), bbox_inches="tight")
    plt.close(fig)


def plot_flows(support: dict[str, pd.Series], transfers: dict[tuple[str, str], pd.DataFrame], path) -> None:
    """Sankey with nodes S_j (in %) and bands F_jk, which are conserved at both ends."""
    gap = 3.0
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=300)
    columns = [case for case, _ in STAGES]
    positions = {case: node_positions(100 * support[case], gap) for case in columns}
    for x, (left, right) in enumerate(zip(columns, columns[1:])):
        f = 100 * transfers[(left, right)]
        out_base = {s: b + h for s, (b, h) in positions[left].items()}
        in_base = {s: b + h for s, (b, h) in positions[right].items()}
        starts, ends = {}, {}
        for source in [s for s in ORDER if s in f.index]:
            for target in [s for s in ORDER if s in f.columns]:
                out_base[source] -= f.loc[source, target]
                starts[(source, target)] = out_base[source]
        for target in [s for s in ORDER if s in f.columns]:
            for source in [s for s in ORDER if s in f.index]:
                in_base[target] -= f.loc[source, target]
                ends[(source, target)] = in_base[target]
        for (source, target), y0 in starts.items():
            h = f.loc[source, target]
            band(ax, x + NODE_WIDTH / 2, y0, h, x + 1 - NODE_WIDTH / 2, ends[(source, target)], h, COLORS[source])
    for x, (case, label) in enumerate(STAGES):
        for subject, (base, height) in positions[case].items():
            ax.add_patch(Rectangle((x - NODE_WIDTH / 2, base), NODE_WIDTH, height,
                                   facecolor=COLORS[subject], edgecolor="k", linewidth=0.6))
            side = -1 if x == 0 else 1
            ax.text(x + side * (NODE_WIDTH / 2 + 0.04), base + height / 2, f"{LABELS[subject]} {height:.0f}%",
                    ha="right" if side < 0 else "left", va="center", size=9, color=COLORS[subject],
                    fontweight="bold")
        ax.text(x, 1.5 * gap, label, ha="center", va="bottom", size=10)
    bottom = min(b for p in positions.values() for b, _ in p.values())
    ax.set_xlim(-0.75, len(STAGES) - 0.25)
    ax.set_ylim(bottom - gap, 5 * gap)
    ax.axis("off")
    fig.tight_layout()
    for suffix in (".pdf", ".png"):
        fig.savefig(path.with_suffix(suffix), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-boot", type=int, default=100)
    parser.add_argument("--restarts", type=int, default=10, help="restarts of the full fits")
    parser.add_argument("--boot-restarts", type=int, default=5, help="restarts of each replicate")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    columns = [case for case, _ in STAGES]

    tensors = {case: load(case) for case in columns}
    point = {case: shares(fit(tensors[case], args.restarts, args.seed, 2)) for case in columns}
    boot = {case: [] for case in columns}
    for b in range(args.n_boot):
        for case in columns:
            boot[case].append(shares(fit(resample(tensors[case], rng), args.boot_restarts, b, 2)))
        if (b + 1) % 10 == 0:
            print(f"  bootstrap {b + 1}/{args.n_boot}")

    support_rows, flow_rows = [], []
    support = {}
    for case in columns:
        S = point[case].mean(axis=0)
        low, high = interval([r.mean(axis=0).to_frame() for r in boot[case]])
        support[case] = S
        for s in S.index:
            support_rows.append({"round": case, "candidate": s, "S": S[s],
                                 "low": low.loc[s].iloc[0], "high": high.loc[s].iloc[0]})
    transfers = {}
    for left, right in zip(columns, columns[1:]):
        F = flows(point[left], point[right])
        low, high = interval([flows(l, r) for l, r in zip(boot[left], boot[right])])
        transfers[(left, right)] = F
        for j in F.index:
            for k in F.columns:
                flow_rows.append({"from_round": left, "to_round": right, "from": j, "to": k,
                                  "F": F.loc[j, k], "low": low.loc[j, k], "high": high.loc[j, k],
                                  "fraction_of_j": F.loc[j, k] / support[left][j],
                                  "lift": F.loc[j, k] / support[left][j] / support[right][k]})

    support_table = pd.DataFrame(support_rows)
    flow_table = pd.DataFrame(flow_rows)
    support_table.to_csv(OUTDIR / "support.csv", index=False)
    flow_table.to_csv(OUTDIR / "flows.csv", index=False)
    pd.concat([point[case].add_prefix(f"{case}_") for case in columns], axis=1).to_csv(OUTDIR / "support_by_outlet.csv")
    plot_support(support_table, OUTDIR / "Figure_support.pdf")
    plot_flows(support, transfers, OUTDIR / "Figure_flows.pdf")

    print("\nSupport (%, 95 % CI):")
    for case in columns:
        r = support_table[support_table["round"] == case]
        print(f"  {case:<10} " + "  ".join(
            f"{LABELS[s]} {100 * S:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"
            for s, S, lo, hi in zip(r["candidate"], r["S"], r["low"], r["high"])))
    for value, name in [("fraction_of_j", "fraction of each candidate's support that goes to each one, %"),
                        ("lift", "lift")]:
        print(f"\nTransfers ({name}):")
        for (left, right), g in flow_table.groupby(["from_round", "to_round"], sort=False):
            wide = g.pivot(index="from", columns="to", values=value).rename(index=LABELS, columns=LABELS)
            print(f"  {left} -> {right}\n{(wide * (100 if value == 'fraction_of_j' else 1)).round(2).to_string()}")
    print(f"\nFigures and tables in {OUTDIR}")


if __name__ == "__main__":
    main()
