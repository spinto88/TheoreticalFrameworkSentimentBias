"""Robustness of the 2D fit of Argentina 2023 (general election).

Uses the same fit as ``arg_analysis.py`` (2D, with outlet tone) and measures:

1. Initialisation: ``--n-inits`` single-restart fits, compared with the
   reference (q_ij and z_i).
2. Subsampling: ``--n-subsamples`` subsamples for each fraction in
   ``--fractions`` (sb.thin, multivariate hypergeometric), measuring
   - the order of the b_j;
   - the assignment of each outlet to the candidate it favours more than
     the average outlet, beyond its tone, argmax_j z_i . a_j, and between
     which candidates it changes;
   - evaluative block: Spearman of u with the reference and order of the t_j.

The angles between the a_j are not measured: with the tone, sum(a) = 0
forces the geometry of the three candidates.

At the end it prints each claim with PASS/FAIL and writes the metrics of
every subsample to ``script/output/arg/general/2d/robustness.csv``.

Usage (from any directory, with the virtual environment activated; takes a
few minutes):

    python script/arg_robustness.py
"""

import argparse
import collections

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import sentiment_bias as sb
from arg_analysis import DATA, LABELS, affinity, case_dir, fit

OUTDIR = case_dir("general", 2)


def assignment(result: sb.BiasFit) -> np.ndarray:
    """Candidate each outlet favours more than the average outlet, beyond its tone."""
    return affinity(result).idxmax(axis=1).to_numpy()


def order(values: pd.Series) -> tuple[str, ...]:
    return tuple(values.sort_values().index)


def check(label: str, ok: bool, detail: str) -> bool:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}: {detail}")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--restarts", type=int, default=10, help="restarts of the reference fit")
    parser.add_argument("--n-inits", type=int, default=15)
    parser.add_argument("--n-subsamples", type=int, default=20)
    parser.add_argument("--subsample-restarts", type=int, default=5)
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.8, 0.6, 0.4])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    OUTDIR.mkdir(parents=True, exist_ok=True)

    tensor = sb.read_json(DATA)
    print(f"{tensor.n_outlets} outlets x {tensor.n_subjects} candidates, {tensor.n_mentions} mentions")
    ref = fit(tensor, args.restarts, args.seed)
    ref_z, ref_q = ref.z.to_numpy(), ref.log_odds().to_numpy()
    ref_b, ref_t, ref_assign = order(ref.b), order(ref.t), assignment(ref)
    print(f"Reference: order of b {' < '.join(LABELS[s] for s in ref_b)}")
    print(f"           order of t {' < '.join(LABELS[s] for s in ref_t)}")
    print(f"           outlets per candidate { {LABELS[s]: int((ref_assign == s).sum()) for s in ref.a.index} }")

    print(f"\n1. Initialisation: {args.n_inits} single-restart fits")
    inits = [fit(tensor, 1, 1000 + s) for s in range(args.n_inits)]
    init_dz = max(np.abs(r.z.to_numpy() - ref_z).max() for r in inits)
    init_dq = max(np.abs(r.log_odds().to_numpy() - ref_q).max() for r in inits)
    print(f"   max|Δz| = {init_dz:.1e}   max|Δq| = {init_dq:.1e}")

    rows = []
    swaps: dict[float, collections.Counter] = {}
    for fraction in args.fractions:
        print(f"\n2. Subsampling to {fraction:.0%}: {args.n_subsamples} subsamples")
        swaps[fraction] = collections.Counter()
        for s in range(args.n_subsamples):
            sub = fit(sb.thin(tensor, fraction, seed=s), args.subsample_restarts, s)
            assigned = assignment(sub)
            swaps[fraction].update(
                "-".join(sorted((LABELS[r], LABELS[c]))) for r, c in zip(ref_assign, assigned) if r != c
            )
            rows.append({
                "fraction": fraction,
                "subsample": s,
                "b_order_preserved": order(sub.b) == ref_b,
                "assignment_agreement": float((assigned == ref_assign).mean()),
                "u_spearman": float(spearmanr(sub.u, ref.u).statistic),
                "t_order_preserved": order(sub.t) == ref_t,
            })
        df = pd.DataFrame([r for r in rows if r["fraction"] == fraction])
        print(f"   order of b preserved       {df['b_order_preserved'].mean():.0%} of the subsamples")
        print(f"   matching assignment        mean {df['assignment_agreement'].mean():.0%}"
              f"  range {df['assignment_agreement'].min():.0%}–{df['assignment_agreement'].max():.0%}")
        total = sum(swaps[fraction].values())
        detail = ", ".join(f"{k} {v / total:.0%}" for k, v in swaps[fraction].most_common()) if total else "no changes"
        print(f"   assignment changes         {detail}")
        print(f"   Spearman of u with ref.    median {df['u_spearman'].median():.3f}  min {df['u_spearman'].min():.3f}")
        print(f"   order of t preserved       {df['t_order_preserved'].mean():.0%} of the subsamples")

    results = pd.DataFrame(rows)
    path = OUTDIR / "robustness.csv"
    results.to_csv(path, index=False)

    pair_bm = f"{LABELS['bullrich']}-{LABELS['milei']}"
    all_swaps = sum(swaps.values(), collections.Counter())
    bm_share = all_swaps[pair_bm] / max(sum(all_swaps.values()), 1)
    print("\nChecks:")
    ok = [
        check("every initialisation converges to the same solution", init_dq < 1e-4,
              f"max|Δq| = {init_dq:.1e} (threshold 1e-4)"),
        check("the order of b is preserved in almost every subsample", results["b_order_preserved"].mean() >= 0.95,
              f"{results['b_order_preserved'].mean():.0%} of the subsamples"),
        check("the pair with the most assignment changes is Bullrich-Milei",
              bool(all_swaps) and all_swaps.most_common(1)[0][0] == pair_bm, f"{bm_share:.0%} of the changes"),
        check("the order of t is preserved in every subsample", bool(results["t_order_preserved"].all()),
              f"{results['t_order_preserved'].mean():.0%} of the subsamples"),
        check("the ranking of u is stable (Spearman > 0.9 in every subsample)",
              bool((results["u_spearman"] > 0.9).all()), f"min {results['u_spearman'].min():.3f}"),
    ]
    print(f"\n{sum(ok)}/{len(ok)} checks pass. Metrics per subsample in {path}")


if __name__ == "__main__":
    main()
