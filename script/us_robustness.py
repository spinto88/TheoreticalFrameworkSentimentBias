"""United States: robustness to subsampling (Fig. S2).

For each fraction of mentions kept, draws ``--n-subsamples`` random
subsamples (sb.thin, multivariate hypergeometric), refits the model (the same
``fit`` as ``us_analysis.py``) and computes the Spearman correlation with the
full fit of

    z   ideological position of each outlet (sign block)
    v   tone of each outlet (sign block)
    u   valence propensity of each outlet (evaluative block)

Every fit uses the same sign convention (Breitbart with z > 0), so the
Spearman correlation is signed: a subsample that flipped the axis would show
up as a negative correlation rather than be hidden.

Writes to ``script/output/us/<year>/`` the figure ``FigureS2.pdf`` (mean and
standard deviation per fraction) and the correlations of every subsample in
``FigureS2.csv``. The 2024 figure is also copied to
``script/output/Supplementary_material/FigureS_robustness.pdf``.

Usage (from any directory, with the virtual environment activated; takes a
few minutes per year):

    python script/us_robustness.py
    python script/us_robustness.py --years 2016 2020 2024 --n-subsamples 50
"""

import argparse
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import sentiment_bias as sb
from us_analysis import OUTDIR, PAPER_YEAR, SM_DIR, check_conventions, fit
from us_common import YEARS, load

PARAMETERS = {"z": "steelblue", "v": "seagreen", "u": "darkorange"}
# The Spearman correlation of e^{2v} and e^{u} is that of v and u (exp is monotonic).
LEGEND = {"z": r"Ideological position ($z_i$)", "v": r"Tone ($e^{2v_i}$)", "u": r"Valence propensity ($e^{u_i}$)"}


def outlet_parameters(result: sb.BiasFit) -> pd.DataFrame:
    return pd.DataFrame({"z": result.z["dim_1"], "v": result.v, "u": result.u})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", type=int, nargs="+", default=[2024], choices=YEARS)
    parser.add_argument("--fractions", type=float, nargs="+",
                        default=[round(f, 2) for f in np.arange(0.1, 1.0, 0.1)])
    parser.add_argument("--n-subsamples", type=int, default=20)
    parser.add_argument("--restarts", type=int, default=10, help="restarts of the full fit")
    parser.add_argument("--subsample-restarts", type=int, default=3, help="restarts of each subsample fit")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    for year in args.years:
        outdir = OUTDIR / str(year)
        outdir.mkdir(parents=True, exist_ok=True)
        tensor, _ = load(year)
        print(f"{year}: {tensor.n_outlets} outlets x {tensor.n_subjects} candidates, {tensor.n_mentions} mentions")
        full = fit(tensor, args.restarts, args.seed)
        check_conventions(full)
        reference = outlet_parameters(full)

        rows = []
        for fraction in args.fractions:
            for s in range(args.n_subsamples):
                sub = outlet_parameters(fit(sb.thin(tensor, fraction, seed=s), args.subsample_restarts, s))
                rows.append({"fraction": fraction, "subsample": s,
                             **{p: spearmanr(sub[p], reference[p]).statistic for p in PARAMETERS}})
            df = pd.DataFrame([r for r in rows if r["fraction"] == fraction])
            print(f"  fraction {fraction:.1f}: " + "   ".join(
                f"{p} mean {df[p].mean():.3f} (min {df[p].min():.3f})" for p in PARAMETERS))

        results = pd.DataFrame(rows)
        results.to_csv(outdir / "FigureS2.csv", index=False)
        stats = results.groupby("fraction")[list(PARAMETERS)].agg(["mean", "std"])

        fig, ax = plt.subplots(figsize=(5, 3), dpi=300)
        for p, color in PARAMETERS.items():
            x = np.append(stats.index, 1.0)  # fraction 1 is the full fit: Spearman 1
            ax.errorbar(x, np.append(stats[(p, "mean")], 1.0), yerr=np.append(stats[(p, "std")], 0.0),
                        fmt="o-", color=color, markersize=4, linewidth=1, capsize=3, label=LEGEND[p])
        ax.set_xlim(0, 1.02)
        ax.set_xlabel("Fraction of the data", size=12)
        ax.set_ylabel("Spearman coefficient", size=12)
        ax.legend(fontsize=9, loc="lower right")
        ax.grid(True, alpha=0.15)
        fig.tight_layout()
        fig.savefig(outdir / "FigureS2.pdf")
        plt.close(fig)
        if year == PAPER_YEAR:
            SM_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy(outdir / "FigureS2.pdf", SM_DIR / "FigureS_robustness.pdf")
        print(f"  Figure saved to {outdir / 'FigureS2.pdf'}\n")


if __name__ == "__main__":
    main()
