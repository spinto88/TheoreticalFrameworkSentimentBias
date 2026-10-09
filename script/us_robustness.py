"""Rehace la figura de robustez del material suplementario (Fig. S2).

Para cada fracción de menciones conservada, toma ``--n-subsamples``
submuestras aleatorias (sb.thin, hipergeométrica multivariada), reajusta el
modelo y calcula la Spearman entre los z de la submuestra y los del ajuste
con todos los datos. Grafica la media y el desvío por fracción.

Todos los ajustes usan la misma convención de signo (Breitbart con z > 0),
así que la Spearman se toma con signo, sin valor absoluto: una submuestra que
invirtiera el eje contaría como correlación negativa, no se escondería.

Al final verifica la afirmación del suplementario: con el 40% de los datos la
Spearman supera 0.80. Guarda la figura en ``script/output/SM/FigureS2.pdf``
y las Spearman de cada submuestra en ``FigureS2.csv``.

Uso (desde cualquier directorio, con el virtualenv activado; tarda unos
minutos con los valores por defecto):

    python script/us_robustness.py
    python script/us_robustness.py --year 2020 --n-subsamples 50
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import sentiment_bias as sb
from us_common import OUTPUT, YEARS, fit, fit_year

CLAIM_FRACTION = 0.4
CLAIM_THRESHOLD = 0.80


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--year", type=int, default=2024, choices=YEARS)
    parser.add_argument("--fractions", type=float, nargs="+",
                        default=[round(f, 2) for f in np.arange(0.1, 1.0, 0.1)])
    parser.add_argument("--n-subsamples", type=int, default=20)
    parser.add_argument("--restarts", type=int, default=10, help="restarts del ajuste completo")
    parser.add_argument("--subsample-restarts", type=int, default=3, help="restarts en cada submuestra")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    outdir = OUTPUT / "SM"
    outdir.mkdir(parents=True, exist_ok=True)

    full, _ = fit_year(args.year, args.restarts, args.seed)
    tensor = full.data
    z_full = full.z["dim_1"]

    rows = []
    for fraction in args.fractions:
        for s in range(args.n_subsamples):
            sub = fit(sb.thin(tensor, fraction, seed=s), args.subsample_restarts, seed=s)
            rho = spearmanr(sub.z["dim_1"].loc[z_full.index], z_full).statistic
            rows.append({"fraction": fraction, "subsample": s, "spearman": rho,
                         "n_mentions": sub.data.n_mentions})
        values = pd.Series([r["spearman"] for r in rows if r["fraction"] == fraction])
        print(f"  fracción {fraction:.2f}: Spearman media {values.mean():.3f}, desvío {values.std():.3f},"
              f" mín {values.min():.3f}")

    results = pd.DataFrame(rows)
    results.to_csv(outdir / "FigureS2.csv", index=False)
    stats = results.groupby("fraction")["spearman"].agg(["mean", "std", "min"])
    # La fracción 1 es el ajuste completo: Spearman 1 por definición.
    stats.loc[1.0] = [1.0, 0.0, 1.0]
    stats = stats.sort_index()

    fig, ax = plt.subplots(figsize=(5, 3), dpi=300)
    ax.errorbar(stats.index, stats["mean"], yerr=stats["std"], fmt="o-", color="k",
                markersize=4, linewidth=1, capsize=3)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0.80, 1.05)
    ax.set_xlabel("Fraction of the data", size=12)
    ax.set_ylabel("Spearman r", size=12)
    ax.grid(True, alpha=0.15)
    fig.tight_layout()
    fig.savefig(outdir / "FigureS2.pdf")
    plt.close(fig)

    claim = results[np.isclose(results["fraction"], CLAIM_FRACTION)]["spearman"]
    if claim.empty:
        print(f"\nNo se evaluó la fracción {CLAIM_FRACTION}: no se verifica la afirmación.")
    else:
        ok = claim.mean() > CLAIM_THRESHOLD
        print(f"\nVerificación: con el {CLAIM_FRACTION:.0%} de los datos la Spearman supera {CLAIM_THRESHOLD}")
        print(f"  [{'PASA ' if ok else 'FALLA'}] media {claim.mean():.3f}, mínimo {claim.min():.3f}"
              f" ({(claim > CLAIM_THRESHOLD).mean():.0%} de las submuestras por encima)")
    print(f"Figura en {outdir / 'FigureS2.pdf'}, Spearman por submuestra en {outdir / 'FigureS2.csv'}")


if __name__ == "__main__":
    main()
