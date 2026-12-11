"""EE.UU.: robustez ante el submuestreo, con el modelo definitivo (Fig. S2).

Para cada fracción de menciones conservada, toma ``--n-subsamples``
submuestras aleatorias (sb.thin, hipergeométrica multivariada), reajusta el
modelo del paper (el mismo ``fit`` que ``us_analysis.py``) y calcula la
Spearman con el ajuste completo de

    z   posición ideológica de cada medio (bloque de signo)
    v   tono de cada medio (bloque de signo)
    u   propensión evaluativa de cada medio (bloque evaluativo)

Todos los ajustes usan la misma convención de signo (Breitbart con z > 0),
así que la Spearman se toma con signo: una submuestra que invirtiera el eje
contaría como correlación negativa, no se escondería.

Guarda en ``script/output/us/<año>/`` la figura ``FigureS2.pdf`` (media y
desvío por fracción) y las Spearman de cada submuestra en ``FigureS2.csv``.
La de 2024 se copia además a
``script/output/Supplementary_material/FigureS_robustness.pdf``.

Uso (desde cualquier directorio, con el virtualenv activado; tarda unos
minutos por año):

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
# La Spearman de e^{2v} y e^{u} es la de v y u (exp es monótona).
LEGEND = {"z": r"Ideological position ($z_i$)", "v": r"Tone ($e^{2v_i}$)", "u": r"Valence propensity ($e^{u_i}$)"}


def outlet_parameters(result: sb.NeutralFit) -> pd.DataFrame:
    return pd.DataFrame({"z": result.z["dim_1"], "v": result.v, "u": result.u})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", type=int, nargs="+", default=[2024], choices=YEARS)
    parser.add_argument("--fractions", type=float, nargs="+",
                        default=[round(f, 2) for f in np.arange(0.1, 1.0, 0.1)])
    parser.add_argument("--n-subsamples", type=int, default=20)
    parser.add_argument("--restarts", type=int, default=10, help="restarts del ajuste completo")
    parser.add_argument("--subsample-restarts", type=int, default=3, help="restarts en cada submuestra")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    for year in args.years:
        outdir = OUTDIR / str(year)
        outdir.mkdir(parents=True, exist_ok=True)
        tensor, _ = load(year)
        print(f"{year}: {tensor.n_outlets} medios x {tensor.n_subjects} candidatos, {tensor.n_mentions} menciones")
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
            print(f"  fracción {fraction:.1f}: " + "   ".join(
                f"{p} media {df[p].mean():.3f} (mín {df[p].min():.3f})" for p in PARAMETERS))

        results = pd.DataFrame(rows)
        results.to_csv(outdir / "FigureS2.csv", index=False)
        stats = results.groupby("fraction")[list(PARAMETERS)].agg(["mean", "std"])

        fig, ax = plt.subplots(figsize=(5, 3), dpi=300)
        for p, color in PARAMETERS.items():
            x = np.append(stats.index, 1.0)  # la fracción 1 es el ajuste completo: Spearman 1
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
        print(f"  Figura en {outdir / 'FigureS2.pdf'}\n")


if __name__ == "__main__":
    main()
