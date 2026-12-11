"""EE.UU.: sensibilidad al ancho del prior gaussiano (respuesta al referee, punto 9).

Reajusta el modelo del paper (1D, neutros, tono por medio) cambiando el
desvío σ del prior de todos los parámetros salvo η0 (``prior_scale`` de
``fit_neutral``): σ = 0.5, 1, 2, 5 y un prior plano (sin penalización,
acotado solo por las cajas [-5, 5]). Para cada σ compara con el ajuste del
paper (σ = 1):

    Spearman de z, v y u con los de σ = 1     (rankings de los medios)
    Spearman de z con el bias score de MB/FC  (la validación externa)
    |Δq_ij| y max |Δη_ij|                     (lo que predice el modelo)
    Δℓ, log-verosimilitud sin penalizar menos la de σ = 1

|Δq_ij| se separa en dos grupos de celdas. Si el par (medio, candidato) tiene
menciones positivas y negativas, q_ij queda fijado por los datos y casi no
depende de σ. Si le faltan las de un signo (separación), el máximo de la
verosimilitud está en q = ±∞: ahí el prior, o en el prior plano la caja, es
lo único que fija el valor de q_ij.

Guarda en ``script/output/us/<año>/`` la tabla ``prior_sensitivity.csv`` y
la figura ``FigureS_prior.pdf``; la de 2024 se copia a
``script/output/Supplementary_material/FigureS_prior_sensitivity.pdf``.

Uso (desde cualquier directorio, con el virtualenv activado):

    python script/us_prior_sensitivity.py
    python script/us_prior_sensitivity.py --years 2016 2020 2024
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
from us_analysis import OUTDIR, PAPER_YEAR, SIGN_REFERENCE, SM_DIR, TOL, check_conventions
from us_common import YEARS, load

SCALES = [0.5, 1.0, 2.0, 5.0, None]  # None: prior plano
REFERENCE = 1.0
PARAMETERS = {"z": "steelblue", "v": "seagreen", "u": "darkorange"}
LEGEND = {"z": r"Ideological position ($z_i$)", "v": r"Tone ($e^{2v_i}$)", "u": r"Valence propensity ($e^{u_i}$)"}


def fit(tensor: sb.MentionTensor, prior_scale: float | None, restarts: int, seed: int) -> sb.NeutralFit:
    return sb.fit_neutral(
        tensor, n_dimensions=1, n_restarts=restarts, sign_reference_outlet=SIGN_REFERENCE,
        tol=TOL, seed=seed, outlet_tone=True, prior_scale=prior_scale,
    )


def outlet_parameters(result: sb.NeutralFit) -> pd.DataFrame:
    return pd.DataFrame({"z": result.z["dim_1"], "v": result.c, "u": result.u})


def evaluative_logits(result: sb.NeutralFit) -> np.ndarray:
    return result.eta0 + result.u.to_numpy()[:, None] + result.t.to_numpy()[None, :]


def label(scale: float | None) -> str:
    return "flat" if scale is None else f"{scale:g}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", type=int, nargs="+", default=[2024], choices=YEARS)
    parser.add_argument("--restarts", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    for year in args.years:
        outdir = OUTDIR / str(year)
        outdir.mkdir(parents=True, exist_ok=True)
        tensor, mbfc = load(year)
        bias = mbfc["bias_value"].dropna()
        print(f"{year}: {tensor.n_outlets} medios x {tensor.n_subjects} candidatos, {tensor.n_mentions} menciones")

        fits = {label(s): fit(tensor, s, args.restarts, args.seed) for s in SCALES}
        reference = fits[label(REFERENCE)]
        check_conventions(reference)
        ref_params = outlet_parameters(reference)
        ref_q, ref_eta = reference.log_odds().to_numpy(), evaluative_logits(reference)
        counts = tensor.counts
        separated = (counts[..., 0] == 0) | (counts[..., 2] == 0)
        print(f"  {separated.sum()} de {separated.size} pares sin menciones de algún signo")

        rows, dq = [], {}
        for name, result in fits.items():
            params = outlet_parameters(result)
            z = result.z["dim_1"]
            dq[name] = np.abs(result.log_odds().to_numpy() - ref_q)
            rows.append({
                "sigma": name,
                **{f"spearman_{p}": spearmanr(params[p], ref_params[p]).statistic for p in PARAMETERS},
                "spearman_z_mbfc": spearmanr(z[bias.index], bias).statistic,
                "median_abs_dq": float(np.median(dq[name])),
                "max_abs_dq_both_signs": float(dq[name][~separated].max()),
                "max_abs_dq_separated": float(dq[name][separated].max()),
                "max_abs_deta": float(np.abs(evaluative_logits(result) - ref_eta).max()),
                "delta_loglik": result.log_likelihood - reference.log_likelihood,
                "converged": result.converged,
            })
        table = pd.DataFrame(rows).set_index("sigma")
        table.to_csv(outdir / "prior_sensitivity.csv")
        with pd.option_context("display.width", 200, "display.precision", 4):
            print(table, "\n")

        fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.4), dpi=300)
        x = np.arange(len(SCALES))
        ticks = [r"$\infty$" if s is None else f"{s:g}" for s in SCALES]
        for p, color in PARAMETERS.items():
            ax.plot(x, table[f"spearman_{p}"], "o-", color=color, markersize=4, linewidth=1, label=LEGEND[p])
        ax.set_xticks(x, ticks)
        ax.set_xlabel(r"Prior standard deviation $\sigma$", size=12)
        ax.set_ylabel(r"Spearman with $\sigma = 1$", size=12)
        ax.set_ylim(0.9, 1.005)
        ax.legend(fontsize=9, loc="lower left")
        ax.grid(True, alpha=0.15)
        ax.set_title("(a)", loc="left", size=11)

        rng = np.random.default_rng(0)
        floor = 1e-4  # diferencias menores se dibujan en el piso del eje
        for i, name in enumerate(fits):
            if name == label(REFERENCE):  # Δq = 0 por definición
                continue
            for mask, color, text in ((~separated, "black", "both signs observed"),
                                      (separated, "crimson", "one sign unobserved")):
                values = np.maximum(dq[name][mask], floor)
                bx.scatter(i + rng.uniform(-0.18, 0.18, values.size), values, s=6, color=color, alpha=0.5,
                           linewidths=0, label=text if i == 0 else None)
        bx.set_yscale("log")
        bx.set_ylim(floor / 2, 100)
        bx.set_xticks(x, ticks)
        bx.set_xlabel(r"Prior standard deviation $\sigma$", size=12)
        bx.set_ylabel(r"$|q_{ij} - q_{ij}^{(\sigma=1)}|$", size=12)
        bx.legend(fontsize=9, loc="upper left", markerscale=2)
        bx.grid(True, alpha=0.15)
        bx.set_title("(b)", loc="left", size=11)
        fig.tight_layout()
        fig.savefig(outdir / "FigureS_prior.pdf")
        plt.close(fig)
        if year == PAPER_YEAR:
            SM_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy(outdir / "FigureS_prior.pdf", SM_DIR / "FigureS_prior_sensitivity.pdf")
        print(f"  Figura en {outdir / 'FigureS_prior.pdf'}\n")


if __name__ == "__main__":
    main()
