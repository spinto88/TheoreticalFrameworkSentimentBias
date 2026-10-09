"""Rehace la Figura 5 del Apéndice A: recuperación de q_ij con datos sintéticos.

Simula conteos con sb.simulate a partir de parámetros conocidos, ajusta el
modelo 1D con sb.fit y compara los q_ij verdaderos con los estimados. Los
parámetros siguen la descripción del apéndice:

    m = 20 medios, z equiespaciados en [-2, 2]
    k = 3 sujetos, a equiespaciados en [-1, 1]
    b ~ Normal(0, 0.05)
    menciones por par (i, j) ~ Poisson(100)
    cotas de los parámetros [-5, 5]

Los q_ij no dependen de ninguna convención, así que se comparan directamente.
Para comparar también z, a y b, los parámetros verdaderos se llevan a la
misma convención que el ajuste (sb.model.canonicalize, con el medio de mayor
z como referencia de signo en ambos).

Guarda ``script/output/main/Figure5.pdf``.

Uso (desde cualquier directorio, con el virtualenv activado):

    python script/synthetic_recovery.py
    python script/synthetic_recovery.py --seed 7
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr

import sentiment_bias as sb
from us_common import OUTPUT, TOL

M, K = 20, 3
Z_RANGE = (-2.0, 2.0)
A_RANGE = (-1.0, 1.0)
B_SD = 0.05
MEAN_MENTIONS = 100
BOUNDS = (-5.0, 5.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0, help="semilla de b y de los conteos")
    parser.add_argument("--restarts", type=int, default=10)
    args = parser.parse_args()
    outdir = OUTPUT / "main"
    outdir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    z_true = np.linspace(*Z_RANGE, M)
    a_true = np.linspace(*A_RANGE, K)
    b_true = rng.normal(0.0, B_SD, K)
    q_true = np.outer(z_true, a_true) + b_true

    tensor = sb.simulate(z_true, a_true, b_true, n_mentions="poisson",
                         mean_mentions=MEAN_MENTIONS, seed=rng)
    reference = tensor.outlets[int(np.argmax(z_true))]
    result = sb.fit(tensor, n_dimensions=1, n_restarts=args.restarts, bounds=BOUNDS,
                    sign_reference_outlet=reference, tol=TOL, seed=args.seed)
    q_fit = result.log_odds().to_numpy()

    pairs = tensor.counts.sum(axis=2)
    print("Parámetros usados:")
    print(f"  m = {M} medios, k = {K} sujetos, semilla {args.seed}")
    print(f"  z verdadero = linspace({Z_RANGE[0]}, {Z_RANGE[1]}, {M})")
    print(f"  a verdadero = {np.round(a_true, 3).tolist()}")
    print(f"  b verdadero ~ N(0, {B_SD}) = {np.round(b_true, 4).tolist()}")
    print(f"  menciones por par ~ Poisson({MEAN_MENTIONS}): media {pairs.mean():.1f},"
          f" rango {pairs.min()}–{pairs.max()}, total {tensor.n_mentions}")
    print(f"  ajuste: L-BFGS-B, cotas {BOUNDS}, tol {TOL:g}, {args.restarts} restarts,"
          f" rango de pérdidas {np.ptp(result.losses):.1e}")

    # Los verdaderos, en la misma convención que el ajuste.
    z_c, a_c, b_c = sb.model.canonicalize(z_true[:, None], a_true[:, None], b_true,
                                          sign_reference_idx=int(np.argmax(z_true)))
    assert np.allclose(np.outer(z_c, a_c) + b_c, q_true), "canonicalize cambió q"
    z_fit = result.z["dim_1"].to_numpy()
    a_fit = result.a["dim_1"].to_numpy()
    b_fit = result.b.to_numpy()

    rho_q = spearmanr(q_true.ravel(), q_fit.ravel()).statistic
    r_q = pearsonr(q_true.ravel(), q_fit.ravel()).statistic
    rmse_q = np.sqrt(np.mean((q_fit - q_true) ** 2))
    print("\nRecuperación:")
    print(f"  q_ij: Spearman {rho_q:.3f}, Pearson {r_q:.4f}, RMSE {rmse_q:.3f}"
          f" (q verdadero en [{q_true.min():.2f}, {q_true.max():.2f}])")
    print(f"  z:    Spearman {spearmanr(z_c.ravel(), z_fit).statistic:.3f},"
          f" max|Δz| {np.abs(z_fit - z_c.ravel()).max():.3f} (|z| canónico hasta {np.abs(z_c).max():.3f})")
    print(f"  a:    verdadero (canónico) {np.round(a_c.ravel(), 3).tolist()}  estimado {np.round(a_fit, 3).tolist()}")
    print(f"  b:    verdadero (canónico) {np.round(b_c, 3).tolist()}  estimado {np.round(b_fit, 3).tolist()}")

    fig, ax = plt.subplots(figsize=(4, 4), dpi=300)
    lim = 1.1 * max(np.abs(q_true).max(), np.abs(q_fit).max())
    ax.plot([-lim, lim], [-lim, lim], color="grey", linewidth=0.75, linestyle="--", zorder=1)
    ax.scatter(q_true.ravel(), q_fit.ravel(), s=25, color="steelblue",
               edgecolor="k", linewidth=0.4, alpha=0.8, zorder=2)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel(r"Expected values of $q_{ij}$", size=12)
    ax.set_ylabel(r"Predicted values of $q_{ij}$", size=12)
    ax.set_title(f"Spearman r: {rho_q:.3f}", size=10)
    ax.grid(True, alpha=0.15)
    fig.tight_layout()
    fig.savefig(outdir / "Figure5.pdf")
    plt.close(fig)
    print(f"\nFigura guardada en {outdir / 'Figure5.pdf'}")


if __name__ == "__main__":
    main()
