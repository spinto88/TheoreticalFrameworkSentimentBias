"""Figura A1 del Apéndice A con el modelo con neutros: recuperación con datos sintéticos.

Simula conteos con ``sb.simulate_neutral`` a partir de parámetros conocidos,
ajusta con ``sb.fit_neutral`` y compara lo verdadero con lo estimado. El
bloque de signo usa los mismos parámetros que el test del modelo original
(synthetic_recovery.py); el bloque evaluativo agrega una mayoría de
menciones neutras, como en los datos reales:

    m = 20 medios, z equiespaciados en [-2, 2], u equiespaciados en [-1, 1]
    k = 3 sujetos,  a equiespaciados en [-1, 1], t equiespaciados en [-0.5, 0.5]
    b ~ Normal(0, 0.05),  eta0 = -0.4  (≈ 60 % de neutras)
    menciones por par (i, j) ~ Poisson(100)
    cotas de los parámetros [-5, 5]

q_ij y eta_ij no dependen de ninguna convención, así que se comparan
directamente. u y t equiespaciados ya suman cero, que es la convención del
ajuste, así que también se comparan directo; z, a y b se llevan a la
convención del ajuste con sb.model.canonicalize.

Guarda ``script/output/neutral/FigureA1.pdf``: q_ij (izquierda) y eta_ij
(derecha), verdaderos contra estimados.

Uso (desde cualquier directorio, con el virtualenv activado):

    python script/synthetic_recovery_neutral.py
    python script/synthetic_recovery_neutral.py --seed 7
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
U_RANGE = (-1.0, 1.0)
T_RANGE = (-0.5, 0.5)
B_SD = 0.05
ETA0 = -0.4
MEAN_MENTIONS = 100
BOUNDS = (-5.0, 5.0)


def agreement(true: np.ndarray, fit: np.ndarray) -> tuple[float, float, float]:
    """Spearman, Pearson y RMSE entre dos arreglos."""
    true, fit = np.ravel(true), np.ravel(fit)
    return (spearmanr(true, fit).statistic, pearsonr(true, fit).statistic,
            float(np.sqrt(np.mean((fit - true) ** 2))))


def scatter(ax, true, fit, color) -> None:
    ax.scatter(np.ravel(true), np.ravel(fit), s=25, color=color, edgecolor="k",
               linewidth=0.4, alpha=0.8, zorder=2)


def finish(ax, lim, name) -> None:
    ax.plot([-lim, lim], [-lim, lim], color="grey", linewidth=0.75, linestyle="--", zorder=1)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel(f"Expected values of ${name}$", size=12)
    ax.set_ylabel(f"Predicted values of ${name}$", size=12)
    ax.grid(True, alpha=0.15)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0, help="semilla de b y de los conteos")
    parser.add_argument("--restarts", type=int, default=10)
    args = parser.parse_args()
    outdir = OUTPUT / "neutral"
    outdir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    z_true = np.linspace(*Z_RANGE, M)
    a_true = np.linspace(*A_RANGE, K)
    b_true = rng.normal(0.0, B_SD, K)
    u_true = np.linspace(*U_RANGE, M)
    t_true = np.linspace(*T_RANGE, K)
    q_true = np.outer(z_true, a_true) + b_true
    eta_true = sb.model_neutral.evaluative_logit(ETA0, u_true, t_true)

    tensor = sb.simulate_neutral(z_true, a_true, b_true, ETA0, u_true, t_true,
                                 n_mentions="poisson", mean_mentions=MEAN_MENTIONS, seed=rng)
    reference = tensor.outlets[int(np.argmax(z_true))]
    options = dict(n_dimensions=1, n_restarts=args.restarts, bounds=BOUNDS,
                   sign_reference_outlet=reference, tol=TOL, seed=args.seed)
    result = sb.fit_neutral(tensor, **options)

    counts = tensor.counts
    pairs = counts.sum(axis=2)
    neutral_share = counts[..., 1] / pairs
    print("Parámetros usados:")
    print(f"  m = {M} medios, k = {K} sujetos, semilla {args.seed}")
    print(f"  z = linspace{Z_RANGE}, a = {np.round(a_true, 3).tolist()}, b ~ N(0, {B_SD}) = {np.round(b_true, 4).tolist()}")
    print(f"  u = linspace{U_RANGE}, t = {np.round(t_true, 3).tolist()}, eta0 = {ETA0}")
    print(f"  menciones por par ~ Poisson({MEAN_MENTIONS}): media {pairs.mean():.1f},"
          f" rango {pairs.min()}–{pairs.max()}, total {tensor.n_mentions}")
    print(f"  neutras: {counts[..., 1].sum() / counts.sum():.1%} del total,"
          f" {np.mean(neutral_share > 1 / 3):.0%} de los pares por encima de 1/3")
    print(f"  ajuste: L-BFGS-B, cotas {BOUNDS}, tol {TOL:g}, {args.restarts} restarts,"
          f" rango de pérdidas del bloque de signo {np.ptp(result.losses):.1e},"
          f" {'convergió' if result.converged else 'NO CONVERGIÓ'}")

    z_c, a_c, b_c = sb.model.canonicalize(z_true[:, None], a_true[:, None], b_true,
                                          sign_reference_idx=int(np.argmax(z_true)))
    assert np.allclose(np.outer(z_c, a_c) + b_c, q_true), "canonicalize cambió q"
    assert np.isclose(u_true.sum(), 0) and np.isclose(t_true.sum(), 0), "u, t verdaderos fuera del gauge"

    q_fit = result.log_odds().to_numpy()
    eta_fit = result.evaluative_logit().to_numpy()
    print("\nRecuperación (Spearman, Pearson, RMSE):")
    for name, true, fit in [
        ("q_ij", q_true, q_fit), ("eta_ij", eta_true, eta_fit),
        ("z", z_c, result.z["dim_1"]), ("u", u_true, result.u), ("t", t_true, result.t),
    ]:
        rho, r, rmse = agreement(true, fit)
        print(f"  {name:<7} {rho:.3f}  {r:.4f}  {rmse:.3f}")
    print(f"  a:   verdadero (canónico) {np.round(a_c.ravel(), 3).tolist()}"
          f"  estimado {np.round(result.a['dim_1'].to_numpy(), 3).tolist()}")
    print(f"  b:   verdadero (canónico) {np.round(b_c, 3).tolist()}"
          f"  estimado {np.round(result.b.to_numpy(), 3).tolist()}")
    print(f"  eta0: verdadero {ETA0}  estimado {result.eta0:.3f}")
    observed = 1 - neutral_share
    print(f"  fracción evaluativa: |ajustada - observada| medio {np.abs(1 / (1 + np.exp(-eta_fit)) - observed).mean():.3f}")

    for name, true, fit in [("q_ij", q_true, q_fit), ("eta_ij", eta_true, eta_fit)]:
        slope, intercept = np.polyfit(np.ravel(true), np.ravel(fit), 1)
        print(f"  {name} estimado ~ verdadero: pendiente {slope:.3f}, ordenada {intercept:+.3f}")

    fig, (left, right) = plt.subplots(1, 2, figsize=(8, 4), dpi=300)
    scatter(left, q_true, q_fit, "steelblue")
    finish(left, 1.1 * max(np.abs(q_true).max(), np.abs(q_fit).max()), "q_{ij}")
    scatter(right, eta_true, eta_fit, "darkorange")
    finish(right, 1.1 * max(np.abs(eta_true).max(), np.abs(eta_fit).max()), r"\eta_{ij}")
    fig.tight_layout()
    fig.savefig(outdir / "FigureA1.pdf")
    plt.close(fig)
    print(f"\nFigura guardada en {outdir / 'FigureA1.pdf'}")


if __name__ == "__main__":
    main()
