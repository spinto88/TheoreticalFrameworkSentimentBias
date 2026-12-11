"""Figure A1 of the Appendix: parameter recovery from synthetic data.

Simulates counts with ``sb.simulate`` from known parameters, fits them with
``sb.fit`` and compares the true values with the estimates. Most mentions are
neutral, as in the real data:

    m = 20 outlets,  z evenly spaced in [-2, 2], u evenly spaced in [-1, 1],
                     v evenly spaced in [-0.5, 0.5] and randomly permuted
                     (so that it is uncorrelated with z)
    k = 3 subjects,  a evenly spaced in [-1, 1], t evenly spaced in [-0.5, 0.5]
    b ~ Normal(0, 0.05),  xi0 = -0.4  (≈ 60 % neutral)
    mentions per pair (i, j) ~ Poisson(100)
    parameter bounds [-5, 5]

With k = 3 and d = 1 the sign block is not saturated (k > d + 1).

q_ij and xi_ij do not depend on any convention, so they are compared
directly. The true a, v, u and t already sum to zero, which is the fit's
convention; z, a, b and v are brought to that convention anyway with
``sb.model.canonicalize_tone``.

Writes ``script/output/synthetic/FigureA1.pdf``: q_ij (left) and xi_ij
(right), true against estimated.

Usage (from any directory, with the virtual environment activated):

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
V_RANGE = (-0.5, 0.5)
U_RANGE = (-1.0, 1.0)
T_RANGE = (-0.5, 0.5)
B_SD = 0.05
XI0 = -0.4
MEAN_MENTIONS = 100
BOUNDS = (-5.0, 5.0)


def agreement(true: np.ndarray, fit: np.ndarray) -> tuple[float, float, float]:
    """Spearman, Pearson and RMSE between two arrays."""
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
    parser.add_argument("--seed", type=int, default=0, help="seed for b, v and the counts")
    parser.add_argument("--restarts", type=int, default=10)
    args = parser.parse_args()
    outdir = OUTPUT / "synthetic"
    outdir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    z_true = np.linspace(*Z_RANGE, M)
    a_true = np.linspace(*A_RANGE, K)
    b_true = rng.normal(0.0, B_SD, K)
    v_true = rng.permutation(np.linspace(*V_RANGE, M))
    u_true = np.linspace(*U_RANGE, M)
    t_true = np.linspace(*T_RANGE, K)
    q_true = np.outer(z_true, a_true) + b_true + v_true[:, None]
    xi_true = sb.model.evaluative_logit(XI0, u_true, t_true)

    tensor = sb.simulate(z_true, a_true, b_true, XI0, u_true, t_true, v=v_true,
                         n_mentions="poisson", mean_mentions=MEAN_MENTIONS, seed=rng)
    reference = int(np.argmax(z_true))
    result = sb.fit(tensor, n_dimensions=1, n_restarts=args.restarts, bounds=BOUNDS,
                    sign_reference_outlet=tensor.outlets[reference], tol=TOL, seed=args.seed,
                    outlet_tone=True)

    counts = tensor.counts
    pairs = counts.sum(axis=2)
    neutral_share = counts[..., 1] / pairs
    print("Parameters used:")
    print(f"  m = {M} outlets, k = {K} subjects, seed {args.seed}")
    print(f"  z = linspace{Z_RANGE}, a = {np.round(a_true, 3).tolist()}, b ~ N(0, {B_SD}) = {np.round(b_true, 4).tolist()}")
    print(f"  v = linspace{V_RANGE} permuted, Spearman(z, v) = {spearmanr(z_true, v_true).statistic:+.2f}")
    print(f"  u = linspace{U_RANGE}, t = {np.round(t_true, 3).tolist()}, xi0 = {XI0}")
    print(f"  mentions per pair ~ Poisson({MEAN_MENTIONS}): mean {pairs.mean():.1f},"
          f" range {pairs.min()}–{pairs.max()}, total {tensor.n_mentions}")
    print(f"  neutral: {counts[..., 1].sum() / counts.sum():.1%} of the total,"
          f" {np.mean(neutral_share > 1 / 3):.0%} of the pairs above 1/3")
    print(f"  fit: L-BFGS-B, bounds {BOUNDS}, tol {TOL:g}, {args.restarts} restarts,"
          f" spread of sign-block losses {np.ptp(result.losses):.1e},"
          f" {'converged' if result.converged else 'DID NOT CONVERGE'}")

    z_c, a_c, b_c, v_c = sb.model.canonicalize_tone(
        z_true[:, None], a_true[:, None], b_true, v_true, sign_reference_idx=reference)
    assert np.allclose(z_c @ a_c.T + b_c + v_c[:, None], q_true), "canonicalize_tone changed q"
    assert np.isclose(u_true.sum(), 0) and np.isclose(t_true.sum(), 0), "true u, t are not in the gauge"

    q_fit = result.log_odds().to_numpy()
    xi_fit = result.evaluative_logit().to_numpy()
    print("\nRecovery (Spearman, Pearson, RMSE):")
    for name, true, fit in [
        ("q_ij", q_true, q_fit), ("xi_ij", xi_true, xi_fit), ("z", z_c, result.z["dim_1"]),
        ("v", v_c, result.v), ("u", u_true, result.u), ("t", t_true, result.t),
    ]:
        rho, r, rmse = agreement(true, fit)
        print(f"  {name:<7} {rho:.3f}  {r:.4f}  {rmse:.3f}")
    print(f"  a:   true (canonical) {np.round(a_c.ravel(), 3).tolist()}"
          f"  estimated {np.round(result.a['dim_1'].to_numpy(), 3).tolist()}")
    print(f"  b:   true (canonical) {np.round(b_c, 3).tolist()}"
          f"  estimated {np.round(result.b.to_numpy(), 3).tolist()}")
    print(f"  xi0: true {XI0}  estimated {result.xi0:.3f}")
    for name, true, fit in [("q_ij", q_true, q_fit), ("xi_ij", xi_true, xi_fit)]:
        slope, intercept = np.polyfit(np.ravel(true), np.ravel(fit), 1)
        print(f"  {name} estimated ~ true: slope {slope:.3f}, intercept {intercept:+.3f}")

    fig, (left, right) = plt.subplots(1, 2, figsize=(8, 4), dpi=300)
    scatter(left, q_true, q_fit, "steelblue")
    finish(left, 1.1 * max(np.abs(q_true).max(), np.abs(q_fit).max()), "q_{ij}")
    scatter(right, xi_true, xi_fit, "darkorange")
    finish(right, 1.1 * max(np.abs(xi_true).max(), np.abs(xi_fit).max()), r"\xi_{ij}")
    fig.tight_layout()
    fig.savefig(outdir / "FigureA1.pdf")
    plt.close(fig)
    print(f"\nFigure saved to {outdir / 'FigureA1.pdf'}")


if __name__ == "__main__":
    main()
