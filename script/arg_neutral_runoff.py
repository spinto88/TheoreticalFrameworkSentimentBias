"""Segunda vuelta argentina 2023 (1D) con el modelo con neutros.

Repite con ``sb.fit_neutral`` la validación de arg_runoff.py sobre
``data/DataArg/datos_balottage_1d.json`` (Massa contra Milei), con las mismas
convenciones (Página/12 con z < 0) y las mismas etiquetas externas Left/Right
(Tabla VII del suplementario):

    - el eje separa a los candidatos: a_Milei > 0 > a_Massa;
    - test exacto de pares con la misma etiqueta y el mismo signo de z;
    - Mann-Whitney, z de los Left menor que el de los Right.

Con ``--tono`` incluye el tono por medio v_i. Con dos candidatos el bloque
de signo queda saturado y sum(a) = 0 obliga a a_Massa = -a_Milei: z_i es
entonces cuánto más favorable es el medio a Milei que a Massa, más allá de
su tono, una reparametrización de los datos. Sin tono, el mejor ajuste no
separa a los candidatos (a_Massa y a_Milei del mismo signo) y el script
falla en esa verificación.

Guarda ``script/output/neutral/runoff[_tone]/FigureS8.pdf`` (z coloreado por
etiqueta, a y b), ``FigureS9_right.pdf`` (el test exacto) y
``parametros.csv``.

Uso (desde cualquier directorio, con el virtualenv activado):

    python script/arg_neutral_runoff.py
"""

import argparse
import itertools

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from scipy.stats import mannwhitneyu

import sentiment_bias as sb
from arg_runoff import (
    CANDIDATE_COLORS, DATA, LABEL_COLORS, LEFT, NAMES, RIGHT, SIGN_REFERENCE,
    check_conventions, same_sign_pairs,
)
from us_common import OUTPUT, TOL, bar_panel, compose_panels


def check_tone_conventions(result: sb.NeutralFit) -> None:
    """Convenciones con tono: sum(z) = 0, sum(z^2) = 1, sum(a) = sum(v) = 0, q - b - v = z a."""
    z, a, b, v = result.z["dim_1"], result.a["dim_1"], result.b, result.c
    q = result.log_odds()
    assert np.isclose(z.sum(), 0, atol=1e-10) and np.isclose((z**2).sum(), 1, atol=1e-10)
    assert np.isclose(a.sum(), 0, atol=1e-10) and np.isclose(v.sum(), 0, atol=1e-10)
    assert np.allclose(b, q.mean(axis=0), atol=1e-10), "b_j != promedio_i q_ij"
    assert np.allclose(q.sub(b, axis=1).sub(v, axis=0), np.outer(z, a), atol=1e-10), "q - b - v != z a"
    assert z[SIGN_REFERENCE] < 0, f"z[{SIGN_REFERENCE}] = {z[SIGN_REFERENCE]:+.4f}"
    assert a["milei"] > 0 > a["massa"], f"a = {a.to_dict()}: el eje no separa a los candidatos"
    difference = q["milei"] - q["massa"]
    assert np.allclose(z * (a["milei"] - a["massa"]), difference - difference.mean(), atol=1e-10)
    print("Convenciones verificadas (con tono):")
    print(f"  sum(z) = {z.sum():+.1e}   sum(z^2) = {(z**2).sum():.10f}   sum(a) = {a.sum():+.1e}"
          f"   sum(v) = {v.sum():+.1e}")
    print(f"  a = {a.round(3).to_dict()}   b = {b.round(3).to_dict()}")
    print("  z_i es proporcional a (q_Milei - q_Massa) centrado: verificado")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--restarts", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tono", action="store_true", help="incluir el tono por medio v_i")
    args = parser.parse_args()
    outdir = OUTPUT / "neutral" / ("runoff_tone" if args.tono else "runoff")
    outdir.mkdir(parents=True, exist_ok=True)

    tensor = sb.read_json(DATA)
    counts = tensor.counts
    print(f"{tensor.n_outlets} medios x {tensor.n_subjects} candidatos, {tensor.n_mentions} menciones, "
          f"{counts[..., 1].sum() / counts.sum():.1%} neutras")
    result = sb.fit_neutral(tensor, n_dimensions=1, n_restarts=args.restarts,
                            sign_reference_outlet=SIGN_REFERENCE, sign_reference_positive=False,
                            tol=TOL, seed=args.seed, outlet_tone=args.tono)
    print(f"Rango de pérdidas entre restarts (bloque de signo): {np.ptp(result.losses):.2e}")
    if args.tono:
        check_tone_conventions(result)
    else:
        check_conventions(result)
    assert np.isclose(result.u.sum(), 0, atol=1e-10) and np.isclose(result.t.sum(), 0, atol=1e-10)
    print(f"  eta0 = {result.eta0:+.3f}   t = {result.t.round(3).to_dict()}")

    z = result.z["dim_1"].sort_values()
    a = result.a["dim_1"].sort_values()
    b = result.b[a.index]
    labels = {**{o: "Left" for o in LEFT}, **{o: "Right" for o in RIGHT}}

    panels = [outdir / f"FigureS8_{p}.pdf" for p in ("top", "bottom_left", "bottom_right")]
    fig, ax = plt.subplots(figsize=(8, 3.5), dpi=300)
    ax.bar(range(len(z)), z.to_numpy(), linewidth=0.75, edgecolor="k",
           color=[LABEL_COLORS[labels.get(o, "Unclassified")] for o in z.index])
    ax.set_xticks(range(len(z)), z.index, rotation=90, size=9)
    ax.axhline(0.0, color="grey", linewidth=0.75, alpha=0.75)
    ax.set_ylabel("z", size=24, rotation=0, labelpad=8)
    ax.grid(True, alpha=0.15)
    ax.legend(handles=[Patch(color=c, label=l) for l, c in LABEL_COLORS.items()], fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(panels[0])
    plt.close(fig)
    bar_panel(a.to_numpy(), [NAMES[s] for s in a.index], [CANDIDATE_COLORS[s] for s in a.index],
              "a", (3, 2), 8, 16, panels[1])
    bar_panel(b.to_numpy(), [NAMES[s] for s in b.index], "lightgray", "b", (3, 2), 8, 16, panels[2])
    compose_panels(*panels, outdir / "FigureS8.pdf")

    labelled = LEFT + RIGHT
    signs = np.sign(result.z.loc[labelled, "dim_1"].to_numpy())
    observed = same_sign_pairs(signs, np.array([o in LEFT for o in labelled]))
    null = np.array([
        same_sign_pairs(signs, np.isin(np.arange(len(labelled)), combo))
        for combo in itertools.combinations(range(len(labelled)), len(LEFT))
    ])
    p_pairs = float((null >= observed).mean())
    n_pairs = len(LEFT) * (len(LEFT) - 1) // 2 + len(RIGHT) * (len(RIGHT) - 1) // 2
    mw = mannwhitneyu(z[LEFT], z[RIGHT], alternative="less")
    print("\nValidación contra las etiquetas externas:")
    print(f"  pares con misma etiqueta y mismo signo: {observed} de {n_pairs}"
          f" (nulo: media {null.mean():.1f}), p exacto = {p_pairs:.3f}")
    print(f"  Mann-Whitney, z(Left) < z(Right): U = {mw.statistic:.0f}, p = {mw.pvalue:.4f}")

    fig, ax = plt.subplots(figsize=(4.5, 3), dpi=300)
    bins = np.arange(null.min() - 0.5, null.max() + 1.5)
    ax.hist(null, bins=bins, weights=np.full(len(null), 1 / len(null)), color="blue", alpha=0.7)
    ax.axvline(observed, color="red", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Number of same-sign pairs", size=11)
    ax.set_ylabel("Fraction of label permutations", size=10)
    ax.set_title(f"p = {p_pairs:.3f}", size=10)
    ax.grid(True, alpha=0.15)
    fig.tight_layout()
    fig.savefig(outdir / "FigureS9_right.pdf")
    plt.close(fig)

    result.outlets.rename(columns={"dim_1": "z"}).to_csv(outdir / "parametros.csv")
    print(f"\nFiguras en {outdir}")


if __name__ == "__main__":
    main()
