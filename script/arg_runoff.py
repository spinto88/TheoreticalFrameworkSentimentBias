"""Rehace las figuras 1D de la segunda vuelta argentina 2023 (material suplementario).

Ajusta el modelo 1D sobre ``data/DataArg/datos_balottage_1d.json`` (Massa
contra Milei) y genera, en ``script/output/SM``:

    FigureS8.pdf         z de cada medio coloreado por la etiqueta externa
                         (Tabla VII del suplementario), y a y b de cada
                         candidato; también panel por panel
    FigureS9_right.pdf   test contra un modelo nulo: pares de medios con la
                         misma etiqueta que reciben el mismo signo de z

Convenciones: las del paper (sum_i z_i = 0, sum_i z_i^2 = 1), con Página/12
como referencia de signo (z < 0), igual que en el caso 2D. El script verifica
además que a_Milei > 0 > a_Massa, es decir, que el eje separa a los
candidatos y z > 0 significa más favorable a Milei que el medio promedio.

El modelo nulo reparte las etiquetas Left/Right al azar entre los 16 medios
etiquetados. Como sólo hay C(16, 5) = 4368 repartos posibles, se enumeran
todos y el p-valor es exacto. Este test depende del origen de z (el signo se
mide respecto del medio promedio), así que se reporta también un test de
rangos (Mann-Whitney, z de los Left menor que el de los Right) que no
depende de esa elección.

Uso (desde cualquier directorio, con el virtualenv activado):

    python script/arg_runoff.py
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
from us_common import OUTPUT, ROOT, TOL, bar_panel, compose_panels

DATA = ROOT / "data" / "DataArg" / "datos_balottage_1d.json"
SIGN_REFERENCE = "Pagina12ok"

# Tabla VII del material suplementario (fuente: Media Ownership Monitor).
LEFT = ["Infobae", "cronicatelevision", "cronicadiario", "ElDestapeWeb", "Pagina12ok"]
RIGHT = ["todonoticias", "clarincom", "lanacion", "La100", "radiomitre", "LosAndesDiario",
         "LaVoz.com.ar", "Rosariotres", "ViaCordoba.com.ar", "ontvtuc", "lanacionmas"]
LABEL_COLORS = {"Right": "red", "Left": "blue", "Unclassified": "gray"}
CANDIDATE_COLORS = {"massa": "navy", "milei": "red"}
NAMES = {"massa": "Massa", "milei": "Milei"}


def check_conventions(result: sb.BiasFit) -> None:
    """Falla con AssertionError si el ajuste no respeta las convenciones."""
    z = result.z["dim_1"]
    a = result.a["dim_1"]
    b = result.b
    q = result.log_odds()

    assert np.isclose(z.sum(), 0, atol=1e-10), f"sum(z) = {z.sum():.3e}"
    assert np.isclose((z**2).sum(), 1, atol=1e-10), f"sum(z^2) = {(z**2).sum():.10f}"
    assert np.allclose(b, q.mean(axis=0), atol=1e-10), "b_j != promedio_i q_ij"
    assert np.allclose(a**2, ((q - b) ** 2).sum(axis=0), atol=1e-10), "a_j^2 != sum_i (q_ij - b_j)^2"
    assert z[SIGN_REFERENCE] < 0, f"z[{SIGN_REFERENCE}] = {z[SIGN_REFERENCE]:+.4f}"
    assert a["milei"] > 0 > a["massa"], f"a = {a.to_dict()}: el eje no separa a los candidatos"

    print("Convenciones verificadas:")
    print(f"  sum(z) = {z.sum():+.1e}   sum(z^2) = {(z**2).sum():.10f}"
          f"   max|b - <q>_i| = {np.abs(b - q.mean(axis=0)).max():.1e}")
    print(f"  z[{SIGN_REFERENCE}] = {z[SIGN_REFERENCE]:+.4f}")
    print(f"  a = {a.round(3).to_dict()}   b = {b.round(3).to_dict()}")


def same_sign_pairs(signs: np.ndarray, is_left: np.ndarray) -> int:
    """Pares de medios con la misma etiqueta y el mismo signo de z."""
    return sum(
        1 for i, j in itertools.combinations(range(len(signs)), 2)
        if is_left[i] == is_left[j] and signs[i] == signs[j]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--restarts", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    outdir = OUTPUT / "SM"
    outdir.mkdir(parents=True, exist_ok=True)

    tensor = sb.read_json(DATA)
    missing = set(LEFT + RIGHT) - set(tensor.outlets)
    assert not missing, f"Medios etiquetados que no están en los datos: {missing}"
    print(f"{tensor.n_outlets} medios x {tensor.n_subjects} candidatos, {tensor.n_mentions} menciones")
    result = sb.fit(tensor, n_dimensions=1, n_restarts=args.restarts,
                    sign_reference_outlet=SIGN_REFERENCE, sign_reference_positive=False,
                    tol=TOL, seed=args.seed)
    print(f"Rango de pérdidas entre restarts: {np.ptp(result.losses):.2e}")
    check_conventions(result)

    z = result.z["dim_1"].sort_values()
    a = result.a["dim_1"].sort_values()
    b = result.b[a.index]
    labels = {**{o: "Left" for o in LEFT}, **{o: "Right" for o in RIGHT}}

    # --- Fig. S8 -----------------------------------------------------------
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

    # --- Fig. S9 (derecha): modelo nulo exacto -----------------------------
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
    near_zero = [o for o in labelled if abs(z[o]) < 0.02]

    print("\nValidación contra las etiquetas externas:")
    print(f"  pares con misma etiqueta y mismo signo: {observed} de {n_pairs}"
          f" (nulo: media {null.mean():.1f}, {len(null)} repartos), p exacto = {p_pairs:.3f}")
    print(f"  Mann-Whitney, z(Left) < z(Right): U = {mw.statistic:.0f}, p = {mw.pvalue:.4f}")
    print(f"  medios etiquetados con |z| < 0.02, cuyo signo es frágil: {', '.join(near_zero) or 'ninguno'}")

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
    print(f"\nFiguras en {outdir}: FigureS8.pdf, FigureS9_right.pdf")


if __name__ == "__main__":
    main()
