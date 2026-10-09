"""Rehace la Figura 4 del paper (elecciones Argentina 2023, modelo 2D).

Ajusta el modelo con D=2 sobre ``data/DataArg/data_modelo_generales_2d.json`` y
guarda dos figuras separadas:

    Figure4_top.pdf     z de cada medio (círculos) y a de cada candidato
                        (cuadrados) en el plano latente; cada medio coloreado
                        según el candidato con el que está más alineado,
                        argmax_j a_j . z_i
    Figure4_bottom.pdf  b de cada candidato

z y a se dibujan escalados cada uno por su máximo: el reparto de escala
entre ambos es convencional (z -> z/s, a -> s a deja q invariante), así que
entre las dos familias sólo la dirección tiene significado.

Antes de graficar verifica las convenciones del paper para D=2:

    sum_i z_i = 0 (por dimensión),   sum_i |z_i|^2 = 1,
    z^T z diagonal y decreciente,    b_j = (1/m) sum_i q_ij,

y los signos: el medio de referencia (Pagina12ok) queda con z_1 < 0, y en la
dimensión 2 la componente de mayor módulo es positiva.

Uso (desde cualquier directorio, con el virtualenv activado):

    python script/figure4.py
    python script/figure4.py --outdir Paper/Figuras
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sentiment_bias as sb

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "DataArg" / "data_modelo_generales_2d.json"

# Con la tolerancia por defecto de fit (1e-6) L-BFGS-B se detiene antes del
# óptimo, y en 2D eso alcanza para que los ejes principales roten de una
# corrida a otra. Con 1e-14 todos los restarts dan la misma solución.
TOL = 1e-14

SIGN_REFERENCE = "Pagina12ok"
COLORS = {"bullrich": "goldenrod", "massa": "steelblue", "milei": "darkviolet"}
LABELS = {"bullrich": "Bullrich", "massa": "Massa", "milei": "Milei"}


def check_conventions(result: sb.BiasFit) -> None:
    """Falla con AssertionError si el ajuste no respeta las convenciones."""
    z = result.z.to_numpy()
    a = result.a.to_numpy()
    b = result.b.to_numpy()
    q = result.log_odds().to_numpy()
    gram = z.T @ z

    assert np.allclose(z.sum(axis=0), 0, atol=1e-10), f"sum(z) = {z.sum(axis=0)}"
    assert np.isclose((z**2).sum(), 1, atol=1e-10), f"sum|z|^2 = {(z**2).sum():.10f}"
    assert np.isclose(gram[0, 1], 0, atol=1e-10), f"z^T z no diagonal: {gram[0, 1]:.2e}"
    assert gram[0, 0] >= gram[1, 1], "autovalores de z^T z no decrecientes"
    assert np.allclose(b, q.mean(axis=0), atol=1e-10), "b_j != promedio_i q_ij"
    assert np.allclose(((q - b) ** 2).sum(axis=0), np.einsum("jd,de,je->j", a, gram, a), atol=1e-10), \
        "sum_i (q_ij - b_j)^2 != a_j^T (z^T z) a_j"

    assert result.z.loc[SIGN_REFERENCE, "dim_1"] < 0, f"z_1[{SIGN_REFERENCE}] >= 0"
    assert z[np.argmax(np.abs(z[:, 1])), 1] > 0, "la mayor componente de z_2 no es positiva"

    print("Convenciones verificadas:")
    print(f"  sum(z)            = {z.sum(axis=0)}")
    print(f"  sum|z|^2          = {(z**2).sum():.10f}")
    print(f"  z^T z             = diag({gram[0, 0]:.4f}, {gram[1, 1]:.4f}), fuera de la diagonal {gram[0, 1]:.1e}")
    print(f"  max|b - <q>_i|    = {np.abs(b - q.mean(axis=0)).max():.2e}")
    print(f"  z[{SIGN_REFERENCE}]  = {result.z.loc[SIGN_REFERENCE].round(4).tolist()}")


def fit_ar2023(restarts: int, seed: int) -> sb.BiasFit:
    """Ajuste 2D con la convención de signo del paper, verificado.

    Compartido con figure4_aux.py, para que ambas figuras salgan del mismo ajuste.
    """
    tensor = sb.read_json(DATA)
    print(f"{tensor.n_outlets} medios x {tensor.n_subjects} candidatos, {tensor.n_mentions} menciones")
    result = sb.fit(
        tensor,
        n_dimensions=2,
        n_restarts=restarts,
        sign_reference_outlet=SIGN_REFERENCE,
        sign_reference_positive=False,
        tol=TOL,
        seed=seed,
    )
    print(result.summary())
    print(f"Rango de pérdidas entre restarts: {np.ptp(result.losses):.2e}")
    check_conventions(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outdir", type=Path, default=ROOT / "script" / "output")
    parser.add_argument("--restarts", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    result = fit_ar2023(args.restarts, args.seed)

    z = result.z.to_numpy()
    a = result.a
    b = result.b.sort_index()
    aligned = a.index[(z @ a.to_numpy().T).argmax(axis=1)]
    counts = {LABELS[s]: int((aligned == s).sum()) for s in a.index}
    print(f"Medios por candidato más alineado: {counts}")

    zs = z / np.abs(z).max()
    as_ = a / np.abs(a.to_numpy()).max()

    top_path = args.outdir / "Figure4_top.pdf"
    fig, top = plt.subplots(figsize=(4.5, 4.5), dpi=300)
    top.axhline(0, color="grey", linewidth=0.75, alpha=0.75)
    top.axvline(0, color="grey", linewidth=0.75, alpha=0.75)
    top.scatter(zs[:, 0], zs[:, 1], c=[COLORS[s] for s in aligned], s=30,
                edgecolor="k", linewidth=0.5, alpha=0.85, zorder=3)
    for subject, (x, y) in as_.iterrows():
        top.scatter(x, y, marker="s", s=60, color=COLORS[subject], edgecolor="k", linewidth=0.75, zorder=4)
        top.annotate(LABELS[subject], (x, y), xytext=(5, 3), textcoords="offset points",
                     color=COLORS[subject], fontsize=8, fontweight="bold")
    top.set_xlim(-1.1, 1.1)
    top.set_ylim(-1.1, 1.1)
    top.set_aspect("equal")
    top.set_xlabel(r"$z_1 \,\backslash\, a_1$", size=14)
    top.set_ylabel(r"$z_2 \,\backslash\, a_2$", size=14)
    top.grid(True, alpha=0.15)
    fig.tight_layout()
    fig.savefig(top_path)
    plt.close(fig)

    bottom_path = args.outdir / "Figure4_bottom.pdf"
    fig, bottom = plt.subplots(figsize=(4.5, 2.6), dpi=300)
    bottom.bar(range(len(b)), b.to_numpy(), color="lightgray", linewidth=0.75, edgecolor="k")
    bottom.set_xticks(range(len(b)), [LABELS[s] for s in b.index], rotation=90, size=14)
    bottom.axhline(0, color="grey", linewidth=0.75, alpha=0.75)
    bottom.set_ylabel("b", size=14, rotation=0, labelpad=8)
    bottom.grid(True, alpha=0.15)
    fig.tight_layout()
    fig.savefig(bottom_path)
    plt.close(fig)
    print(f"Figuras guardadas en {top_path} y {bottom_path}")

if __name__ == "__main__":
    main()
