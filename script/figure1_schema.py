"""Figura 1 del paper: esquema de las variables que determinan q_ij.

Reconstruye el esquema de ``images/Figure1.pdf`` (hecho en LibreOffice Draw)
con el mismo estilo —círculos y caja con borde negro, flechas con punta
llena, Liberation Sans (métricamente igual a Arial)— y agrega el tono del
medio v_i, análogo al contexto b_j:

    z_i, a_j -> IA_ij          (alineamiento ideológico)
    IA_ij, b_j, v_i -> q_ij    (q_ij = a_j z_i + b_j + v_i)

El PDF original no se puede editar directamente porque incrusta sólo un
subconjunto de Arial sin la letra "v".

Guarda ``script/output/Figure1.pdf``.

Uso (desde cualquier directorio, con el virtualenv activado):

    python script/figure1_schema.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

OUTPUT = Path(__file__).resolve().parent / "output"
plt.rcParams["font.family"] = "Liberation Sans"
plt.rcParams["pdf.fonttype"] = 42  # TrueType incrustada, como el original
plt.rcParams["mathtext.fontset"] = "custom"
for family in ("rm", "it", "bf", "sf", "tt", "cal"):
    plt.rcParams[f"mathtext.{family}"] = "Liberation Sans"

RADIUS = 0.68
LINE = 1.2
FONT = 22


def node_label(ax, x: float, y: float, base: str, sub: str) -> None:
    """Texto como en el original: letra grande y subíndice chico, sin itálica."""
    ax.text(x, y, rf"$\mathrm{{{base}}}_{{\mathrm{{{sub}}}}}$", ha="center", va="center", size=FONT)


def circle(ax, x: float, y: float, base: str, sub: str) -> None:
    ax.add_patch(Circle((x, y), RADIUS, fill=False, linewidth=LINE))
    node_label(ax, x, y, base, sub)


def arrow(ax, start, end) -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=17,
                                 linewidth=LINE, color="k", shrinkA=0, shrinkB=0))


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.4, 4.1))
    ax.set_xlim(0, 7.4)
    ax.set_ylim(0.1, 5.5)
    ax.set_aspect("equal")
    ax.axis("off")

    top, middle, bottom = 4.6, 2.8, 0.95
    z, a, b, v = (0.85, top), (2.55, top), (4.9, top), (6.55, top)
    ia = (1.7, middle)
    q = (4.45, bottom)

    for (x, y), base, sub in [(z, "z", "i"), (a, "a", "j"), (b, "b", "j"), (v, "v", "i"), (q, "q", "ij")]:
        circle(ax, x, y, base, sub)
    width, height = 2.1, 0.8
    ax.add_patch(Rectangle((ia[0] - width / 2, ia[1] - height / 2), width, height, fill=False, linewidth=LINE))
    node_label(ax, *ia, "IA", "ij")

    gap = 0.12
    arrow(ax, (z[0] + 0.15, z[1] - RADIUS - gap), (ia[0] - 0.35, ia[1] + height / 2 + gap))
    arrow(ax, (a[0] - 0.15, a[1] - RADIUS - gap), (ia[0] + 0.35, ia[1] + height / 2 + gap))
    arrow(ax, (ia[0] + 0.55, ia[1] - height / 2 - gap), (q[0] - RADIUS * 0.8, q[1] + RADIUS * 0.6 + gap))
    arrow(ax, (b[0] - 0.08, b[1] - RADIUS - gap), (q[0] + 0.12, q[1] + RADIUS + gap))
    arrow(ax, (v[0] - 0.3, v[1] - RADIUS - gap), (q[0] + RADIUS * 0.8, q[1] + RADIUS * 0.6 + gap))

    path = OUTPUT / "Figure1.pdf"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Figura guardada en {path}")


if __name__ == "__main__":
    main()
