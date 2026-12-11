"""Figura 1 del paper (propuesta): el modelo generativo completo.

Extiende el esquema de ``figure1_schema.py`` (mismo estilo: círculos con borde
negro, flechas con punta llena, Liberation Sans) a los dos bloques del modelo:

    signo        z_i, a_j -> IA_ij;  IA_ij, b_j, v_i -> q_ij
    evaluativo   u_i, t_j, eta0 -> eta_ij

y a los conteos observados, donde se unen:

    eta_ij -> n^a_ij;  q_ij, n^a_ij -> n^+_ij

sin las fórmulas (Bin, rho, pi), que están en el texto principal.

Las variables ideológicas (z, a, IA) van coloreadas; los conteos observados,
sombreados en gris, como es habitual en los modelos gráficos.

Guarda ``script/output/Figure1_model.pdf``.

Uso (desde cualquier directorio, con el virtualenv activado):

    python script/figure1_model.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

OUTPUT = Path(__file__).resolve().parent / "output"
plt.rcParams["font.family"] = "Liberation Sans"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["mathtext.fontset"] = "custom"
for family in ("rm", "it", "bf", "sf", "tt", "cal"):
    plt.rcParams[f"mathtext.{family}"] = "Liberation Sans"

RADIUS = 0.55
LINE = 1.1
FONT = 17
SMALL = 11
IDEOLOGY = "#cfe0ee"  # variables ideológicas
OBSERVED = "#d9d9d9"  # conteos observados
BAND = "#f4f4f4"


def label(ax, x, y, text, size=FONT, **kwargs):
    ax.text(x, y, text, ha="center", va="center", size=size, **kwargs)


def circle(ax, xy, text, fill="white"):
    ax.add_patch(Circle(xy, RADIUS, facecolor=fill, edgecolor="k", linewidth=LINE, zorder=2))
    label(ax, *xy, text, zorder=3)


def box(ax, xy, text, width, height=0.8, fill="white"):
    x, y = xy
    ax.add_patch(Rectangle((x - width / 2, y - height / 2), width, height, facecolor=fill, edgecolor="k",
                           linewidth=LINE, zorder=2))
    label(ax, x, y, text, zorder=3)


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14, linewidth=LINE, color="k",
                                 shrinkA=0, shrinkB=0, zorder=1))


def band(ax, x0, y0, x1, y1, title):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.25",
                                facecolor=BAND, edgecolor="none", zorder=0))
    ax.text(x0 + 0.15, y1 - 0.15, title, ha="left", va="top", size=SMALL, style="italic", color="0.3")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.set_xlim(-0.1, 9.1)
    ax.set_ylim(-0.6, 7.6)
    ax.set_aspect("equal")
    ax.axis("off")

    # Bloque de signo
    band(ax, 0, 3.55, 5.9, 7.5, "Sign of the evaluative mentions")
    z, a, b, v = (0.75, 6.1), (2.15, 6.1), (3.75, 6.1), (5.15, 6.1)
    ia, q = (1.45, 4.55), (3.75, 4.35)
    circle(ax, z, r"$\mathrm{z_i}$", IDEOLOGY)
    circle(ax, a, r"$\mathrm{a_j}$", IDEOLOGY)
    circle(ax, b, r"$\mathrm{b_j}$")
    circle(ax, v, r"$\mathrm{v_i}$")
    box(ax, ia, r"$\mathrm{IA_{ij}}$", 1.5, fill=IDEOLOGY)
    circle(ax, q, r"$\mathrm{q_{ij}}$")
    gap = 0.08
    arrow(ax, (z[0] + 0.2, z[1] - RADIUS - gap), (ia[0] - 0.3, ia[1] + 0.4 + gap))
    arrow(ax, (a[0] - 0.2, a[1] - RADIUS - gap), (ia[0] + 0.3, ia[1] + 0.4 + gap))
    arrow(ax, (ia[0] + 0.75 + gap, ia[1] - 0.1), (q[0] - RADIUS - gap, q[1] + 0.05))
    arrow(ax, (b[0], b[1] - RADIUS - gap), (q[0], q[1] + RADIUS + gap))
    arrow(ax, (v[0] - 0.3, v[1] - RADIUS - gap), (q[0] + 0.4, q[1] + 0.4 + gap))

    # Bloque evaluativo
    band(ax, 0, -0.5, 5.9, 3.45, "Evaluative vs. neutral mentions")
    u, t, eta0 = (0.75, 2.05), (2.15, 2.05), (3.55, 2.05)
    eta = (2.15, 0.35)
    circle(ax, u, r"$\mathrm{u_i}$")
    circle(ax, t, r"$\mathrm{t_j}$")
    circle(ax, eta0, r"$\mathrm{\eta}_{\mathrm{0}}$")
    circle(ax, eta, r"$\mathrm{\eta_{ij}}$")
    arrow(ax, (u[0] + 0.3, u[1] - RADIUS - gap + 0.08), (eta[0] - 0.4, eta[1] + 0.4 + gap))
    arrow(ax, (t[0], t[1] - RADIUS - gap), (eta[0], eta[1] + RADIUS + gap))
    arrow(ax, (eta0[0] - 0.3, eta0[1] - RADIUS - gap + 0.08), (eta[0] + 0.4, eta[1] + 0.4 + gap))

    # Conteos observados
    plus, evaluative = (7.6, 4.35), (7.6, 0.35)
    box(ax, plus, r"$\mathrm{n^{+}_{ij}}$", 1.3, fill=OBSERVED)
    box(ax, evaluative, r"$\mathrm{n^{a}_{ij}}$", 1.3, fill=OBSERVED)
    ax.text(plus[0], 7.35, "Observed counts", ha="center", va="top", size=SMALL, style="italic", color="0.3")
    arrow(ax, (q[0] + RADIUS + gap, q[1]), (plus[0] - 0.65 - gap, plus[1]))
    arrow(ax, (eta[0] + RADIUS + gap, eta[1]), (evaluative[0] - 0.65 - gap, evaluative[1]))
    arrow(ax, (evaluative[0], evaluative[1] + 0.4 + gap), (plus[0], plus[1] - 0.4 - gap))

    path = OUTPUT / "Figure1_model.pdf"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Figura guardada en {path}")


if __name__ == "__main__":
    main()
