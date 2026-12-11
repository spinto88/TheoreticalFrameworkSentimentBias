"""Argentina 2023: cómo cambia, de elección en elección, el candidato que favorece cada medio.

Diagrama de flujo (Sankey) entre las tres instancias, con los ajustes 2D de
``arg_analysis.py`` (que hay que correr antes):

    PASO (5 candidatos) -> generales (3) -> ballotage (2)

En cada instancia, cada medio se asigna al candidato con el que tiene mayor
afinidad, argmax_j z_i . a_j = q_ij - <q_.j> - v_i: el que trata mejor que el
medio promedio, más allá de su tono. Las bandas unen las asignaciones de un
mismo medio en dos instancias consecutivas, con un ancho proporcional a la
cantidad de medios.

Dos advertencias para leerlo:

- La asignación es relativa: las afinidades de cada medio suman cero, así
  que todo medio favorece a alguien, aunque sea por muy poco. Los medios con
  afinidad máxima chica pueden cambiar de candidato por ruido (en generales
  2D, el 66-86 % de las asignaciones se conserva al submuestrear).
- El ballotage en 2D está sobreparametrizado (dos candidatos, sum(a) = 0):
  sólo una dirección del plano tiene información, y sus afinidades
  coinciden con las del ajuste 1D (correlación 0.997).

Versión pesada (``Figure_sankey_weighted.pdf``): cada medio pesa, en cada
instancia, su distancia a la frontera entre candidatos, la diferencia entre
su mayor afinidad y la segunda, normalizada por la máxima de esa instancia
(los ajustes tienen escalas distintas). Un medio casi empatado entre dos
candidatos pesa casi cero. Como el peso de un medio cambia de una instancia a
otra, cada banda tiene un ancho a la salida (la suma de los pesos de sus
medios en la instancia de origen) y otro a la llegada (en la de destino), y
el alto de cada nodo es la suma de los pesos de sus medios.

Guarda en ``script/output/arg/sankey/``: ``Figure_sankey.pdf``,
``Figure_sankey_weighted.pdf`` y ``asignaciones.csv`` (candidato favorecido y
peso por medio en cada instancia).

Uso (desde cualquier directorio, con el virtualenv activado):

    python script/arg_sankey.py
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MplPath

from arg_analysis import COLORS, LABELS, OUTPUT, case_dir

STAGES = [("paso", "PASO\n(Aug 13)"), ("generales", "General election\n(Oct 22)"), ("ballotage", "Runoff\n(Nov 19)")]
ORDER = ["massa", "grabois", "milei", "bullrich", "larreta"]  # de arriba hacia abajo
NODE_WIDTH = 0.12
GAP = 1.2  # medios de separación entre nodos


def assignments() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Candidato favorecido por cada medio en cada instancia, y su peso (distancia a la frontera)."""
    names = {v: k for k, v in LABELS.items()}
    favored, weights = {}, {}
    for case, _ in STAGES:
        path = case_dir(case, 2) / "medios.csv"
        if not path.exists():
            raise SystemExit(f"Falta {path}: correr antes script/arg_analysis.py")
        table = pd.read_csv(path, index_col=0)
        favored[case] = table["candidato_favorecido"].map(names)
        affinities = np.sort(table.filter(like="afinidad_").to_numpy(), axis=1)
        margin = affinities[:, -1] - affinities[:, -2]
        weights[case] = pd.Series(margin / margin.max(), index=table.index)
    return pd.DataFrame(favored), pd.DataFrame(weights)


def node_positions(sizes: pd.Series, gap: float) -> dict[str, tuple[float, float]]:
    """(base, alto) de cada nodo de una columna, apilados de arriba hacia abajo."""
    positions, top = {}, 0.0
    for subject in [s for s in ORDER if s in sizes.index]:
        positions[subject] = (top - sizes[subject], sizes[subject])
        top -= sizes[subject] + gap
    return positions


def band(ax, x0, y0, h0, x1, y1, h1, color) -> None:
    """Banda curva desde (x0, y0) con ancho h0 hasta (x1, y1) con ancho h1; y es la base de la banda."""
    xm = (x0 + x1) / 2
    vertices = [(x0, y0), (xm, y0), (xm, y1), (x1, y1), (x1, y1 + h1),
                (xm, y1 + h1), (xm, y0 + h0), (x0, y0 + h0), (x0, y0)]
    codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.LINETO,
             MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(vertices, codes), facecolor=color, edgecolor="none", alpha=0.35))


def plot(favored: pd.DataFrame, weights: pd.DataFrame, path, weighted: bool) -> None:
    """Sankey entre instancias; con ``weighted``, cada medio pesa su distancia a la frontera."""
    if not weighted:
        weights = pd.DataFrame(1.0, index=favored.index, columns=favored.columns)
    gap = GAP * weights.sum().max() / len(favored)  # la misma separación relativa en las dos versiones
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=300)
    columns = [case for case, _ in STAGES]
    positions = {case: node_positions(weights[case].groupby(favored[case]).sum(), gap) for case in columns}

    for x, (left, right) in enumerate(zip(columns, columns[1:])):
        pairs = favored[[left, right]].assign(w_left=weights[left], w_right=weights[right])
        flows = pairs.groupby([left, right])[["w_left", "w_right"]].sum()
        # Cada nodo se llena de arriba hacia abajo: las salidas ordenadas por destino y
        # las llegadas por origen, para que las bandas no se crucen dentro de un nodo.
        out_base = {s: b + h for s, (b, h) in positions[left].items()}
        in_base = {s: b + h for s, (b, h) in positions[right].items()}
        starts, ends = {}, {}
        for source in ORDER:
            for target in ORDER:
                if (source, target) in flows.index:
                    out_base[source] -= flows.loc[(source, target), "w_left"]
                    starts[(source, target)] = out_base[source]
        for target in ORDER:
            for source in ORDER:
                if (source, target) in flows.index:
                    in_base[target] -= flows.loc[(source, target), "w_right"]
                    ends[(source, target)] = in_base[target]
        for (source, target), row in flows.iterrows():
            band(ax, x + NODE_WIDTH / 2, starts[(source, target)], row["w_left"],
                 x + 1 - NODE_WIDTH / 2, ends[(source, target)], row["w_right"], COLORS[source])

    for x, (case, title) in enumerate(STAGES):
        counts = favored[case].value_counts()
        for subject, (base, height) in positions[case].items():
            ax.add_patch(Rectangle((x - NODE_WIDTH / 2, base), NODE_WIDTH, height,
                                   facecolor=COLORS[subject], edgecolor="k", linewidth=0.6))
            label = f"{LABELS[subject]} ({counts[subject]})"
            if weighted:
                label = f"{LABELS[subject]} ({counts[subject]}; {height:.1f})"
            side = -1 if x == 0 else 1
            ax.text(x + side * (NODE_WIDTH / 2 + 0.04), base + height / 2, label,
                    ha="right" if side < 0 else "left", va="center", size=9, color=COLORS[subject],
                    fontweight="bold")
        ax.text(x, 1.5 * gap, title, ha="center", va="bottom", size=10)

    bottom = min(b for p in positions.values() for b, _ in p.values())
    ax.set_xlim(-0.75, len(STAGES) - 0.25)
    ax.set_ylim(bottom - gap, 4.5 * gap)
    ax.axis("off")
    if weighted:
        ax.text(0.5, -0.02, "Node labels: (number of outlets; summed weight). Each outlet is weighted by its distance "
                "to the frontier,\nthe difference between its two largest affinities, relative to the largest in "
                "that election.", transform=ax.transAxes, ha="center", va="top", size=7.5, color="0.35")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()
    outdir = OUTPUT / "sankey"
    outdir.mkdir(parents=True, exist_ok=True)

    favored, weights = assignments()
    titles = {case: title.split("\n")[0] for case, title in STAGES}
    table = favored.apply(lambda c: c.map(LABELS)).rename(columns=titles).join(
        weights.round(3).rename(columns=lambda c: f"peso {titles[c]}"))
    table.to_csv(outdir / "asignaciones.csv")
    for left, right in [("paso", "generales"), ("generales", "ballotage")]:
        pairs = favored[[left, right]].assign(w_left=weights[left], w_right=weights[right])
        flows = pairs.groupby([left, right]).agg(medios=("w_left", "size"), peso_origen=("w_left", "sum"),
                                                 peso_destino=("w_right", "sum")).rename(index=LABELS)
        print(f"{left} -> {right}:")
        print(flows.round(2).to_string())
        print()
    plot(favored, weights, outdir / "Figure_sankey.pdf", weighted=False)
    plot(favored, weights, outdir / "Figure_sankey_weighted.pdf", weighted=True)
    print(f"Figuras y tabla en {outdir}")


if __name__ == "__main__":
    main()
