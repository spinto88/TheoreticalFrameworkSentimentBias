"""Figura auxiliar de la Figura 4: medios ordenados por afinidad con cada candidato.

Tres paneles, uno por candidato. Cada medio aparece una sola vez, en el panel
del candidato con el que está más alineado (el mismo criterio que colorea la
Figura 4, argmax_j a_j . z_i), y dentro de cada panel los medios se ordenan de
más a menos afín.

Sólo se grafican los medios con afinidad positiva con su candidato. Un medio
cuya mayor afinidad es negativa es menos favorable que el medio promedio con
los tres candidatos: asignarlo al "menos desfavorable" no es un alineamiento.
Esos medios se listan en la salida, pero no aparecen en la figura.

La afinidad graficada es a_j . z_i. Con la convención del paper (sum_i z_i = 0)
vale a_j . z_i = q_ij - <q_.j>_i: cuánto más favorable es el medio i al
candidato j que el medio promedio. No depende de la rotación ni de la escala
elegidas, pero sí del centrado, así que sólo tiene sentido con esa convención.

Usa todos los datos y el mismo ajuste que figure4.py.

Uso (desde cualquier directorio, con el virtualenv activado):

    python script/figure4_aux.py
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figure4 import COLORS, LABELS, ROOT, fit_ar2023


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outdir", type=Path, default=ROOT / "script" / "output")
    parser.add_argument("--restarts", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    result = fit_ar2023(args.restarts, args.seed)

    affinity = pd.DataFrame(
        result.z.to_numpy() @ result.a.to_numpy().T, index=result.z.index, columns=result.a.index
    )
    # La afinidad coincide con q_ij menos su promedio sobre medios.
    q = result.log_odds()
    assert np.allclose(affinity, q - q.mean(axis=0), atol=1e-10), "a_j . z_i != q_ij - <q_.j>"

    best = affinity.idxmax(axis=1)
    assert best.index.is_unique and len(best) == len(affinity), "cada medio debe aparecer una sola vez"
    groups = {s: affinity.loc[best == s, s].sort_values() for s in affinity.columns}
    excluded = {s: values[values <= 0] for s, values in groups.items()}
    groups = {s: values[values > 0] for s, values in groups.items()}
    for s, values in groups.items():
        print(f"{LABELS[s]} ({len(values)}): {', '.join(values.index[::-1])}")
    dropped = sorted(o for values in excluded.values() for o in values.index)
    print(f"Excluidos, menos favorables que el promedio con los tres candidatos ({len(dropped)}): "
          f"{', '.join(dropped) or 'ninguno'}")

    # Paneles apilados, con altura proporcional a la cantidad de medios para que
    # todas las barras tengan el mismo grosor; el eje x es común.
    sizes = [len(v) for v in groups.values()]
    fig, axes = plt.subplots(
        len(groups), 1, figsize=(5, 0.24 * sum(sizes) + 2.2), dpi=300, sharex=True,
        gridspec_kw={"height_ratios": sizes},
    )
    for ax, (subject, values) in zip(axes, groups.items()):
        rows = np.arange(len(values))  # el más afín arriba
        ax.barh(rows, values.to_numpy(), color=COLORS[subject],
                edgecolor="k", linewidth=0.5, alpha=0.85)
        ax.set_yticks(rows, values.index, size=8)
        ax.set_ylim(-0.6, len(values) - 0.4)
        ax.axvline(0, color="grey", linewidth=0.75, alpha=0.75)
        ax.set_title(f"{LABELS[subject]} ({len(values)})", color=COLORS[subject], fontweight="bold", size=11)
        ax.grid(True, axis="x", alpha=0.15)
    axes[-1].set_xlabel(r"$a_j \cdot z_i$", size=11)

    fig.tight_layout()
    fig.savefig(args.outdir / "Figure4_aux.pdf")
    plt.close(fig)
    print(f"Figura guardada en {args.outdir / 'Figure4_aux.pdf'}")


if __name__ == "__main__":
    main()
