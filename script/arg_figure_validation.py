"""Figura de validación de Argentina para el texto principal: dos paneles.

Izquierda, el ballotage en 1D; derecha, las generales en 2D. Cada panel es
la distribución nula exacta (todos los repartos de las etiquetas oficialismo/oposición del DNR 2023)
de la distancia media entre los perfiles de afinidad de los medios con la
misma etiqueta, con el valor observado en rojo. Es el mismo test que
``arg_analysis.validation``, que no depende de las convenciones.

Uso:
    python script/arg_figure_validation.py

Salida: script/output/arg/Figure_validation_main.pdf
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from arg_analysis import OUTPUT, fit, load, validation

PANELS = [("ballotage", 1, "Runoff, 1D"), ("generales", 2, "First round, 2D")]


def main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), dpi=300, sharey=True)
    for ax, (case, d, title), letter in zip(axes, PANELS, "ab"):
        print(f"{case} {d}D")
        observed, null, p = validation(fit(load(case), restarts=10, seed=0, dimensions=d))
        ax.hist(null, bins=15, weights=np.full(len(null), 1 / len(null)), color="dimgray", alpha=0.9)
        ax.axvline(observed, color="red", linestyle="--", linewidth=1.5)
        p_text = f"p = {p:.3f}" if p >= 0.001 else f"p = {p:.1e}"
        ax.set_title(f"({letter}) {title}", size=10)
        span = null.max() - min(null.min(), observed)
        ax.text(observed + 0.02 * span, 0.95, p_text, transform=ax.get_xaxis_transform(), ha="left", va="top",
                size=9,
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", boxstyle="round,pad=0.2"))
        ax.set_xlabel("Mean distance between affinity profiles\nof outlets with the same label", size=9)
        ax.grid(True, alpha=0.15)
    axes[0].set_ylabel("Fraction of label permutations", size=9)
    fig.tight_layout()
    path = OUTPUT / "Figure_validation_main.pdf"
    fig.savefig(path)
    print(f"Figura en {path}")


if __name__ == "__main__":
    main()
