"""Rehace el panel izquierdo de la Fig. S9 del material suplementario.

Valida las posiciones 2D de la primera vuelta argentina 2023 contra las
etiquetas externas Left/Right (Tabla VII del suplementario): si el modelo
captura estructura ideológica, los medios con la misma etiqueta deberían
estar más cerca entre sí que lo esperado por azar.

Estadístico: distancia coseno media (1 - cos) entre los pares de medios con
la misma etiqueta. Modelo nulo: repartir las etiquetas al azar entre los 16
medios etiquetados, conservando cuántos son Left y cuántos Right. Como hay
sólo C(16, 5) = 4368 repartos, se enumeran todos y el p-valor es exacto.

Se calcula en dos espacios:

    z           las posiciones z_i en la convención del paper, como en la
                figura original; no depende de la rotación ni de la escala
                global, pero sí del centrado
    desvíos     los vectores (q_ij - <q_.j>)_j de cada medio, uno por
                candidato; dependen sólo de los q_ij, así que no dependen de
                ninguna convención

La figura muestra el espacio z; el p-valor de ambos se imprime.

Usa el mismo ajuste que figure4.py. Guarda
``script/output/SM/FigureS9_left.pdf``.

Uso (desde cualquier directorio, con el virtualenv activado):

    python script/arg_validation_2d.py
"""

import argparse
import itertools

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from arg_runoff import LEFT, RIGHT
from figure4 import fit_ar2023
from us_common import OUTPUT


def cosine_distances(x: np.ndarray) -> np.ndarray:
    unit = x / np.linalg.norm(x, axis=1, keepdims=True)
    return 1 - unit @ unit.T


def permutation_test(distances: np.ndarray, n_left: int) -> tuple[float, np.ndarray]:
    """Estadístico observado y su distribución nula exacta.

    Los primeros ``n_left`` medios de ``distances`` son los Left.
    """
    n = len(distances)
    upper = np.triu_indices(n, 1)
    pair_distances = distances[upper]

    def statistic(left: tuple[int, ...]) -> float:
        is_left = np.isin(np.arange(n), left)
        same = (is_left[:, None] == is_left[None, :])[upper]
        return float(pair_distances[same].mean())

    observed = statistic(tuple(range(n_left)))
    null = np.array([statistic(c) for c in itertools.combinations(range(n), n_left)])
    return observed, null


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--restarts", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    outdir = OUTPUT / "SM"
    outdir.mkdir(parents=True, exist_ok=True)

    result = fit_ar2023(args.restarts, args.seed)
    labelled = LEFT + RIGHT
    missing = set(labelled) - set(result.z.index)
    assert not missing, f"Medios etiquetados que no están en el ajuste: {missing}"

    q = result.log_odds()
    spaces = {
        "z": result.z.loc[labelled].to_numpy(),
        "desvíos": (q - q.mean(axis=0)).loc[labelled].to_numpy(),
    }
    n_left = len(LEFT)
    print(f"\nTest de permutaciones exacto: {n_left} Left, {len(RIGHT)} Right")
    tests = {}
    for name, x in spaces.items():
        distances = cosine_distances(x)
        observed, null = permutation_test(distances, n_left)
        p = float((null <= observed).mean())
        tests[name] = (observed, null, p)
        is_left = np.arange(len(labelled)) < n_left
        within_left = distances[np.ix_(is_left, is_left)][np.triu_indices(n_left, 1)].mean()
        within_right = distances[np.ix_(~is_left, ~is_left)][np.triu_indices(len(RIGHT), 1)].mean()
        across = distances[np.ix_(is_left, ~is_left)].mean()
        print(f"  {name:<8} observado {observed:.3f}, nulo media {null.mean():.3f}, p = {p:.4f}"
              f"   (dentro Left {within_left:.3f}, dentro Right {within_right:.3f}, entre grupos {across:.3f})")

    observed, null, p = tests["z"]
    fig, ax = plt.subplots(figsize=(4.5, 3), dpi=300)
    ax.hist(null, bins=40, weights=np.full(len(null), 1 / len(null)), color="tab:blue")
    ax.axvline(observed, color="red", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Mean distance between pairs", size=11)
    ax.set_ylabel("Fraction of label permutations", size=10)
    ax.set_title(f"p = {p:.3f}", size=10)
    ax.grid(True, alpha=0.15)
    fig.tight_layout()
    fig.savefig(outdir / "FigureS9_left.pdf")
    plt.close(fig)
    print(f"\nFigura guardada en {outdir / 'FigureS9_left.pdf'}")


if __name__ == "__main__":
    main()
