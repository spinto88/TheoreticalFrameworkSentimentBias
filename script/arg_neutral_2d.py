"""Argentina 2023 (primera vuelta, 2D) con el modelo que trata los neutros.

Ajusta ``sb.fit_neutral`` con D=2 sobre
``data/DataArg/data_modelo_generales_2d.json``, con la misma convención que
figure4.py (Pagina12ok con z_1 < 0, gauge de ``canonicalize``), verifica las
mismas convenciones del bloque de signo y además sum(u) = sum(t) = 0.

Guarda en ``script/output/neutral/arg2023/``:

    Figure4.pdf          arriba, z de cada medio (círculos grises) y la
                         dirección de cada a_j (flechas desde el origen, todas
                         del mismo largo) en el plano latente; abajo, b de
                         cada candidato. El plano es sólo geometría: a qué
                         candidato favorece cada medio está en Figure4_aux,
                         porque no se puede leer de ángulos en este plano
    Figure4_aux.pdf      medios ordenados por z_i . a_j (= q_ij - <q_.j>_i)
                         con su candidato más favorecido (sólo valores
                         positivos)
    Figure4_neutros.pdf  u de cada medio (izquierda) y t de cada candidato
                         (derecha), en una sola fila
    FigureS9_left.pdf    test de permutaciones exacto de las etiquetas
                         Left/Right, como arg_validation_2d.py
    parametros.csv       z, u por medio; a, b, t por candidato; eta0

y compara con el modelo original: log-verosimilitud, BIC, p-valores del test
Left/Right, cambios de candidato más alineado y correlación de las
afinidades q_ij - <q_.j>_i (dependen sólo de los q, no del gauge, así que
se pueden comparar entre los dos ajustes).

Criterio de "un medio favorece a un candidato": q_ij - <q_.j>_i, cuánto más
favorable (en log-odds positivas/negativas) es el medio i con el candidato j
que el medio promedio de la muestra. No se usa q_ij entero porque incluye
b_j, el clima de la campaña para ese candidato en toda la prensa; ni el
ángulo entre z_i y a_j, que depende de la convención de canonicalización.
Restar además el promedio del medio no cambia el argmax sobre j.

Uso (desde cualquier directorio, con el virtualenv activado):

    python script/arg_neutral_2d.py
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

import sentiment_bias as sb
from arg_runoff import LEFT, RIGHT
from arg_validation_2d import cosine_distances, permutation_test
from figure4 import COLORS, DATA, LABELS, SIGN_REFERENCE, TOL, check_conventions, fit_ar2023
from us_common import OUTPUT
from us_neutral_figures import plot_neutral_parameters, plot_tone


def check_tone_conventions(result: sb.NeutralFit) -> None:
    """Convenciones 2D con tono: las de figure4.py, con q - b - v = z a y sum(a) = sum(v) = 0."""
    z, a, b, v = result.z.to_numpy(), result.a.to_numpy(), result.b.to_numpy(), result.c.to_numpy()
    q = result.log_odds().to_numpy()
    gram = z.T @ z
    assert np.allclose(z.sum(axis=0), 0, atol=1e-10), f"sum(z) = {z.sum(axis=0)}"
    assert np.isclose((z**2).sum(), 1, atol=1e-10), f"sum|z|^2 = {(z**2).sum():.10f}"
    assert np.isclose(gram[0, 1], 0, atol=1e-10) and gram[0, 0] >= gram[1, 1], "z^T z no diagonal decreciente"
    assert np.allclose(a.sum(axis=0), 0, atol=1e-10), f"sum(a) = {a.sum(axis=0)}"
    assert np.isclose(v.sum(), 0, atol=1e-10), f"sum(v) = {v.sum():.3e}"
    assert np.allclose(b, q.mean(axis=0), atol=1e-10), "b_j != promedio_i q_ij"
    assert np.allclose(v, (q - b).mean(axis=1), atol=1e-10), "v_i != promedio_j (q_ij - b_j)"
    assert np.allclose(q - b - v[:, None], z @ a.T, atol=1e-10), "q - b - v != z a"
    assert result.z.loc[SIGN_REFERENCE, "dim_1"] < 0, f"z_1[{SIGN_REFERENCE}] >= 0"
    print("Convenciones verificadas (con tono):")
    print(f"  sum(z) = {z.sum(axis=0)}   sum|z|^2 = {(z**2).sum():.10f}"
          f"   z^T z = diag({gram[0, 0]:.4f}, {gram[1, 1]:.4f})")
    print(f"  sum(a) = {a.sum(axis=0)}   sum(v) = {v.sum():+.1e}")


def fit_neutral_ar2023(restarts: int, seed: int, tone: bool = False) -> sb.NeutralFit:
    """Ajuste 2D con neutros, con la convención de signo de figure4.py, verificado."""
    tensor = sb.read_json(DATA)
    counts = tensor.counts
    print(f"{tensor.n_outlets} medios x {tensor.n_subjects} candidatos, {tensor.n_mentions} menciones, "
          f"{counts[..., 1].sum() / counts.sum():.1%} neutras")
    result = sb.fit_neutral(
        tensor,
        n_dimensions=2,
        n_restarts=restarts,
        sign_reference_outlet=SIGN_REFERENCE,
        sign_reference_positive=False,
        tol=TOL,
        seed=seed,
        outlet_tone=tone,
    )
    print(result.summary())
    print(f"Rango de pérdidas entre restarts (bloque de signo): {np.ptp(result.losses):.2e}")
    if tone:
        check_tone_conventions(result)
    else:
        check_conventions(result)
    assert np.isclose(result.u.sum(), 0, atol=1e-10), f"sum(u) = {result.u.sum():.3e}"
    assert np.isclose(result.t.sum(), 0, atol=1e-10), f"sum(t) = {result.t.sum():.3e}"
    print(f"  sum(u) = {result.u.sum():+.1e}   sum(t) = {result.t.sum():+.1e}   eta0 = {result.eta0:+.4f}")
    return result


def affinity(result) -> pd.DataFrame:
    """q_ij - <q_.j>_i (- v_i): cuánto más favorable es el medio i con j que el medio promedio.

    Con tono se resta además v_i, el tono del medio, de modo que queda lo que
    el medio favorece a j más allá de ser positivo o negativo con todos. Con
    la convención de cada caso coincide con a_j . z_i, lo que se verifica.
    """
    q = result.log_odds()
    values = q - q.mean(axis=0)
    if getattr(result, "c", None) is not None:
        values = values.sub(result.c, axis=0)
    dot = result.z.to_numpy() @ result.a.to_numpy().T
    assert np.allclose(values, dot, atol=1e-10), "afinidad != a_j . z_i"
    return values


def plot_plane(result, ax) -> None:
    """Panel superior de la Figura 4: sólo la geometría del plano latente.

    Los medios van en gris a propósito. Pintarlos por el candidato que más
    favorecen (argmax_j q_ij - <q_.j>) choca con la lectura visual por
    ángulos, que depende del gauge: un medio puede apuntar hacia la flecha de
    un candidato y favorecer más a otro cuyo a_j es más largo.
    """
    zs = result.z.to_numpy() / np.abs(result.z.to_numpy()).max()
    # Sólo la dirección de a_j: su largo y su posición relativa a los medios
    # dependen del gauge (a transforma con A^-T y z con A). La flecha es la
    # dirección de z en la que más rápido crece q_ij en este gauge.
    directions = result.a.div(np.linalg.norm(result.a.to_numpy(), axis=1), axis=0)

    ax.axhline(0, color="grey", linewidth=0.75, alpha=0.75)
    ax.axvline(0, color="grey", linewidth=0.75, alpha=0.75)
    ax.scatter(zs[:, 0], zs[:, 1], color="lightgray", s=30,
               edgecolor="k", linewidth=0.5, alpha=0.85, zorder=3)
    for subject, (x, y) in directions.iterrows():
        ax.annotate("", xy=(x, y), xytext=(0, 0), zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=COLORS[subject], linewidth=1.5,
                                    mutation_scale=12, shrinkA=0, shrinkB=0))
        ax.annotate(LABELS[subject], (x, y), xytext=(4 * np.sign(x) - 2, 4 * np.sign(y) - 2),
                    textcoords="offset points", ha="left" if x >= 0 else "right",
                    va="bottom" if y >= 0 else "top",
                    color=COLORS[subject], fontsize=8, fontweight="bold")
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$z_1 \,\backslash\, a_1$", size=14)
    ax.set_ylabel(r"$z_2 \,\backslash\, a_2$", size=14)
    ax.grid(True, alpha=0.15)


def plot_b(result, ax) -> None:
    """Panel inferior de la Figura 4: b de cada candidato."""
    b = result.b.sort_index()
    ax.bar(range(len(b)), b.to_numpy(), color="lightgray", linewidth=0.75, edgecolor="k")
    ax.set_xticks(range(len(b)), [LABELS[s] for s in b.index], rotation=90, size=14)
    ax.axhline(0, color="grey", linewidth=0.75, alpha=0.75)
    ax.set_ylabel("b", size=14, rotation=0, labelpad=8)
    ax.grid(True, alpha=0.15)


def plot_figure4(result, path: Path) -> None:
    """Figura 4 compuesta: el plano latente arriba y b abajo, con el mismo ancho."""
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(4.5, 7.1), dpi=300, gridspec_kw={"height_ratios": [4.5, 2.6]},
    )
    plot_plane(result, top)
    plot_b(result, bottom)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_affinity(result, path: Path) -> None:
    """Como figure4_aux.py: cada medio en el panel de su candidato más alineado."""
    values = affinity(result)
    best = values.idxmax(axis=1)
    groups = {s: values.loc[best == s, s].sort_values() for s in values.columns}
    excluded = sorted(o for v in groups.values() for o in v.index[v <= 0])
    groups = {s: v[v > 0] for s, v in groups.items()}
    for s, v in groups.items():
        print(f"  {LABELS[s]} ({len(v)}): {', '.join(v.index[::-1])}")
    print(f"  Excluidos, menos favorables que el promedio con los tres ({len(excluded)}): "
          f"{', '.join(excluded) or 'ninguno'}")

    groups = {s: v for s, v in groups.items() if len(v)}
    sizes = [len(v) for v in groups.values()]
    fig, axes = plt.subplots(
        len(groups), 1, figsize=(5, 0.24 * sum(sizes) + 2.2), dpi=300, sharex=True,
        gridspec_kw={"height_ratios": sizes}, squeeze=False,
    )
    for ax, (subject, v) in zip(axes[:, 0], groups.items()):
        rows = np.arange(len(v))
        ax.barh(rows, v.to_numpy(), color=COLORS[subject], edgecolor="k", linewidth=0.5, alpha=0.85)
        ax.set_yticks(rows, v.index, size=8)
        ax.set_ylim(-0.6, len(v) - 0.4)
        ax.axvline(0, color="grey", linewidth=0.75, alpha=0.75)
        ax.set_title(f"{LABELS[subject]} ({len(v)})", color=COLORS[subject], fontweight="bold", size=11)
        ax.grid(True, axis="x", alpha=0.15)
    axes[-1, 0].set_xlabel(r"$z_i \cdot a_j$", size=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def left_right_test(result) -> dict[str, tuple[float, np.ndarray, float]]:
    """Test de permutaciones exacto de arg_validation_2d.py, en z y en desvíos de q."""
    labelled = LEFT + RIGHT
    missing = set(labelled) - set(result.z.index)
    assert not missing, f"Medios etiquetados que no están en el ajuste: {missing}"
    spaces = {
        "z": result.z.loc[labelled].to_numpy(),
        "desvíos": affinity(result).loc[labelled].to_numpy(),
    }
    tests = {}
    for name, x in spaces.items():
        observed, null = permutation_test(cosine_distances(x), len(LEFT))
        tests[name] = (observed, null, float((null <= observed).mean()))
    return tests


def plot_permutation(observed: float, null: np.ndarray, p: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 3), dpi=300)
    ax.hist(null, bins=40, weights=np.full(len(null), 1 / len(null)), color="tab:blue")
    ax.axvline(observed, color="red", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Mean distance between pairs", size=11)
    ax.set_ylabel("Fraction of label permutations", size=10)
    ax.set_title(f"p = {p:.3f}", size=10)
    ax.grid(True, alpha=0.15)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_parameters(result: sb.NeutralFit, path: Path) -> None:
    outlets = result.outlets.rename(columns={"dim_1": "z_1", "dim_2": "z_2"})
    subjects = result.subjects.rename(columns={"dim_1": "a_1", "dim_2": "a_2"})
    table = pd.concat(
        [outlets.assign(kind="outlet"), subjects.assign(kind="subject")]
    ).rename_axis("name")
    table.loc["eta0", ["kind", "eta0"]] = ["global", result.eta0]
    table.to_csv(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outdir", type=Path, default=None,
                        help="por defecto output/neutral/arg2023 (o arg2023_tone con --tono)")
    parser.add_argument("--restarts", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tono", action="store_true",
                        help="incluir el tono por medio v_i (saturado: k = d + 1); compara con el 2D sin tono")
    args = parser.parse_args()
    if args.outdir is None:
        args.outdir = OUTPUT / "neutral" / ("arg2023_tone" if args.tono else "arg2023")
    args.outdir.mkdir(parents=True, exist_ok=True)

    result = fit_neutral_ar2023(args.restarts, args.seed, tone=args.tono)
    if args.tono:
        plot_tone(result, args.outdir, "Figure4_tono")
        print(f"  v: de {result.c.min():+.2f} ({result.c.idxmin()}) a {result.c.max():+.2f} ({result.c.idxmax()})")
        angles = np.degrees(np.arctan2(result.a["dim_2"], result.a["dim_1"]))
        print(f"  dirección de a: { {LABELS[s]: round(x, 1) for s, x in angles.items()} } (con sum(a) = 0)")

    print("\nCandidato más favorecido respecto de la prensa promedio (modelo con neutros):")
    plot_figure4(result, args.outdir / "Figure4.pdf")
    aligned = affinity(result).idxmax(axis=1)
    print(f"  Medios por candidato: { {LABELS[s]: int((aligned == s).sum()) for s in result.a.index} }")
    plot_affinity(result, args.outdir / "Figure4_aux.pdf")
    plot_neutral_parameters(result, args.outdir, "Figure4_neutros", subject_labels=LABELS)
    save_parameters(result, args.outdir / "parametros.csv")
    print(f"  t = { {LABELS[s]: round(v, 3) for s, v in result.t.items()} }")

    print(f"\nTest de permutaciones exacto: {len(LEFT)} Left, {len(RIGHT)} Right")
    tests = left_right_test(result)
    for name, (observed, null, p) in tests.items():
        print(f"  {name:<8} observado {observed:.3f}, nulo media {null.mean():.3f}, p = {p:.4f}")
    plot_permutation(*tests["z"], args.outdir / "FigureS9_left.pdf")

    if args.tono:
        print("\n--- Modelo con neutros sin tono, para comparar ---")
        original = fit_neutral_ar2023(args.restarts, args.seed)
    else:
        print("\n--- Modelo original, para comparar ---")
        original = fit_ar2023(args.restarts, args.seed)
    tests_old = left_right_test(original)
    aligned_old = affinity(original).idxmax(axis=1)
    changed = aligned.index[aligned != aligned_old]
    r = pearsonr(affinity(original).to_numpy().ravel(), affinity(result).to_numpy().ravel()).statistic

    print(f"\nComparación ({'sin tono -> con tono' if args.tono else 'original -> con neutros'}):")
    print(f"  log-verosimilitud: {original.log_likelihood:.1f} -> {result.log_likelihood:.1f}"
          f"   (Δ = {result.log_likelihood - original.log_likelihood:+.1f})")
    print(f"  BIC: {original.bic:.1f} -> {result.bic:.1f}")
    for name in tests:
        print(f"  p Left/Right ({name}): {tests_old[name][2]:.4f} -> {tests[name][2]:.4f}")
    print(f"  Correlación de q_ij - <q_.j>: {r:.4f}")
    print(f"  Medios por candidato: "
          f"{ {LABELS[s]: int((aligned_old == s).sum()) for s in original.a.index} } -> "
          f"{ {LABELS[s]: int((aligned == s).sum()) for s in result.a.index} }")
    print(f"  Cambian de candidato más alineado ({len(changed)}): "
          + (", ".join(f"{o} ({LABELS[aligned_old[o]]} -> {LABELS[aligned[o]]})" for o in changed) or "ninguno"))
    print(f"\nFiguras en {args.outdir}")


if __name__ == "__main__":
    main()
