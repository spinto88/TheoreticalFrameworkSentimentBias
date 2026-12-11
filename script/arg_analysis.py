"""Argentina 2023 con el modelo definitivo del paper: PASO, generales y ballotage.

Modelo, con ``sb.fit_neutral(..., outlet_tone=True)``:

    signo        q_ij   = a_j . z_i + b_j + v_i
    evaluativo   eta_ij = eta0 + u_i + t_j

Casos, en orden cronológico, y dimensiones que se ajustan:

    paso        13 de agosto, 5 candidatos (Bullrich, Grabois, Larreta,
                Massa, Milei)                                   1D y 2D
    generales   22 de octubre, 3 candidatos (Bullrich, Massa, Milei)  1D y 2D
    ballotage   19 de noviembre, 2 candidatos (Massa, Milei)    1D y 2D

El bloque de signo está saturado cuando k <= d + 1 (generales en 2D,
ballotage en 1D): es entonces una reparametrización de los q_ij observados
(suavizada por los previos) que separa el tono de cada medio, v_i, de cómo
trata a cada candidato, z_i . a_j = q_ij - <q_.j> - v_i.

Convenciones (verificadas): sum(z) = 0, sum|z|^2 = 1, z^T z diagonal y
decreciente, Página/12 con z_1 < 0, sum(a) = 0, sum(v) = sum(u) = sum(t) = 0.
Con ellas b_j = <q_ij>_i y v_i = <q_ij - b_j>_j. Los parámetros que no son
ideológicos se grafican como factores de odds, como en EE.UU.: e^{2v_i} y
e^{2b_j} (positivas/negativas), e^{u_i} y e^{t_j} (evaluativas/neutras).

Validación contra las etiquetas externas del Reuters Institute Digital News
Report 2023 (7 medios: 3 favorables al gobierno de Fernández, del que Massa
era candidato, y 4 críticos): si el modelo captura estructura ideológica, los medios con la
misma etiqueta deberían quedar más cerca entre sí que lo esperado por azar.
Estadístico: distancia euclídea media entre los perfiles de afinidad
(z_i . a_j)_j de los pares de medios con la misma etiqueta. Como
z_i . a_j = q_ij - <q_.j> - v_i, la distancia entre dos perfiles es la de
las filas de q centradas por su media sobre candidatos: depende sólo de los
q_ij ajustados y de ninguna convención (origen, escala, rotación ni
reflexión de los ejes). En 1D es proporcional a |z_i - z_k|.

Modelo nulo: repartir las etiquetas al azar entre los 7 medios, conservando
cuántos son oficialistas (3) y cuántos opositores (4). Hay C(7, 3) = 35 repartos, así
que se enumeran todos y el p-valor es exacto.

Por caso y dimensión, en ``script/output/arg/<caso>/<d>d/``:

    Figure_alignment.pdf   1D: z por medio en barras, con a por candidato en
                           un inset. 2D: plano latente con z de cada medio y
                           la dirección de cada a_j
    Figure_alignment_affinity.pdf  la misma, con cada medio pintado por el
                           candidato con el que tiene mayor afinidad
                           (intensidad proporcional a esa afinidad)
    Figure_favored.pdf     medios agrupados según el candidato que más
                           favorecen respecto del medio promedio y más allá
                           de su tono, argmax_j z_i . a_j (sólo afinidades
                           positivas)
    Figure_outlets.pdf     e^{2v} (arriba) y e^{u} (abajo) por medio
    Figure_candidates.pdf  e^{2b} y e^{t} por candidato
    Figure_validation.pdf  distribución nula exacta del estadístico de
                           test, con el valor observado
    medios.csv             z, v, u, e^{2v}, e^{u}, afinidades, candidato más
                           favorecido y etiqueta externa
    candidatos.csv         a, b, t, e^{2b}, e^{t}
    resumen.csv            menciones, eta0, verosimilitudes y validación

y ``script/output/arg/parametros.md`` con los parámetros de todos los ajustes.

Uso (desde cualquier directorio, con el virtualenv activado):

    python script/arg_analysis.py
    python script/arg_analysis.py --cases generales --dimensions 2
"""

import argparse
import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch

import sentiment_bias as sb
from us_analysis import markdown_table, odds_axis, odds_limits, plot_outlet_odds, set_odds_label, tag

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "DataArg"
OUTPUT = ROOT / "script" / "output" / "arg"

CASES = {  # nombre: (archivo, dimensiones)
    "paso": ("datos_paso_modelo_2d.json", (1, 2)),
    "generales": ("data_modelo_generales_2d.json", (1, 2)),
    "ballotage": ("datos_balottage_1d.json", (1, 2)),
}
DATA = DATA_DIR / CASES["generales"][0]  # el caso del texto principal

# Con la tolerancia por defecto (1e-6) L-BFGS-B se detiene antes del óptimo y
# en 2D los ejes principales rotan entre corridas; con 1e-14 coinciden.
TOL = 1e-14
SIGN_REFERENCE = "Pagina12ok"
COLORS = {"bullrich": "goldenrod", "larreta": "sandybrown", "massa": "steelblue",
          "grabois": "seagreen", "milei": "darkviolet"}
LABELS = {"bullrich": "Bullrich", "larreta": "Larreta", "massa": "Massa", "grabois": "Grabois", "milei": "Milei"}

# Etiquetas externas: Reuters Institute Digital News Report 2023, capítulo de
# Argentina (Mitchelstein y Boczkowski, p. 110). Clarín, La Nación y sus canales
# de cable (TN, LN+) "have been critical of" Fernández y Kirchner; Página/12 y
# C5N "have been supportive of the government", y la TV Pública es percibida
# como "biased in favour of the government". Massa era el candidato del
# oficialismo. Reemplazan a las de grupo mediático (Media Ownership Monitor),
# que el DNR no respalda en varios casos (p. ej., Infobae como Left).
GOVERNMENT = ["Pagina12ok", "C5N.Noticias", "TVPublica"]
OPPOSITION = ["clarincom", "todonoticias", "lanacion", "lanacionmas"]
LABEL_COLORS = {"Critical of the government": "red", "Supportive of the government": "blue", "Unclassified": "gray"}


def case_dir(case: str, dimensions: int) -> Path:
    return OUTPUT / case / f"{dimensions}d"


def load(case: str) -> sb.MentionTensor:
    return sb.read_json(DATA_DIR / CASES[case][0])


def fit(tensor: sb.MentionTensor, restarts: int, seed: int, dimensions: int = 2) -> sb.NeutralFit:
    return sb.fit_neutral(
        tensor, n_dimensions=dimensions, n_restarts=restarts, sign_reference_outlet=SIGN_REFERENCE,
        sign_reference_positive=False, tol=TOL, seed=seed, outlet_tone=True,
    )


def check_conventions(result: sb.NeutralFit) -> None:
    z, a, b, v = result.z.to_numpy(), result.a.to_numpy(), result.b.to_numpy(), result.c.to_numpy()
    q = result.log_odds().to_numpy()
    gram = z.T @ z
    assert np.allclose(z.sum(axis=0), 0, atol=1e-10), f"sum(z) = {z.sum(axis=0)}"
    assert np.isclose((z**2).sum(), 1, atol=1e-10), f"sum|z|^2 = {(z**2).sum():.10f}"
    off_diagonal = gram - np.diag(np.diag(gram))
    assert np.allclose(off_diagonal, 0, atol=1e-10) and np.all(np.diff(np.diag(gram)) <= 0), \
        "z^T z no diagonal decreciente"
    assert np.allclose(a.sum(axis=0), 0, atol=1e-10), f"sum(a) = {a.sum(axis=0)}"
    for name, values in [("v", v), ("u", result.u), ("t", result.t)]:
        assert np.isclose(np.sum(values), 0, atol=1e-10), f"sum({name}) = {np.sum(values):.3e}"
    assert np.allclose(b, q.mean(axis=0), atol=1e-10), "b_j != <q_ij>_i"
    assert np.allclose(v, (q - b).mean(axis=1), atol=1e-10), "v_i != <q_ij - b_j>_j"
    assert np.allclose(q - b - v[:, None], z @ a.T, atol=1e-10), "q - b - v != z a"
    assert result.z.loc[SIGN_REFERENCE, "dim_1"] < 0, f"z_1[{SIGN_REFERENCE}] >= 0"
    print(f"  Convenciones verificadas; z^T z = diag({', '.join(f'{x:.3f}' for x in np.diag(gram))})")


def affinity(result: sb.NeutralFit) -> pd.DataFrame:
    """z_i . a_j = q_ij - <q_.j>_i - v_i: cuánto más favorable que el promedio, más allá del tono."""
    q = result.log_odds()
    values = (q - q.mean(axis=0)).sub(result.c, axis=0)
    assert np.allclose(values, result.z.to_numpy() @ result.a.to_numpy().T, atol=1e-10)
    return values


# --- Validación ---------------------------------------------------------------


def permutation_test(distances: np.ndarray, n_left: int) -> tuple[float, np.ndarray, float]:
    """Distancia media entre pares con la misma etiqueta, su nulo exacto y el p-valor.

    Los primeros ``n_left`` medios de ``distances`` son los oficialistas; el p-valor
    es la fracción de repartos con una distancia media menor o igual.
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
    return observed, null, float((null <= observed).mean())


def validation(result: sb.NeutralFit) -> tuple[float, np.ndarray, float]:
    """Test exacto de las etiquetas oficialismo/oposición sobre los perfiles de afinidad: observado, nulo y p."""
    labelled = GOVERNMENT + OPPOSITION
    missing = set(labelled) - set(result.z.index)
    assert not missing, f"Medios etiquetados que no están en el ajuste: {missing}"
    profiles = affinity(result).loc[labelled].to_numpy()
    distances = np.linalg.norm(profiles[:, None, :] - profiles[None, :, :], axis=2)
    observed, null, p = permutation_test(distances, len(GOVERNMENT))
    print(f"  Validación: observado {observed:.3f}, nulo media {null.mean():.3f}, p = {p:.4f}")
    return observed, null, p


def plot_validation(test: tuple[float, np.ndarray, float], path: Path) -> None:
    observed, null, p = test
    fig, ax = plt.subplots(figsize=(4.5, 3), dpi=300)
    ax.hist(null, bins=15, weights=np.full(len(null), 1 / len(null)), color="tab:blue", alpha=0.8)
    ax.axvline(observed, color="red", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Mean distance between affinity profiles\nof outlets with the same label", size=10)
    ax.set_ylabel("Fraction of label permutations", size=10)
    ax.set_title(f"p = {p:.3f}" if p >= 0.001 else f"p = {p:.1e}", size=10)
    ax.grid(True, alpha=0.15)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --- Figuras ------------------------------------------------------------------


def plot_favored(result: sb.NeutralFit, path: Path) -> None:
    """Cada medio en el panel del candidato que más favorece, ordenado de más a menos afín."""
    values = affinity(result)
    best = values.idxmax(axis=1)
    groups = {s: values.loc[best == s, s].sort_values() for s in values.columns}
    excluded = sorted(o for g in groups.values() for o in g.index[g <= 0])
    groups = {s: g[g > 0] for s, g in groups.items() if (g > 0).any()}
    for s, g in groups.items():
        print(f"    {LABELS[s]} ({len(g)}): {', '.join(g.index[::-1])}")
    if excluded:
        print(f"    Sin afinidad positiva con ninguno ({len(excluded)}): {', '.join(excluded)}")

    sizes = [len(g) for g in groups.values()]
    fig, axes = plt.subplots(len(groups), 1, figsize=(5, 0.24 * sum(sizes) + 2.2), dpi=300, sharex=True,
                             gridspec_kw={"height_ratios": sizes}, squeeze=False)
    for ax, (subject, g) in zip(axes[:, 0], groups.items()):
        rows = np.arange(len(g))  # el más afín arriba
        ax.barh(rows, g.to_numpy(), color=COLORS[subject], edgecolor="k", linewidth=0.5, alpha=0.85)
        ax.set_yticks(rows, g.index, size=8)
        ax.set_ylim(-0.6, len(g) - 0.4)
        ax.axvline(0, color="grey", linewidth=0.75, alpha=0.75)
        ax.set_title(f"{LABELS[subject]} ({len(g)})", color=COLORS[subject], fontweight="bold", size=11)
        ax.grid(True, axis="x", alpha=0.15)
    axes[-1, 0].set_xlabel(r"$z_i \cdot a_j$", size=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def outlet_colors(result: sb.NeutralFit, index, by_affinity: bool, alpha: float) -> tuple[list, list]:
    """Colores de los medios de ``index`` y entradas de la leyenda.

    Sin ``by_affinity``, por la etiqueta externa (oficialismo/oposición). Con
    ``by_affinity``, por el candidato con el que cada medio tiene mayor
    afinidad z_i . a_j, con una intensidad proporcional a esa afinidad (la
    máxima de la muestra, opaca).
    """
    if not by_affinity:
        labels = {**{o: "Supportive of the government" for o in GOVERNMENT}, **{o: "Critical of the government" for o in OPPOSITION}}
        colors = [to_rgba(LABEL_COLORS[labels.get(o, "Unclassified")], alpha) for o in index]
        return colors, [Patch(color=c, alpha=alpha, label=l) for l, c in LABEL_COLORS.items()]
    values = affinity(result)
    best, strength = values.idxmax(axis=1), values.max(axis=1)
    strength = strength / strength.max()
    colors = [to_rgba(COLORS[best[o]], 0.25 + 0.75 * strength[o]) for o in index]
    present = [s for s in values.columns if (best == s).any()]
    return colors, [Patch(color=COLORS[s], label=f"{LABELS[s]} ({int((best == s).sum())})") for s in present]


def plot_alignment_1d(result: sb.NeutralFit, path: Path, by_affinity: bool = False) -> None:
    """1D: z por medio en barras, con a por candidato en un inset.

    Los medios van coloreados por la etiqueta externa o, con ``by_affinity``,
    por el candidato con el que tienen mayor afinidad.
    """
    z, a = result.z["dim_1"].sort_values(), result.a["dim_1"].sort_values()
    m = len(z)
    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=300)
    colors, handles = outlet_colors(result, z.index, by_affinity, 0.8)
    ax.bar(range(m), z.to_numpy(), width=0.8, linewidth=0.5, edgecolor="k", color=colors)
    ax.set_xticks(range(m), z.index, rotation=90, size=8.5)
    ax.tick_params(axis="x", length=2, pad=2)
    ax.set_xlim(-0.7, m - 0.3)
    ax.axhline(0.0, color="k", linewidth=0.6)
    ax.set_ylabel(r"$z_i$", size=18, rotation=0, labelpad=12)
    ax.tick_params(axis="y", labelsize=11)
    ax.grid(True, axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(handles=handles, fontsize=9, loc="upper left")
    top = 1.08 * z.max()
    bottom = min(1.08 * z.min(), -top * 0.60 / 0.40)
    ax.set_ylim(bottom, top)

    zero = -bottom / (top - bottom)  # altura del cero, en fracción de los ejes
    inset = ax.inset_axes([0.60, 0.13, 0.38, zero - 0.17])
    amax = np.abs(a).max()
    inset.bar(range(len(a)), a.to_numpy(), width=0.7, linewidth=0.5, edgecolor="k",
              color=[COLORS[s] for s in a.index], alpha=0.85)
    inset.axhline(0.0, color="k", linewidth=0.6)
    inset.set_xticks(range(len(a)), [LABELS[s] for s in a.index], size=9.5 if len(a) > 3 else 10.5)
    inset.tick_params(axis="x", length=0, pad=3)
    inset.tick_params(axis="y", labelsize=9.5)
    inset.set_ylim(-1.15 * amax, 1.15 * amax)
    inset.set_ylabel(r"$a_j$", size=15, rotation=0, labelpad=10)
    inset.grid(True, axis="y", alpha=0.2)
    inset.set_axisbelow(True)
    inset.set_facecolor("white")
    fig.tight_layout(pad=0.3)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def plot_alignment_2d(result: sb.NeutralFit, path: Path, by_affinity: bool = False) -> None:
    """2D: plano latente con z de cada medio y la dirección de cada a_j.

    Los medios van coloreados por la etiqueta externa o, con ``by_affinity``,
    por el candidato con el que tienen mayor afinidad.
    """
    fig, ax = plt.subplots(figsize=(4.8, 4.8), dpi=300)
    zs = result.z.to_numpy() / np.abs(result.z.to_numpy()).max()
    directions = result.a.div(np.linalg.norm(result.a.to_numpy(), axis=1), axis=0)
    ax.axhline(0, color="grey", linewidth=0.75, alpha=0.75)
    ax.axvline(0, color="grey", linewidth=0.75, alpha=0.75)
    colors, handles = outlet_colors(result, result.z.index, by_affinity, 0.75)
    ax.scatter(zs[:, 0], zs[:, 1], c=colors, s=30, edgecolor="k", linewidth=0.5, zorder=3)
    for subject, (x, y) in directions.iterrows():
        ax.annotate("", xy=(x, y), xytext=(0, 0), zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=COLORS[subject], linewidth=1.5, mutation_scale=12))
        ax.annotate(LABELS[subject], (x, y), xytext=(4 * np.sign(x), 4 * np.sign(y)), textcoords="offset points",
                    ha="left" if x >= 0 else "right", va="bottom" if y >= 0 else "top",
                    color=COLORS[subject], fontsize=8, fontweight="bold")
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$z_1 \,\backslash\, a_1$", size=14)
    ax.set_ylabel(r"$z_2 \,\backslash\, a_2$", size=14)
    ax.legend(handles=handles, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15),
              ncol=1 if max(len(h.get_label()) for h in handles) > 15 else min(len(handles), 3), frameon=False)
    ax.grid(True, alpha=0.15)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_candidate_odds(result: sb.NeutralFit, path: Path) -> None:
    """Contexto e^{2b_j} (izquierda) y carga evaluativa e^{t_j} (derecha), en el mismo orden (por a_1)."""
    order = result.a["dim_1"].sort_values().index
    fig, axes = plt.subplots(1, 2, figsize=(7.5 if len(order) > 3 else 7, 3), dpi=300)
    for ax, values, factor, label, letter in [
        (axes[0], result.b, 2, r"Context ($e^{2b_j}$)", "a"),
        (axes[1], result.t, 1, r"Valence load ($e^{t_j}$)", "b"),
    ]:
        odds = np.exp(factor * values[order].to_numpy())
        ax.bar(range(len(order)), odds - 1, bottom=1, width=0.65, linewidth=0.6, edgecolor="k",
               color=[COLORS[s] for s in order], alpha=0.85)
        ax.set_yscale("log")
        limits = odds_limits(odds, 1.3)
        ax.set_ylim(*limits)
        odds_axis(ax.yaxis, limits)
        ax.set_xticks(range(len(order)), [LABELS[s] for s in order], size=9 if len(order) > 3 else 10)
        ax.axhline(1.0, color="k", linewidth=0.6)
        set_odds_label(ax, label)
        ax.tick_params(axis="y", labelsize=9)
        ax.grid(True, axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        tag(ax, letter)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# --- Tablas -------------------------------------------------------------------


def outlet_table(result: sb.NeutralFit, tensor: sb.MentionTensor) -> pd.DataFrame:
    counts = tensor.counts
    labels = {**{o: "Supportive of the government" for o in GOVERNMENT}, **{o: "Critical of the government" for o in OPPOSITION}}
    d = result.n_dimensions
    table = pd.DataFrame({f"z_{k + 1}": result.z[f"dim_{k + 1}"] for k in range(d)})
    table = table.assign(v=result.c, u=result.u, **{"e^2v": np.exp(2 * result.c), "e^u": np.exp(result.u)})
    values = affinity(result)
    table = table.join(values.add_prefix("afinidad_"))
    table["candidato_favorecido"] = values.idxmax(axis=1).map(LABELS)
    table["etiqueta"] = [labels.get(o, "") for o in table.index]
    table["menciones"] = counts.sum(axis=(1, 2))
    table["fraccion_neutras"] = counts[..., 1].sum(axis=1) / counts.sum(axis=(1, 2))
    return table.sort_values("z_1")


def subject_table(result: sb.NeutralFit, tensor: sb.MentionTensor) -> pd.DataFrame:
    counts = tensor.counts
    d = result.n_dimensions
    table = pd.DataFrame({f"a_{k + 1}": result.a[f"dim_{k + 1}"] for k in range(d)})
    table = table.assign(b=result.b, t=result.t, **{"e^2b": np.exp(2 * result.b), "e^t": np.exp(result.t)})
    table["menciones"] = counts.sum(axis=(0, 2))
    table["fraccion_neutras"] = counts[..., 1].sum(axis=0) / counts.sum(axis=(0, 2))
    return table.rename(index=LABELS).sort_values("a_1")


def run(case: str, dimensions: int, restarts: int, seed: int) -> tuple[dict, str]:
    outdir = case_dir(case, dimensions)
    outdir.mkdir(parents=True, exist_ok=True)
    tensor = load(case)
    counts = tensor.counts
    k = tensor.n_subjects
    saturated = k <= dimensions + 1
    print(f"{case} {dimensions}D: {tensor.n_outlets} medios x {k} candidatos, {tensor.n_mentions} menciones,"
          f" {counts[..., 1].sum() / counts.sum():.1%} neutras{' (saturado)' if saturated else ''}")
    result = fit(tensor, restarts, seed, dimensions)
    print(f"  Rango de pérdidas entre restarts (bloque de signo): {np.ptp(result.losses):.1e}")
    check_conventions(result)

    print("  Candidato que más favorece cada medio (z_i . a_j):")
    plot_favored(result, outdir / "Figure_favored.pdf")
    if dimensions == 1:
        plot_alignment_1d(result, outdir / "Figure_alignment.pdf")
        plot_alignment_1d(result, outdir / "Figure_alignment_affinity.pdf", by_affinity=True)
    else:
        plot_alignment_2d(result, outdir / "Figure_alignment.pdf")
        plot_alignment_2d(result, outdir / "Figure_alignment_affinity.pdf", by_affinity=True)
    plot_outlet_odds(result, outdir / "Figure_outlets.pdf")
    plot_candidate_odds(result, outdir / "Figure_candidates.pdf")
    test = validation(result)
    plot_validation(test, outdir / "Figure_validation.pdf")

    outlets, subjects = outlet_table(result, tensor), subject_table(result, tensor)
    outlets.to_csv(outdir / "medios.csv")
    subjects.to_csv(outdir / "candidatos.csv")
    favored = outlets["candidato_favorecido"].value_counts()
    summary = {
        "caso": case,
        "dimensiones": dimensions,
        "medios": tensor.n_outlets,
        "candidatos": k,
        "saturado": saturated,
        "menciones": tensor.n_mentions,
        "fraccion_neutras": counts[..., 1].sum() / counts.sum(),
        "eta0": result.eta0,
        "e^eta0": np.exp(result.eta0),
        "log_likelihood_signo": result.log_likelihood_sign,
        "log_likelihood_evaluativo": result.log_likelihood_evaluative,
        "fraccion_varianza_eje_1": float(np.diag(result.z.to_numpy().T @ result.z.to_numpy())[0]),
        "p_validacion": test[2],
        **{f"medios_favorecen_{s}": int(favored.get(s, 0)) for s in subjects.index},
    }
    pd.Series(summary).to_csv(outdir / "resumen.csv", header=False)
    print(f"  eta0 = {result.eta0:.3f}")
    print(subjects.round(3).to_string())
    print(f"  Figuras y tablas en {outdir}\n")
    section = (
        f"## {case}, {dimensions}D\n\n"
        f"{tensor.n_outlets} medios x {k} candidatos, {tensor.n_mentions} menciones"
        f" ({summary['fraccion_neutras']:.1%} neutras){', saturado' if saturated else ''}."
        f" eta0 = {result.eta0:.3f} (e^eta0 = {np.exp(result.eta0):.3f})."
        f" Validación oficialismo/oposición: p = {test[2]:.4f}.\n\n"
        f"### Candidatos\n\n{markdown_table(subjects)}\n\n### Medios (ordenados por z_1)\n\n"
        f"{markdown_table(outlets.drop(columns=[c for c in outlets.columns if c.startswith('afinidad_')]))}\n\n"
    )
    return summary, section


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", nargs="+", default=list(CASES), choices=list(CASES))
    parser.add_argument("--dimensions", type=int, nargs="+", default=[1, 2], choices=(1, 2))
    parser.add_argument("--restarts", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    summaries, sections = [], []
    for case in args.cases:
        for d in CASES[case][1]:
            if d in args.dimensions:
                summary, section = run(case, d, args.restarts, args.seed)
                summaries.append(summary)
                sections.append(section)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "parametros.md"
    path.write_text(
        "# Parámetros inferidos, Argentina 2023\n\n"
        "Modelo: q_ij = a_j . z_i + b_j + v_i (signo) y eta_ij = eta0 + u_i + t_j (evaluativo).\n"
        "Convenciones: sum(z) = sum(a) = sum(v) = sum(u) = sum(t) = 0, sum|z|^2 = 1, z^T z diagonal"
        " y decreciente, Página/12 con z_1 < 0.\n\n" + "".join(sections)
    )
    print("Resumen:")
    print(pd.DataFrame(summaries).set_index(["caso", "dimensiones"]).T.to_string(float_format=lambda x: f"{x:.4g}"))
    print(f"\nTodos los parámetros en {path}")


if __name__ == "__main__":
    main()
