"""Argentina 2023 (primera vuelta): ¿alcanza una dimensión una vez separado el tono?

Compara cuatro variantes del bloque de signo del modelo con neutros sobre
``data/DataArg/data_modelo_generales_2d.json`` (el bloque evaluativo es el
mismo en todas, así que no entra en la comparación):

    1D            q_ij = a_j z_i + b_j
    1D + tono     q_ij = a_j z_i + b_j + v_i
    2D            q_ij = a_j . z_i + b_j          (el modelo del paper)
    2D + tono     q_ij = a_j . z_i + b_j + v_i    (saturado: k = d + 1)

con tres criterios:

    - log-verosimilitud sin penalizar y AIC, contando parámetros libres
      (descontado el gauge): 1D m+2k-2, 1D+tono 2m+2k-4, 2D 2m+3k-6,
      2D+tono 3m+3k-9 = mk;
    - validación cruzada por thinning binomial: cada conteo se parte al azar
      en dos mitades, se ajusta con una y se evalúa la log-verosimilitud del
      bloque de signo en la otra, en nats por mención evaluativa; se repite
      ``--cv-splits`` veces y se reporta la diferencia con el 2D del paper,
      con su error estándar.

Después detalla el 1D + tono: a, b y v; asignación de cada medio al
candidato que favorece más que el promedio, más allá de su tono
(argmax_j a_j z_i = q_ij - b_j - v_i); y la validación contra las etiquetas
Left/Right (Tabla VII del suplementario): Mann-Whitney sobre z y test exacto
de permutaciones sobre la distancia entre perfiles (q_ij - b_j - v_i)_j.

Guarda en ``script/output/neutral/arg2023_1d_tone/``: Figure.pdf (z coloreado
por etiqueta arriba; a y b abajo), Figure_tono.pdf (v), comparacion.csv y
parametros.csv.

Uso (desde cualquier directorio, con el virtualenv activado; tarda unos
minutos):

    python script/arg_neutral_1d_tone.py
    python script/arg_neutral_1d_tone.py --cv-splits 20
"""

import argparse
import itertools

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.spatial.distance import pdist, squareform
from scipy.stats import mannwhitneyu

import sentiment_bias as sb
from arg_runoff import LABEL_COLORS, LEFT, RIGHT
from figure4 import COLORS, DATA, LABELS, SIGN_REFERENCE, TOL
from us_common import OUTPUT, bar_panel, compose_panels

VARIANTS = {  # nombre: (D, tono)
    "1D": (1, False),
    "1D + tono": (1, True),
    "2D": (2, False),
    "2D + tono": (2, True),
}


def free_parameters(m: int, k: int, d: int, tone: bool) -> int:
    """Parámetros del bloque de signo descontando el gauge."""
    raw = (m + k) * d + k + (m if tone else 0)
    gauge = d * d + d + ((d + 1) if tone else 0)
    return raw - gauge


def fit(tensor: sb.MentionTensor, d: int, tone: bool, restarts: int, seed: int) -> sb.NeutralFit:
    return sb.fit_neutral(
        tensor, n_dimensions=d, n_restarts=restarts, sign_reference_outlet=SIGN_REFERENCE,
        sign_reference_positive=False, tol=TOL, seed=seed, outlet_tone=tone,
    )


def sign_log_likelihood(q: np.ndarray, counts: np.ndarray) -> float:
    s = counts[..., 2] - counts[..., 0]
    n_eval = counts[..., 2] + counts[..., 0]
    return float(np.sum(q * s - n_eval * np.logaddexp(q, -q)))


def cross_validation(tensor, splits: int, restarts: int) -> pd.DataFrame:
    rows = []
    for split in range(splits):
        rng = np.random.default_rng(1000 + split)
        train = rng.binomial(tensor.counts, 0.5)
        test = tensor.counts - train
        n_test = float(test[..., [0, 2]].sum())
        train_tensor = sb.from_array(train, outlets=tensor.outlets, subjects=tensor.subjects)
        for name, (d, tone) in VARIANTS.items():
            q = fit(train_tensor, d, tone, restarts, split).log_odds().to_numpy()
            rows.append({"split": split, "variant": name,
                         "nats_per_mention": sign_log_likelihood(q, test) / n_test})
        print(f"  partición {split + 1}/{splits}")
    return pd.DataFrame(rows)


def profile_permutation_test(profiles: pd.DataFrame) -> float:
    """p exacto: distancia media entre perfiles de medios con la misma etiqueta."""
    labelled = LEFT + RIGHT
    distances = squareform(pdist(profiles.loc[labelled].to_numpy()))
    n = len(labelled)
    upper = np.triu_indices(n, 1)
    pairs = distances[upper]

    def statistic(left: tuple[int, ...]) -> float:
        is_left = np.isin(np.arange(n), left)
        return float(pairs[(is_left[:, None] == is_left[None, :])[upper]].mean())

    observed = statistic(tuple(range(len(LEFT))))
    null = np.array([statistic(c) for c in itertools.combinations(range(n), len(LEFT))])
    return float((null <= observed).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--restarts", type=int, default=10)
    parser.add_argument("--cv-splits", type=int, default=10)
    parser.add_argument("--cv-restarts", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    outdir = OUTPUT / "neutral" / "arg2023_1d_tone"
    outdir.mkdir(parents=True, exist_ok=True)

    tensor = sb.read_json(DATA)
    m, k = tensor.n_outlets, tensor.n_subjects
    print(f"{m} medios x {k} candidatos, {tensor.n_mentions} menciones,"
          f" {int(tensor.counts[..., [0, 2]].sum())} evaluativas")

    # --- Comparación de variantes ------------------------------------------
    fits = {name: fit(tensor, d, tone, args.restarts, args.seed) for name, (d, tone) in VARIANTS.items()}
    print("\nAjuste completo:")
    table = []
    for name, (d, tone) in VARIANTS.items():
        f = fits[name]
        p = free_parameters(m, k, d, tone)
        ll = f.log_likelihood_sign
        table.append({"variant": name, "free_parameters": p, "log_likelihood": ll,
                      "AIC": -2 * ll + 2 * p, "restart_loss_range": float(np.ptp(f.losses))})
    table = pd.DataFrame(table).set_index("variant")
    print(table.round(2).to_string())

    print(f"\nValidación cruzada ({args.cv_splits} particiones por thinning binomial):")
    cv = cross_validation(tensor, args.cv_splits, args.cv_restarts)
    wide = cv.pivot(index="split", columns="variant", values="nats_per_mention")
    for name in VARIANTS:
        delta = wide[name] - wide["2D"]
        table.loc[name, "cv_nats_vs_2D"] = delta.mean()
        table.loc[name, "cv_se"] = delta.std(ddof=1) / np.sqrt(len(delta))
        print(f"  {name:<10} {wide[name].mean():.5f} nats/mención   vs 2D: "
              f"{delta.mean():+.5f} ± {delta.std(ddof=1) / np.sqrt(len(delta)):.5f}")
    table.to_csv(outdir / "comparacion.csv")
    cv.to_csv(outdir / "cv.csv", index=False)

    # --- Detalle del 1D + tono ---------------------------------------------
    result = fits["1D + tono"]
    z, a, b, v = result.z["dim_1"], result.a["dim_1"], result.b, result.c
    q = result.log_odds()
    profiles = q.sub(b, axis=1).sub(v, axis=0)
    assert np.allclose(profiles, np.outer(z, a), atol=1e-10), "q - b - v != z a"
    assert np.isclose(a.sum(), 0, atol=1e-10) and np.isclose(v.sum(), 0, atol=1e-10)
    print("\n1D + tono:")
    print(f"  a = { {LABELS[s]: round(x, 2) for s, x in a.items()} }")
    print(f"  b = { {LABELS[s]: round(x, 2) for s, x in b.items()} }")
    print(f"  v: de {v.min():+.2f} ({v.idxmin()}) a {v.max():+.2f} ({v.idxmax()})")
    aligned = profiles.idxmax(axis=1)
    print(f"  medios por candidato: { {LABELS[s]: int((aligned == s).sum()) for s in a.index} }")
    for s in a.index:
        members = profiles.loc[aligned == s, s].sort_values(ascending=False)
        print(f"    {LABELS[s]}: {', '.join(members.index)}")
    mw = mannwhitneyu(z[LEFT], z[RIGHT], alternative="two-sided")
    print(f"  Left/Right: Mann-Whitney sobre z p = {mw.pvalue:.4f}"
          f" (z medio Left {z[LEFT].mean():+.3f}, Right {z[RIGHT].mean():+.3f});"
          f" permutaciones sobre perfiles p = {profile_permutation_test(profiles):.4f}")

    labels = {**{o: "Left" for o in LEFT}, **{o: "Right" for o in RIGHT}}
    zs = z.sort_values()
    panels = [outdir / f"Figure_{p}.pdf" for p in ("top", "bottom_left", "bottom_right")]
    fig, ax = plt.subplots(figsize=(8, 3.5), dpi=300)
    ax.bar(range(len(zs)), zs.to_numpy(), linewidth=0.75, edgecolor="k",
           color=[LABEL_COLORS[labels.get(o, "Unclassified")] for o in zs.index])
    ax.set_xticks(range(len(zs)), zs.index, rotation=90, size=9)
    ax.axhline(0.0, color="grey", linewidth=0.75, alpha=0.75)
    ax.set_ylabel("z", size=24, rotation=0, labelpad=8)
    ax.grid(True, alpha=0.15)
    ax.legend(handles=[Patch(color=c, label=l) for l, c in LABEL_COLORS.items()], fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(panels[0])
    plt.close(fig)
    order = a.sort_values().index
    bar_panel(a[order].to_numpy(), [LABELS[s] for s in order], [COLORS[s] for s in order],
              "a", (3, 2), 8, 16, panels[1])
    bar_panel(b[order].to_numpy(), [LABELS[s] for s in order], "lightgray", "b", (3, 2), 8, 16, panels[2])
    compose_panels(*panels, outdir / "Figure.pdf")
    vs = v.sort_values()
    vmax = np.abs(vs).max()
    bar_panel(vs.to_numpy(), vs.index, plt.cm.RdYlGn(plt.Normalize(-vmax, vmax)(vs.to_numpy())),
              "v", (8, 3.5), 10, 24, outdir / "Figure_tono.pdf")
    result.outlets.rename(columns={"dim_1": "z", "c": "v"}).to_csv(outdir / "parametros.csv")
    print(f"\nFiguras y tablas en {outdir}")


if __name__ == "__main__":
    main()
