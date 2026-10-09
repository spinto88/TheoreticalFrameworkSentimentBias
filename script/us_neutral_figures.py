"""Figuras 2 y 3 del paper con el modelo que trata los neutros (``fit_neutral``).

Ajusta ``sb.fit_neutral`` (1D) a los datos de EE.UU. con la misma convención
que us_figures.py (Breitbart con z > 0), por defecto con el tono por medio
c_i en el bloque de signo, q_ij = z_i a_j + b_j + c_i (``outlet_tone=True``).
Verifica las convenciones de ese bloque —sum(z) = 0, sum(z^2) = 1,
sum(a) = 0, sum(c) = 0, b_j = <q_ij>_i, c_i = <q_ij - b_j>_j y
q - b - c = z a— y las del bloque evaluativo, sum(u) = sum(t) = 0. Con
``--sin-tono`` ajusta sin c_i y verifica las de us_common.py.

Por año guarda en ``script/output/neutral_tone/<año>/`` (``neutral/`` sin tono):

    Figure2.pdf          z, a, b del bloque de signo (mismo armado que la Fig. 2)
    Figure2_tono.pdf     c de cada medio (sólo con tono)
    Figure2_neutros.pdf  u de cada medio (izquierda) y t de cada candidato
                         (derecha), en una sola fila
    Figure3.pdf          z contra el sesgo MB/FC, con la Spearman
    Figure_u_factual.pdf u contra el factual value de MB/FC (0 = muy factual,
                         10 = muy poco factual), con la Spearman
    parametros.csv       z, c, u por medio; a, b, t por sujeto; eta0

más los paneles sueltos de Figure2. Con tono, compara además con el ajuste
sin tono: Spearman de cada z contra MB/FC, Spearman entre ambos z y test de
cociente de verosimilitud del bloque de signo (Δp = m - 2).

Uso (desde cualquier directorio, con el virtualenv activado):

    python script/us_neutral_figures.py              # 2024, la del paper
    python script/us_neutral_figures.py --years 2016 2020 2024
    python script/us_neutral_figures.py --sin-tono
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2, spearmanr

import sentiment_bias as sb
from us_common import (
    COLORS,
    DEMOCRATS,
    REPUBLICANS,
    DATA_DIR,
    MARKERS,
    OUTPUT,
    SIGN_REFERENCE,
    TOL,
    YEARS,
    bar_panel,
    check_conventions,
    load,
    plot_mbfc,
    plot_parameters,
)


def fit_neutral(tensor: sb.MentionTensor, restarts: int, seed: int, outlet_tone: bool) -> sb.NeutralFit:
    """Ajuste 1D con neutros, con la convención de signo del paper."""
    return sb.fit_neutral(
        tensor,
        n_dimensions=1,
        n_restarts=restarts,
        sign_reference_outlet=SIGN_REFERENCE,
        tol=TOL,
        seed=seed,
        outlet_tone=outlet_tone,
    )


def check_tone_conventions(result: sb.NeutralFit) -> None:
    """Convenciones con tono por medio: las de us_common, con q - b - c = z a en lugar de q - b = z a."""
    z, a, b, c = result.z["dim_1"], result.a["dim_1"], result.b, result.c
    q = result.log_odds()
    assert np.isclose(z.sum(), 0, atol=1e-10), f"sum(z) = {z.sum():.3e}"
    assert np.isclose((z**2).sum(), 1, atol=1e-10), f"sum(z^2) = {(z**2).sum():.10f}"
    assert np.isclose(a.sum(), 0, atol=1e-10), f"sum(a) = {a.sum():.3e}"
    assert np.isclose(c.sum(), 0, atol=1e-10), f"sum(c) = {c.sum():.3e}"
    assert np.allclose(b, q.mean(axis=0), atol=1e-10), "b_j != promedio_i q_ij"
    assert np.allclose(c, (q - b).mean(axis=1), atol=1e-10), "c_i != promedio_j (q_ij - b_j)"
    assert np.allclose(q.sub(b, axis=1).sub(c, axis=0), np.outer(z, a), atol=1e-10), "q - b - c != z a"
    assert z[SIGN_REFERENCE] > 0, f"z[{SIGN_REFERENCE}] = {z[SIGN_REFERENCE]:+.4f}"
    republicans, democrats = a[a.index.isin(REPUBLICANS)], a[a.index.isin(DEMOCRATS)]
    assert (republicans > 0).all(), f"a republicanos: {republicans.to_dict()}"
    assert (democrats < 0).all(), f"a demócratas: {democrats.to_dict()}"
    print("  Convenciones verificadas (con tono por medio):")
    print(f"    sum(z) = {z.sum():+.1e}   sum(z^2) = {(z**2).sum():.10f}   sum(a) = {a.sum():+.1e}"
          f"   sum(c) = {c.sum():+.1e}")
    print(f"    z[{SIGN_REFERENCE}] = {z[SIGN_REFERENCE]:+.4f}")
    print(f"    a = {a.round(3).to_dict()}")
    print(f"    b = {b.round(3).to_dict()}")


def check_evaluative_gauge(result: sb.NeutralFit) -> None:
    assert np.isclose(result.u.sum(), 0, atol=1e-10), f"sum(u) = {result.u.sum():.3e}"
    assert np.isclose(result.t.sum(), 0, atol=1e-10), f"sum(t) = {result.t.sum():.3e}"
    print(f"    sum(u) = {result.u.sum():+.1e}   sum(t) = {result.t.sum():+.1e}"
          f"   eta0 = {result.eta0:+.4f}")
    print(f"    t = {result.t.round(3).to_dict()}")


def plot_neutral_parameters(
    result: sb.NeutralFit, outdir: Path, name: str, subject_labels: dict[str, str] | None = None,
) -> Path:
    """Una sola fila: u de cada medio (izquierda) y t de cada candidato (derecha).

    ``subject_labels`` traduce los nombres de los candidatos para el eje.
    """
    u = result.u.sort_values()
    t = result.t.sort_values()
    umax, tmax = np.abs(u).max(), np.abs(t).max()

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(7, 2.8), dpi=300, gridspec_kw={"width_ratios": [len(u), 3 * len(t)]},
    )
    for ax, values, vmax, label, size in [(left, u, umax, "u", 7), (right, t, tmax, "t", 8)]:
        colors = plt.cm.PuOr(plt.Normalize(-vmax, vmax)(values.to_numpy()))
        ax.bar(range(len(values)), values.to_numpy(), color=colors, linewidth=0.75, edgecolor="k")
        names = [subject_labels.get(n, n) for n in values.index] if ax is right and subject_labels else values.index
        ax.set_xticks(range(len(values)), names, rotation=90, size=size)
        ax.set_xlim(-0.6, len(values) - 0.4)
        ax.axhline(0.0, color="grey", linewidth=0.75, alpha=0.75)
        ax.set_ylabel(label, size=16, rotation=0, labelpad=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(True, alpha=0.15)
    fig.tight_layout()
    path = outdir / f"{name}.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_factual(result: sb.NeutralFit, year: int, outdir: Path, name: str) -> float:
    """Dispersión de u contra el factual value de MB/FC. Devuelve la Spearman."""
    raw = pd.read_csv(DATA_DIR / f"data{year}.csv").set_index("page_name")
    table = raw[["media_bias", "factual_value"]].join(result.u).dropna(subset=["factual_value"])
    unknown = set(table["media_bias"]) - set(MARKERS)
    assert not unknown, f"Etiquetas MB/FC sin estilo asignado: {unknown}"
    dropped = sorted(set(result.u.index) - set(table.index))
    rho = spearmanr(table["u"], table["factual_value"]).statistic
    print(f"  Factual MB/FC: {len(table)} medios con factual_value (sin dato: {', '.join(dropped) or 'ninguno'})")
    print(f"  Spearman(u, factual value) = {rho:.4f}")

    fig, ax = plt.subplots(figsize=(5, 3), dpi=300)
    for label, group in table.groupby("media_bias"):
        ax.scatter(group["u"], group["factual_value"], marker=MARKERS[label],
                   color=COLORS[label], s=75, alpha=0.65)
    ulim = 1.1 * np.abs(table["u"]).max()
    ax.set_xlim(-ulim, ulim)
    ax.set_ylim(0, 10)
    ax.set_xlabel("u", size=30, labelpad=-2)
    ax.set_ylabel("MB/FC factual value", size=15)
    ax.tick_params(axis="x", labelsize=10)
    ax.tick_params(axis="y", labelsize=12)
    ax.grid(True, alpha=0.15)
    ax.set_title(f"Spearman coefficient: {rho:.2f}", size=10)
    fig.tight_layout()
    fig.savefig(outdir / f"{name}.pdf")
    plt.close(fig)
    return float(rho)


def save_parameters(result: sb.NeutralFit, path: Path) -> None:
    outlets = result.outlets.rename(columns={"dim_1": "z"})
    subjects = result.subjects.rename(columns={"dim_1": "a"})
    table = pd.concat(
        [outlets.assign(kind="outlet"), subjects.assign(kind="subject")]
    ).rename_axis("name")
    table.loc["eta0", ["kind", "eta0"]] = ["global", result.eta0]
    table.to_csv(path)


def plot_tone(result: sb.NeutralFit, outdir: Path, name: str) -> None:
    """c de cada medio, ordenado: cuánto más positivo que el promedio es con todos los candidatos."""
    c = result.c.sort_values()
    cmax = np.abs(c).max()
    bar_panel(c.to_numpy(), c.index, plt.cm.RdYlGn(plt.Normalize(-cmax, cmax)(c.to_numpy())),
              "c", (8, 3.5), 10, 24, outdir / f"{name}.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", type=int, nargs="+", default=[2024], choices=YEARS)
    parser.add_argument("--restarts", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sin-tono", action="store_true",
                        help="ajustar sin el tono por medio c_i (salida en output/neutral/)")
    args = parser.parse_args()
    outlet_tone = not args.sin_tono

    summary = []
    for year in args.years:
        outdir = OUTPUT / ("neutral_tone" if outlet_tone else "neutral") / str(year)
        outdir.mkdir(parents=True, exist_ok=True)
        tensor, mbfc = load(year)
        counts = tensor.counts
        print(f"{year}: {tensor.n_outlets} medios x {tensor.n_subjects} candidatos, "
              f"{tensor.n_mentions} menciones, {counts[..., 1].sum() / counts.sum():.1%} neutras")

        result = fit_neutral(tensor, args.restarts, args.seed, outlet_tone)
        print(f"  Rango de pérdidas entre restarts (bloque de signo): {np.ptp(result.losses):.2e}")
        if outlet_tone:
            check_tone_conventions(result)
        else:
            check_conventions(result)
        check_evaluative_gauge(result)

        plot_parameters(result, outdir, "Figure2")
        plot_neutral_parameters(result, outdir, "Figure2_neutros")
        rho = plot_mbfc(result, mbfc, outdir, "Figure3")
        plot_factual(result, year, outdir, "Figure_u_factual")
        save_parameters(result, outdir / "parametros.csv")
        if not outlet_tone:
            summary.append((year, rho, outdir))
            print()
            continue

        plot_tone(result, outdir, "Figure2_tono")
        print(f"  c: de {result.c.min():+.2f} ({result.c.idxmin()}) a {result.c.max():+.2f} ({result.c.idxmax()})")
        print("  Comparación con el modelo con neutros sin tono:")
        plain = fit_neutral(tensor, args.restarts, args.seed, outlet_tone=False)
        table = mbfc.join(plain.z["dim_1"].rename("z")).dropna(subset=["bias_value"])
        rho_plain = spearmanr(table["z"], table["bias_value"]).statistic
        rho_z = spearmanr(plain.z["dim_1"], result.z["dim_1"]).statistic
        lr = 2 * (result.log_likelihood_sign - plain.log_likelihood_sign)
        dp = tensor.n_outlets - 2  # c_i suma m parámetros; el gauge quita sum(c) y sum(a)
        print(f"    Spearman(z, MB/FC): sin tono {rho_plain:.4f}, con tono {rho:.4f}")
        print(f"    Spearman(z sin tono, z con tono) = {rho_z:.4f}")
        print(f"    2Δlog-verosimilitud = {lr:.1f} con Δp = {dp}: AIC {'prefiere' if lr > 2 * dp else 'no prefiere'}"
              f" el tono (umbral {2 * dp}), p LR = {chi2.sf(lr, dp):.1e}")
        summary.append((year, rho, outdir))
        print()

    print("Resumen:")
    for year, rho, outdir in summary:
        print(f"  {year}: Spearman(z, MB/FC) {rho:.2f}   {outdir.relative_to(OUTPUT)}")


if __name__ == "__main__":
    main()
