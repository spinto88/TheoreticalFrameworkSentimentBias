"""Figuras 2 y 3 del paper con el modelo que trata los neutros (``fit_neutral``).

Ajusta ``sb.fit_neutral`` (1D) a los datos de EE.UU. con la misma convención
que us_figures.py —gauge de ``canonicalize``, Breitbart con z > 0— y verifica
las mismas convenciones del bloque de signo (ver us_common.py). Además
verifica el gauge del bloque evaluativo, sum(u) = sum(t) = 0.

Por año guarda en ``script/output/neutral/<año>/``:

    Figure2.pdf          z, a, b del bloque de signo (mismo armado que la Fig. 2)
    Figure2_neutros.pdf  u (arriba), t (abajo izq.) e histograma de la fracción
                         observada de neutros por celda, con el techo 1/3 del
                         modelo original (abajo der.)
    Figure3.pdf          z contra el sesgo MB/FC, con la Spearman
    Figure_u_factual.pdf u contra el factual value de MB/FC (0 = muy factual,
                         10 = muy poco factual), con la Spearman
    parametros.csv       z, u por medio; a, b, t por sujeto; lambda0

más los paneles sueltos de las figuras compuestas. Para comparar, también
ajusta el modelo original y reporta la Spearman de su z contra MB/FC, la
Spearman entre ambos z y la diferencia de log-verosimilitud (las dos están
en la misma escala).

Uso (desde cualquier directorio, con el virtualenv activado):

    python script/us_neutral_figures.py              # 2024, la del paper
    python script/us_neutral_figures.py --years 2016 2020 2024
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import sentiment_bias as sb
from us_common import (
    COLORS,
    DATA_DIR,
    MARKERS,
    OUTPUT,
    SIGN_REFERENCE,
    TOL,
    YEARS,
    bar_panel,
    check_conventions,
    compose_panels,
    fit,
    load,
    plot_mbfc,
    plot_parameters,
)


def fit_neutral(tensor: sb.MentionTensor, restarts: int, seed: int) -> sb.NeutralFit:
    """Ajuste 1D con neutros, con la convención de signo del paper."""
    return sb.fit_neutral(
        tensor,
        n_dimensions=1,
        n_restarts=restarts,
        sign_reference_outlet=SIGN_REFERENCE,
        tol=TOL,
        seed=seed,
    )


def check_evaluative_gauge(result: sb.NeutralFit) -> None:
    assert np.isclose(result.u.sum(), 0, atol=1e-10), f"sum(u) = {result.u.sum():.3e}"
    assert np.isclose(result.t.sum(), 0, atol=1e-10), f"sum(t) = {result.t.sum():.3e}"
    print(f"    sum(u) = {result.u.sum():+.1e}   sum(t) = {result.t.sum():+.1e}"
          f"   lambda0 = {result.lambda0:+.4f}")
    print(f"    t = {result.t.round(3).to_dict()}")


def plot_neutral_parameters(result: sb.NeutralFit, outdir: Path, name: str) -> Path:
    """u arriba, t abajo a la izquierda, fracción observada de neutros abajo a la derecha."""
    u = result.u.sort_values()
    t = result.t.sort_values()
    counts = result.data.counts
    totals = counts.sum(axis=-1)
    share = counts[..., 1][totals > 0] / totals[totals > 0]

    umax, tmax = np.abs(u).max(), np.abs(t).max()
    panels = [outdir / f"{name}_{p}.pdf" for p in ("top", "bottom_left", "bottom_right")]
    bar_panel(u.to_numpy(), u.index, plt.cm.PuOr(plt.Normalize(-umax, umax)(u.to_numpy())),
              "u", (8, 3.5), 10, 24, panels[0])
    bar_panel(t.to_numpy(), t.index, plt.cm.PuOr(plt.Normalize(-tmax, tmax)(t.to_numpy())),
              "t", (3, 2), 8, 16, panels[1])

    fig, ax = plt.subplots(figsize=(3, 2), dpi=300)
    ax.hist(share, bins=np.linspace(0, 1, 21), color="lightgray", edgecolor="k", linewidth=0.75)
    ax.axvline(1 / 3, color="k", linestyle="--", linewidth=1)
    ax.set_xlabel(r"$n^0_{ij}/n_{ij}$", size=10)
    ax.set_ylabel("cells", size=8)
    ax.tick_params(labelsize=8)
    ax.grid(True, alpha=0.15)
    fig.tight_layout()
    fig.savefig(panels[2])
    plt.close(fig)

    compose_panels(*panels, outdir / f"{name}.pdf")
    return outdir / f"{name}.pdf"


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
    table.loc["lambda0", ["kind", "lambda0"]] = ["global", result.lambda0]
    table.to_csv(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", type=int, nargs="+", default=[2024], choices=YEARS)
    parser.add_argument("--restarts", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    summary = []
    for year in args.years:
        outdir = OUTPUT / "neutral" / str(year)
        outdir.mkdir(parents=True, exist_ok=True)
        tensor, mbfc = load(year)
        counts = tensor.counts
        print(f"{year}: {tensor.n_outlets} medios x {tensor.n_subjects} candidatos, "
              f"{tensor.n_mentions} menciones, {counts[..., 1].sum() / counts.sum():.1%} neutras")

        result = fit_neutral(tensor, args.restarts, args.seed)
        print(f"  Rango de pérdidas entre restarts (bloque de signo): {np.ptp(result.losses):.2e}")
        check_conventions(result)
        check_evaluative_gauge(result)

        plot_parameters(result, outdir, "Figure2")
        plot_neutral_parameters(result, outdir, "Figure2_neutros")
        rho = plot_mbfc(result, mbfc, outdir, "Figure3")
        plot_factual(result, year, outdir, "Figure_u_factual")
        save_parameters(result, outdir / "parametros.csv")

        print("  Comparación con el modelo original:")
        original = fit(tensor, args.restarts, args.seed)
        z_old, z_new = original.z["dim_1"], result.z["dim_1"]
        table = mbfc.join(z_old.rename("z")).dropna(subset=["bias_value"])
        rho_old = spearmanr(table["z"], table["bias_value"]).statistic
        rho_z = spearmanr(z_old, z_new).statistic
        delta = result.log_likelihood - original.log_likelihood
        print(f"    Spearman(z, MB/FC): original {rho_old:.4f}, con neutros {rho:.4f}")
        print(f"    Spearman(z original, z con neutros) = {rho_z:.4f}")
        print(f"    log-verosimilitud: con neutros - original = {delta:+.1f}"
              f"   (BIC {result.bic:.1f} vs {original.bic:.1f})")
        summary.append((year, rho_old, rho, rho_z, delta, outdir))
        print()

    print("Resumen:")
    for year, rho_old, rho, rho_z, delta, outdir in summary:
        print(f"  {year}: Spearman MB/FC {rho_old:.2f} -> {rho:.2f}   "
              f"Spearman(z, z') {rho_z:.2f}   Δloglik {delta:+.0f}   {outdir.relative_to(OUTPUT)}")


if __name__ == "__main__":
    main()
