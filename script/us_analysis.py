"""EE.UU. 2016, 2020 y 2024 con el modelo definitivo del paper.

Modelo (1D), con ``sb.fit_neutral(..., outlet_tone=True)``:

    signo        q_ij   = a_j z_i + b_j + v_i     P(+ | evaluativa) = expit(2 q_ij)
    evaluativo   eta_ij = eta0 + u_i + t_j         P(evaluativa)     = expit(eta_ij)

    z_i  posición ideológica del medio       a_j  posición del candidato
    v_i  tono del medio (igual con todos)    b_j  contexto del candidato
    u_i  propensión evaluativa del medio     t_j  carga evaluativa del candidato

Convenciones (verificadas): sum(z) = 0, sum(z^2) = 1, Breitbart con z > 0,
sum(a) = 0, sum(v) = 0, sum(u) = 0, sum(t) = 0. Con ellas b_j = <q_ij>_i,
v_i = <q_ij - b_j>_j y a_j z_i = q_ij - b_j - v_i. Se verifica además que
los republicanos tengan a > 0 y los demócratas a < 0.

Por año, en ``script/output/us/<año>/``:

    Figure2.pdf           z (arriba), a y b (abajo), más sus paneles sueltos
    Figure2_tone.pdf      v de cada medio
    Figure2_neutral.pdf   u de cada medio y t de cada candidato, en una fila
    Figure3.pdf           z contra el sesgo MB/FC, con la Spearman
    Figure_u_factual.pdf  u contra la confiabilidad MB/FC, con la Spearman
    medios.csv            z, v, u por medio, con menciones y etiquetas MB/FC
    candidatos.csv        a, b, t por candidato
    resumen.csv           eta0, log-verosimilitudes, robustez y validación

y ``script/output/us/parametros.md`` con todos los parámetros de los años
corridos. Reporta también:

    - robustez ante la inicialización: ``--n-inits`` ajustes de un restart,
      máxima diferencia en z y q con el ajuste de referencia;
    - justificación del tono: cociente de verosimilitud del bloque de signo
      contra el mismo modelo sin v_i (Δp = m - 2).

Uso (desde cualquier directorio, con el virtualenv activado):

    python script/us_analysis.py                 # los tres años
    python script/us_analysis.py --years 2024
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
    DATA_DIR,
    DEMOCRATS,
    MARKERS,
    OUTPUT,
    REPUBLICANS,
    SIGN_REFERENCE,
    TOL,
    YEARS,
    bar_panel,
    load,
    plot_mbfc,
    plot_parameters,
)

OUTDIR = OUTPUT / "us"


def fit(tensor: sb.MentionTensor, restarts: int, seed: int, outlet_tone: bool = True) -> sb.NeutralFit:
    """El modelo del paper: 1D, neutros, tono por medio, Breitbart con z > 0."""
    return sb.fit_neutral(
        tensor, n_dimensions=1, n_restarts=restarts, sign_reference_outlet=SIGN_REFERENCE,
        tol=TOL, seed=seed, outlet_tone=outlet_tone,
    )


def check_conventions(result: sb.NeutralFit) -> None:
    """Falla con AssertionError si el ajuste no respeta las convenciones del paper."""
    z, a, b, v = result.z["dim_1"], result.a["dim_1"], result.b, result.c
    q = result.log_odds()
    assert np.isclose(z.sum(), 0, atol=1e-10), f"sum(z) = {z.sum():.3e}"
    assert np.isclose((z**2).sum(), 1, atol=1e-10), f"sum(z^2) = {(z**2).sum():.10f}"
    assert np.isclose(a.sum(), 0, atol=1e-10), f"sum(a) = {a.sum():.3e}"
    assert np.isclose(v.sum(), 0, atol=1e-10), f"sum(v) = {v.sum():.3e}"
    assert np.isclose(result.u.sum(), 0, atol=1e-10), f"sum(u) = {result.u.sum():.3e}"
    assert np.isclose(result.t.sum(), 0, atol=1e-10), f"sum(t) = {result.t.sum():.3e}"
    assert np.allclose(b, q.mean(axis=0), atol=1e-10), "b_j != <q_ij>_i"
    assert np.allclose(v, (q - b).mean(axis=1), atol=1e-10), "v_i != <q_ij - b_j>_j"
    assert np.allclose(q.sub(b, axis=1).sub(v, axis=0), np.outer(z, a), atol=1e-10), "q - b - v != z a"
    assert z[SIGN_REFERENCE] > 0, f"z[{SIGN_REFERENCE}] = {z[SIGN_REFERENCE]:+.4f}"
    republicans, democrats = a[a.index.isin(REPUBLICANS)], a[a.index.isin(DEMOCRATS)]
    unknown = set(a.index) - REPUBLICANS - DEMOCRATS
    assert not unknown, f"Candidatos sin partido asignado: {unknown}"
    assert (republicans > 0).all() and (democrats < 0).all(), f"a = {a.to_dict()}"
    print("  Convenciones verificadas: sum(z) = sum(a) = sum(v) = sum(u) = sum(t) = 0, sum(z^2) = 1,"
          f" z[{SIGN_REFERENCE}] > 0, a(R) > 0 > a(D)")


def initialization_check(tensor, reference: sb.NeutralFit, n_inits: int) -> tuple[float, float]:
    """Máxima diferencia en z y q entre ``n_inits`` ajustes de un restart y la referencia."""
    fits = [fit(tensor, restarts=1, seed=1000 + s) for s in range(n_inits)]
    dz = max(np.abs(f.z.to_numpy() - reference.z.to_numpy()).max() for f in fits)
    dq = max(np.abs(f.log_odds().to_numpy() - reference.log_odds().to_numpy()).max() for f in fits)
    return float(dz), float(dq)


def plot_tone(result: sb.NeutralFit, path: Path) -> None:
    v = result.c.sort_values()
    vmax = np.abs(v).max()
    bar_panel(v.to_numpy(), v.index, plt.cm.RdYlGn(plt.Normalize(-vmax, vmax)(v.to_numpy())),
              "v", (8, 3.5), 10, 24, path)


def plot_neutral(result: sb.NeutralFit, path: Path) -> None:
    """u de cada medio (izquierda) y t de cada candidato (derecha), en una fila."""
    u, t = result.u.sort_values(), result.t.sort_values()
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(7, 2.8), dpi=300, gridspec_kw={"width_ratios": [len(u), 3 * len(t)]},
    )
    for ax, values, label, size in [(left, u, "u", 7), (right, t, "t", 8)]:
        vmax = np.abs(values).max()
        ax.bar(range(len(values)), values.to_numpy(), linewidth=0.75, edgecolor="k",
               color=plt.cm.PuOr(plt.Normalize(-vmax, vmax)(values.to_numpy())))
        ax.set_xticks(range(len(values)), values.index, rotation=90, size=size)
        ax.set_xlim(-0.6, len(values) - 0.4)
        ax.axhline(0.0, color="grey", linewidth=0.75, alpha=0.75)
        ax.set_ylabel(label, size=16, rotation=0, labelpad=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(True, alpha=0.15)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_factual(result: sb.NeutralFit, raw: pd.DataFrame, path: Path) -> tuple[float, int]:
    """u contra la confiabilidad MB/FC (0 = muy confiable, 10 = nada). Devuelve Spearman y n."""
    table = raw[["media_bias", "factual_value"]].join(result.u, how="inner").dropna(subset=["factual_value"])
    rho = spearmanr(table["u"], table["factual_value"]).statistic
    fig, ax = plt.subplots(figsize=(5, 3), dpi=300)
    for label, group in table.groupby("media_bias"):
        ax.scatter(group["u"], group["factual_value"], marker=MARKERS[label], color=COLORS[label], s=75, alpha=0.65)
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
    fig.savefig(path)
    plt.close(fig)
    return float(rho), len(table)


def outlet_table(result: sb.NeutralFit, tensor: sb.MentionTensor, raw: pd.DataFrame) -> pd.DataFrame:
    counts = tensor.counts
    table = pd.DataFrame({
        "z": result.z["dim_1"],
        "v": result.c,
        "u": result.u,
        "menciones": counts.sum(axis=(1, 2)),
        "fraccion_neutras": counts[..., 1].sum(axis=1) / counts.sum(axis=(1, 2)),
    }, index=result.z.index)
    labels = raw[["media_bias", "bias_value", "factual_reporting", "factual_value"]]
    return table.join(labels).sort_values("z")


def subject_table(result: sb.NeutralFit, tensor: sb.MentionTensor) -> pd.DataFrame:
    counts = tensor.counts
    return pd.DataFrame({
        "a": result.a["dim_1"],
        "b": result.b,
        "t": result.t,
        "menciones": counts.sum(axis=(0, 2)),
        "fraccion_neutras": counts[..., 1].sum(axis=0) / counts.sum(axis=(0, 2)),
    }, index=result.a.index).sort_values("a")


def markdown_table(df: pd.DataFrame) -> str:
    """Tabla markdown sin depender de tabulate; floats con tres decimales."""
    def cell(x) -> str:
        if isinstance(x, (float, np.floating)):
            return "" if np.isnan(x) else f"{x:.3f}"
        return str(x)
    header = [df.index.name or ""] + list(df.columns)
    rows = [[str(i)] + [cell(x) for x in row] for i, row in zip(df.index, df.itertuples(index=False))]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def markdown(year: int, summary: dict, outlets: pd.DataFrame, subjects: pd.DataFrame) -> str:
    fmt = markdown_table
    return (
        f"## {year}\n\n"
        f"{summary['medios']} medios x {summary['candidatos']} candidatos, {summary['menciones']} menciones"
        f" ({summary['fraccion_neutras']:.1%} neutras). eta0 = {summary['eta0']:.3f}.\n\n"
        f"### Candidatos\n\n{fmt(subjects)}\n\n"
        f"### Medios (ordenados por z)\n\n"
        f"{fmt(outlets[['z', 'v', 'u', 'menciones', 'fraccion_neutras', 'media_bias', 'bias_value', 'factual_value']])}\n\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", type=int, nargs="+", default=list(YEARS), choices=YEARS)
    parser.add_argument("--restarts", type=int, default=10)
    parser.add_argument("--n-inits", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    sections, summaries = [], []
    for year in args.years:
        outdir = OUTDIR / str(year)
        outdir.mkdir(parents=True, exist_ok=True)
        tensor, mbfc = load(year)
        raw = pd.read_csv(DATA_DIR / f"data{year}.csv").set_index("page_name")
        counts = tensor.counts
        print(f"{year}: {tensor.n_outlets} medios x {tensor.n_subjects} candidatos, {tensor.n_mentions} menciones,"
              f" {counts[..., 1].sum() / counts.sum():.1%} neutras")

        result = fit(tensor, args.restarts, args.seed)
        print(f"  Rango de pérdidas entre restarts (bloque de signo): {np.ptp(result.losses):.1e}")
        check_conventions(result)
        dz, dq = initialization_check(tensor, result, args.n_inits)
        print(f"  {args.n_inits} inicializaciones: max|Δz| = {dz:.1e}, max|Δq| = {dq:.1e}")

        plain = fit(tensor, args.restarts, args.seed, outlet_tone=False)
        lr = 2 * (result.log_likelihood_sign - plain.log_likelihood_sign)
        dp = tensor.n_outlets - 2
        print(f"  Tono: 2Δlog-verosimilitud = {lr:.1f}, Δp = {dp}, p = {chi2.sf(lr, dp):.1e}")

        plot_parameters(result, outdir, "Figure2")
        plot_tone(result, outdir / "Figure2_tone.pdf")
        plot_neutral(result, outdir / "Figure2_neutral.pdf")
        rho_bias = plot_mbfc(result, mbfc, outdir, "Figure3")
        rho_factual, n_factual = plot_factual(result, raw, outdir / "Figure_u_factual.pdf")
        print(f"  Spearman(u, confiabilidad MB/FC) = {rho_factual:.4f} ({n_factual} medios)")

        outlets = outlet_table(result, tensor, raw)
        subjects = subject_table(result, tensor)
        outlets.to_csv(outdir / "medios.csv")
        subjects.to_csv(outdir / "candidatos.csv")
        summary = {
            "año": year,
            "medios": tensor.n_outlets,
            "candidatos": tensor.n_subjects,
            "menciones": tensor.n_mentions,
            "fraccion_neutras": counts[..., 1].sum() / counts.sum(),
            "eta0": result.eta0,
            "log_likelihood": result.log_likelihood,
            "log_likelihood_signo": result.log_likelihood_sign,
            "log_likelihood_evaluativo": result.log_likelihood_evaluative,
            "inits_max_dz": dz,
            "inits_max_dq": dq,
            "tono_2dlogl": lr,
            "tono_dp": dp,
            "tono_p": chi2.sf(lr, dp),
            "spearman_z_mbfc": rho_bias,
            "spearman_u_factual": rho_factual,
            "spearman_z_v": spearmanr(result.z["dim_1"], result.c).statistic,
            "spearman_z_u": spearmanr(result.z["dim_1"], result.u).statistic,
            "spearman_v_u": spearmanr(result.c, result.u).statistic,
        }
        pd.Series(summary).to_csv(outdir / "resumen.csv", header=False)
        summaries.append(summary)
        sections.append(markdown(year, summary, outlets, subjects))
        print()

    path = OUTDIR / "parametros.md"
    path.write_text(
        "# Parámetros inferidos, EE.UU.\n\n"
        "Modelo: q_ij = a_j z_i + b_j + v_i (signo) y eta_ij = eta0 + u_i + t_j (evaluativo), 1D.\n"
        "Convenciones: sum(z) = sum(a) = sum(v) = sum(u) = sum(t) = 0, sum(z^2) = 1, Breitbart con z > 0.\n\n"
        + "".join(sections)
    )
    print("Resumen:")
    print(pd.DataFrame(summaries).set_index("año").T.to_string(float_format=lambda x: f"{x:.4g}"))
    print(f"\nTablas y figuras en {OUTDIR}; todos los parámetros en {path}")


if __name__ == "__main__":
    main()
