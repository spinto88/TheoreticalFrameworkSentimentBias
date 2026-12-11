"""Robustez del ajuste 2D de Argentina 2023 con el modelo definitivo del paper.

Usa el mismo ajuste que ``arg_analysis.py`` (2D, con tono por medio) y mide:

1. Inicialización: ``--n-inits`` ajustes de un restart cada uno, comparados
   con la referencia (q_ij y z_i).
2. Submuestreo: ``--n-subsamples`` submuestras por cada fracción en
   ``--fractions`` (sb.thin, hipergeométrica multivariada), midiendo
   - orden de los b_j;
   - asignación de cada medio al candidato que favorece más que el medio
     promedio, más allá de su tono, argmax_j z_i . a_j, y entre qué
     candidatos cambia;
   - bloque evaluativo: Spearman de u con la referencia y orden de los t_j.

No se miden los ángulos entre los a_j: con tono, sum(a) = 0 fuerza la
geometría de los tres candidatos.

Al final imprime cada afirmación con PASA/FALLA y guarda las métricas por
submuestra en ``script/output/arg/generales/2d/robustness.csv``.

Uso (desde cualquier directorio, con el virtualenv activado; tarda unos
minutos):

    python script/arg_robustness.py
"""

import argparse
import collections

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import sentiment_bias as sb
from arg_analysis import DATA, LABELS, affinity, case_dir, fit

OUTDIR = case_dir("generales", 2)


def assignment(result: sb.NeutralFit) -> np.ndarray:
    """Candidato que cada medio favorece más que el medio promedio, más allá de su tono."""
    return affinity(result).idxmax(axis=1).to_numpy()


def order(values: pd.Series) -> tuple[str, ...]:
    return tuple(values.sort_values().index)


def check(label: str, ok: bool, detail: str) -> bool:
    print(f"  [{'PASA ' if ok else 'FALLA'}] {label}: {detail}")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--restarts", type=int, default=10, help="restarts del ajuste de referencia")
    parser.add_argument("--n-inits", type=int, default=15)
    parser.add_argument("--n-subsamples", type=int, default=20)
    parser.add_argument("--subsample-restarts", type=int, default=5)
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.8, 0.6, 0.4])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    OUTDIR.mkdir(parents=True, exist_ok=True)

    tensor = sb.read_json(DATA)
    print(f"{tensor.n_outlets} medios x {tensor.n_subjects} candidatos, {tensor.n_mentions} menciones")
    ref = fit(tensor, args.restarts, args.seed)
    ref_z, ref_q = ref.z.to_numpy(), ref.log_odds().to_numpy()
    ref_b, ref_t, ref_assign = order(ref.b), order(ref.t), assignment(ref)
    print(f"Referencia: orden de b {' < '.join(LABELS[s] for s in ref_b)}")
    print(f"            orden de t {' < '.join(LABELS[s] for s in ref_t)}")
    print(f"            medios por candidato { {LABELS[s]: int((ref_assign == s).sum()) for s in ref.a.index} }")

    print(f"\n1. Inicialización: {args.n_inits} ajustes de un restart cada uno")
    inits = [fit(tensor, 1, 1000 + s) for s in range(args.n_inits)]
    init_dz = max(np.abs(r.z.to_numpy() - ref_z).max() for r in inits)
    init_dq = max(np.abs(r.log_odds().to_numpy() - ref_q).max() for r in inits)
    print(f"   max|Δz| = {init_dz:.1e}   max|Δq| = {init_dq:.1e}")

    rows = []
    swaps: dict[float, collections.Counter] = {}
    for fraction in args.fractions:
        print(f"\n2. Submuestreo al {fraction:.0%}: {args.n_subsamples} submuestras")
        swaps[fraction] = collections.Counter()
        for s in range(args.n_subsamples):
            sub = fit(sb.thin(tensor, fraction, seed=s), args.subsample_restarts, s)
            assigned = assignment(sub)
            swaps[fraction].update(
                "-".join(sorted((LABELS[r], LABELS[c]))) for r, c in zip(ref_assign, assigned) if r != c
            )
            rows.append({
                "fraction": fraction,
                "subsample": s,
                "b_order_preserved": order(sub.b) == ref_b,
                "assignment_agreement": float((assigned == ref_assign).mean()),
                "u_spearman": float(spearmanr(sub.u, ref.u).statistic),
                "t_order_preserved": order(sub.t) == ref_t,
            })
        df = pd.DataFrame([r for r in rows if r["fraction"] == fraction])
        print(f"   orden de b preservado      {df['b_order_preserved'].mean():.0%} de las submuestras")
        print(f"   asignación coincidente     media {df['assignment_agreement'].mean():.0%}"
              f"  rango {df['assignment_agreement'].min():.0%}–{df['assignment_agreement'].max():.0%}")
        total = sum(swaps[fraction].values())
        detail = ", ".join(f"{k} {v / total:.0%}" for k, v in swaps[fraction].most_common()) if total else "sin cambios"
        print(f"   cambios de asignación      {detail}")
        print(f"   Spearman de u con la ref.  mediana {df['u_spearman'].median():.3f}  mínimo {df['u_spearman'].min():.3f}")
        print(f"   orden de t preservado      {df['t_order_preserved'].mean():.0%} de las submuestras")

    results = pd.DataFrame(rows)
    path = OUTDIR / "robustness.csv"
    results.to_csv(path, index=False)

    pair_bm = f"{LABELS['bullrich']}-{LABELS['milei']}"
    all_swaps = sum(swaps.values(), collections.Counter())
    bm_share = all_swaps[pair_bm] / max(sum(all_swaps.values()), 1)
    print("\nVerificaciones:")
    ok = [
        check("todas las inicializaciones convergen a la misma solución", init_dq < 1e-4,
              f"max|Δq| = {init_dq:.1e} (umbral 1e-4)"),
        check("el orden de b se preserva en casi toda submuestra", results["b_order_preserved"].mean() >= 0.95,
              f"{results['b_order_preserved'].mean():.0%} de las submuestras"),
        check("el par con más cambios de asignación es Bullrich-Milei",
              bool(all_swaps) and all_swaps.most_common(1)[0][0] == pair_bm, f"{bm_share:.0%} de los cambios"),
        check("el orden de t se preserva en toda submuestra", bool(results["t_order_preserved"].all()),
              f"{results['t_order_preserved'].mean():.0%} de las submuestras"),
        check("el ranking de u es estable (Spearman > 0.9 en toda submuestra)",
              bool((results["u_spearman"] > 0.9).all()), f"mínimo {results['u_spearman'].min():.3f}"),
    ]
    print(f"\n{sum(ok)}/{len(ok)} verificaciones pasan. Métricas por submuestra en {path}")


if __name__ == "__main__":
    main()
