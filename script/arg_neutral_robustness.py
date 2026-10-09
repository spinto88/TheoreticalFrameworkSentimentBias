"""Robustez del ajuste 2D de Argentina 2023 con el modelo con neutros.

Repite con ``sb.fit_neutral`` las pruebas de robustness_2d.py, que sostienen
el párrafo de robustez del paper, y agrega las del bloque evaluativo:

1. Inicialización: ``--n-inits`` ajustes de un restart cada uno, comparados
   con la referencia (q_ij y z_i).
2. Submuestreo: ``--n-subsamples`` submuestras por cada fracción en
   ``--fractions`` (sb.thin), midiendo
   - ángulos entre los vectores a_j y orden de los b_j;
   - asignación de cada medio al candidato que favorece más que el medio
     promedio, argmax_j z_i . a_j, y entre qué candidatos cambia;
   - bloque evaluativo: Spearman de u con la referencia y orden de los t_j.

Con ``--tono`` usa el modelo con tono por medio v_i (saturado: k = d + 1).
Entonces sum(a) = 0 fuerza la geometría de los candidatos, así que los
ángulos entre los a_j se reportan pero no se verifican; la asignación usa
q_ij - <q_.j> - v_i.

Al final imprime cada afirmación con PASA/FALLA y guarda las métricas por
submuestra en ``script/output/neutral/arg2023[_tone]/robustness.csv``.

Uso (desde cualquier directorio, con el virtualenv activado; tarda unos
minutos):

    python script/arg_neutral_robustness.py
"""

import argparse
import collections
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import sentiment_bias as sb
from figure4 import DATA, LABELS, SIGN_REFERENCE, TOL
from robustness_2d import angles, assignment, b_order, check
from us_common import OUTPUT

FIT_KWARGS = dict(
    n_dimensions=2,
    sign_reference_outlet=SIGN_REFERENCE,
    sign_reference_positive=False,
    tol=TOL,
)


def t_order(result: sb.NeutralFit) -> tuple[str, ...]:
    """Candidatos ordenados de t menor a mayor."""
    return tuple(result.t.sort_values().index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outdir", type=Path, default=None)
    parser.add_argument("--tono", action="store_true", help="incluir el tono por medio v_i")
    parser.add_argument("--restarts", type=int, default=10, help="restarts del ajuste de referencia")
    parser.add_argument("--n-inits", type=int, default=15)
    parser.add_argument("--n-subsamples", type=int, default=20)
    parser.add_argument("--subsample-restarts", type=int, default=5)
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.8, 0.6, 0.4])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.outdir is None:
        args.outdir = OUTPUT / "neutral" / ("arg2023_tone" if args.tono else "arg2023")
    args.outdir.mkdir(parents=True, exist_ok=True)
    FIT_KWARGS["outlet_tone"] = args.tono

    tensor = sb.read_json(DATA)
    print(f"{tensor.n_outlets} medios x {tensor.n_subjects} candidatos, {tensor.n_mentions} menciones")
    ref = sb.fit_neutral(tensor, n_restarts=args.restarts, seed=args.seed, **FIT_KWARGS)
    ref_z, ref_q = ref.z.to_numpy(), ref.log_odds().to_numpy()
    ref_angles, ref_order, ref_assign = angles(ref), b_order(ref), assignment(ref)
    ref_t_order = t_order(ref)
    print(f"Referencia: ángulos {', '.join(f'{k} {v:.1f}°' for k, v in ref_angles.items())}")
    print(f"            orden de b {' < '.join(LABELS[s] for s in ref_order)}")
    print(f"            orden de t {' < '.join(LABELS[s] for s in ref_t_order)}")
    print(f"            medios por candidato "
          f"{ {LABELS[s]: int((ref_assign == s).sum()) for s in ref.a.index} }")

    print(f"\n1. Inicialización: {args.n_inits} ajustes de un restart cada uno")
    inits = [sb.fit_neutral(tensor, n_restarts=1, seed=1000 + s, **FIT_KWARGS) for s in range(args.n_inits)]
    init_dz = max(np.abs(r.z.to_numpy() - ref_z).max() for r in inits)
    init_dq = max(np.abs(r.log_odds().to_numpy() - ref_q).max() for r in inits)
    print(f"   max|Δz| = {init_dz:.1e}   max|Δq| = {init_dq:.1e}")

    rows = []
    swaps: dict[float, collections.Counter] = {}
    for fraction in args.fractions:
        print(f"\n2. Submuestreo al {fraction:.0%}: {args.n_subsamples} submuestras")
        swaps[fraction] = collections.Counter()
        for s in range(args.n_subsamples):
            sub = sb.thin(tensor, fraction, seed=s)
            fit = sb.fit_neutral(sub, n_restarts=args.subsample_restarts, seed=s, **FIT_KWARGS)
            assigned = assignment(fit)
            swaps[fraction].update(
                "-".join(sorted((LABELS[r], LABELS[c]))) for r, c in zip(ref_assign, assigned) if r != c
            )
            rows.append({
                "fraction": fraction,
                "subsample": s,
                **{f"angle {k}": v for k, v in angles(fit).items()},
                "b_order_preserved": b_order(fit) == ref_order,
                "assignment_agreement": float((assigned == ref_assign).mean()),
                "u_spearman": float(spearmanr(fit.u, ref.u).statistic),
                "t_order_preserved": t_order(fit) == ref_t_order,
            })
        df = pd.DataFrame([r for r in rows if r["fraction"] == fraction])
        for col in [c for c in df.columns if c.startswith("angle")]:
            print(f"   {col:<26} mediana {df[col].median():6.1f}°  rango {df[col].min():6.1f}°–{df[col].max():.1f}°"
                  f"  (ref {ref_angles[col.removeprefix('angle ')]:.1f}°)")
        print(f"   orden de b preservado      {df['b_order_preserved'].mean():.0%} de las submuestras")
        print(f"   asignación coincidente     media {df['assignment_agreement'].mean():.0%}"
              f"  rango {df['assignment_agreement'].min():.0%}–{df['assignment_agreement'].max():.0%}")
        total = sum(swaps[fraction].values())
        detail = ", ".join(f"{k} {v / total:.0%}" for k, v in swaps[fraction].most_common()) if total else "sin cambios"
        print(f"   cambios de asignación      {detail}")
        print(f"   Spearman de u con la ref.  mediana {df['u_spearman'].median():.3f}  mínimo {df['u_spearman'].min():.3f}")
        print(f"   orden de t preservado      {df['t_order_preserved'].mean():.0%} de las submuestras")

    results = pd.DataFrame(rows)
    path = args.outdir / "robustness.csv"
    results.to_csv(path, index=False)

    pair_bm = f"{LABELS['bullrich']}-{LABELS['milei']}"
    others = [c for c in results.columns if c.startswith("angle") and c != f"angle {pair_bm}"]
    closest = results[f"angle {pair_bm}"] < results[others].min(axis=1)
    all_swaps = sum(swaps.values(), collections.Counter())
    bm_share = all_swaps[pair_bm] / max(sum(all_swaps.values()), 1)

    print("\nVerificaciones:")
    ok = [
        check("todas las inicializaciones convergen a la misma solución", init_dq < 1e-4,
              f"max|Δq| = {init_dq:.1e} (umbral 1e-4)"),
    ]
    if not args.tono:
        ok.append(check("Bullrich y Milei son el par más cercano en toda submuestra", bool(closest.all()),
                        f"{closest.mean():.0%} de las submuestras"))
    ok += [
        check("el orden de b se preserva en toda submuestra", bool(results["b_order_preserved"].all()),
              f"{results['b_order_preserved'].mean():.0%} de las submuestras"),
        check("la mayoría de los cambios de asignación son entre Bullrich y Milei", bm_share > 0.5,
              f"{bm_share:.0%} de los cambios"),
        check("el orden de t se preserva en toda submuestra", bool(results["t_order_preserved"].all()),
              f"{results['t_order_preserved'].mean():.0%} de las submuestras"),
        check("el ranking de u es estable (Spearman > 0.9 en toda submuestra)",
              bool((results["u_spearman"] > 0.9).all()),
              f"mínimo {results['u_spearman'].min():.3f}"),
    ]
    print(f"\n{sum(ok)}/{len(ok)} verificaciones pasan. Métricas por submuestra en {path}")


if __name__ == "__main__":
    main()
