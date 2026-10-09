"""Análisis de robustez del ajuste 2D (elecciones Argentina 2023).

Respalda el párrafo de robustez del paper con dos pruebas:

1. Inicialización: repite el ajuste desde ``--n-inits`` inicializaciones
   aleatorias independientes (un restart cada una) y mide cuánto difieren de
   la solución de referencia.
2. Submuestreo: reajusta sobre ``--n-subsamples`` submuestras aleatorias por
   cada fracción de menciones en ``--fractions`` (sb.thin, hipergeométrica
   multivariada) y mide qué se conserva:

   - geometría de candidatos: ángulos entre los vectores a_j, que son
     invariantes ante rotaciones y por lo tanto comparables entre ajustes;
   - orden de los b_j;
   - asignación de cada medio al candidato que favorece más que el medio
     promedio, argmax_j a_j . z_i, y entre qué candidatos ocurren los cambios;
   - si los ejes canónicos rotan: la distancia a la referencia antes y
     después de la mejor rotación ortogonal (Procrustes) debería ser similar.

Al final imprime las verificaciones que sostienen cada afirmación del
párrafo, con PASA/FALLA, y guarda las métricas por submuestra en
``robustness_2d.csv``.

Uso (desde cualquier directorio, con el virtualenv activado; tarda unos
minutos con los valores por defecto):

    python script/robustness_2d.py
    python script/robustness_2d.py --n-subsamples 50 --fractions 0.8 0.6
"""

import argparse
import collections
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes

import sentiment_bias as sb
from figure4 import DATA, LABELS, ROOT, SIGN_REFERENCE, TOL

FIT_KWARGS = dict(
    n_dimensions=2,
    sign_reference_outlet=SIGN_REFERENCE,
    sign_reference_positive=False,
    tol=TOL,
)


def angles(result: sb.BiasFit) -> dict[str, float]:
    """Ángulo en grados entre cada par de vectores a_j."""
    a = result.a
    unit = a.to_numpy() / np.linalg.norm(a.to_numpy(), axis=1, keepdims=True)
    cos = np.clip(unit @ unit.T, -1, 1)
    return {
        f"{LABELS[a.index[i]]}-{LABELS[a.index[j]]}": float(np.degrees(np.arccos(cos[i, j])))
        for i, j in itertools.combinations(range(len(a)), 2)
    }


def assignment(result: sb.BiasFit) -> np.ndarray:
    """Candidato que cada medio favorece más que el medio promedio."""
    return result.a.index.to_numpy()[(result.z.to_numpy() @ result.a.to_numpy().T).argmax(axis=1)]


def b_order(result: sb.BiasFit) -> tuple[str, ...]:
    """Candidatos ordenados de b más negativo a menos negativo."""
    return tuple(result.b.sort_values().index)


def check(label: str, ok: bool, detail: str) -> bool:
    print(f"  [{'PASA ' if ok else 'FALLA'}] {label}: {detail}")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outdir", type=Path, default=ROOT / "script" / "output")
    parser.add_argument("--restarts", type=int, default=10, help="restarts del ajuste de referencia")
    parser.add_argument("--n-inits", type=int, default=15, help="inicializaciones independientes a comparar")
    parser.add_argument("--n-subsamples", type=int, default=20, help="submuestras por fracción")
    parser.add_argument("--subsample-restarts", type=int, default=5, help="restarts en cada submuestra")
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.8, 0.6, 0.4])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    tensor = sb.read_json(DATA)
    print(f"{tensor.n_outlets} medios x {tensor.n_subjects} candidatos, {tensor.n_mentions} menciones")
    ref = sb.fit(tensor, n_restarts=args.restarts, seed=args.seed, **FIT_KWARGS)
    ref_z, ref_q = ref.z.to_numpy(), ref.log_odds().to_numpy()
    ref_angles, ref_order, ref_assign = angles(ref), b_order(ref), assignment(ref)
    print(f"Referencia: ángulos {', '.join(f'{k} {v:.1f}°' for k, v in ref_angles.items())}")
    print(f"            orden de b {' < '.join(LABELS[s] for s in ref_order)}")

    # --- 1. Inicialización -------------------------------------------------
    print(f"\n1. Inicialización: {args.n_inits} ajustes de un restart cada uno")
    inits = [sb.fit(tensor, n_restarts=1, seed=1000 + s, **FIT_KWARGS) for s in range(args.n_inits)]
    init_dz = max(np.abs(r.z.to_numpy() - ref_z).max() for r in inits)
    init_dq = max(np.abs(r.log_odds().to_numpy() - ref_q).max() for r in inits)
    init_dloss = max(r.loss for r in inits) - ref.loss
    print(f"   max|Δz| = {init_dz:.1e}   max|Δq| = {init_dq:.1e}   max Δloss = {init_dloss:.1e}")

    # --- 2. Submuestreo ----------------------------------------------------
    rows = []
    swaps: dict[float, collections.Counter] = {}
    for fraction in args.fractions:
        print(f"\n2. Submuestreo al {fraction:.0%}: {args.n_subsamples} submuestras")
        swaps[fraction] = collections.Counter()
        for s in range(args.n_subsamples):
            sub = sb.thin(tensor, fraction, seed=s)
            fit = sb.fit(sub, n_restarts=args.subsample_restarts, seed=s, **FIT_KWARGS)
            z = fit.z.to_numpy()
            assigned = assignment(fit)
            swaps[fraction].update(
                "-".join(sorted((LABELS[r], LABELS[c]))) for r, c in zip(ref_assign, assigned) if r != c
            )
            gram = np.linalg.svd(z, compute_uv=False) ** 2
            rows.append({
                "fraction": fraction,
                "subsample": s,
                **{f"angle {k}": v for k, v in angles(fit).items()},
                "b_order_preserved": b_order(fit) == ref_order,
                "assignment_agreement": float((assigned == ref_assign).mean()),
                "lambda_1": float(gram[0] / gram.sum()),
                "max_dz": float(np.abs(z - ref_z).max()),
                "max_dz_procrustes": float(np.abs(z @ orthogonal_procrustes(z, ref_z)[0] - ref_z).max()),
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
        print(f"   fracción de varianza eje 1 {df['lambda_1'].min():.2f}–{df['lambda_1'].max():.2f}")
        print(f"   max|Δz| sin/con Procrustes mediana {df['max_dz'].median():.3f} / {df['max_dz_procrustes'].median():.3f}")

    results = pd.DataFrame(rows)
    path = args.outdir / "robustness_2d.csv"
    results.to_csv(path, index=False)

    # --- Verificaciones del párrafo -----------------------------------------
    pair_bm = f"{LABELS['bullrich']}-{LABELS['milei']}"
    others = [c for c in results.columns if c.startswith("angle") and c != f"angle {pair_bm}"]
    closest = (results[f"angle {pair_bm}"] < results[others].min(axis=1)).all()
    all_swaps = sum(swaps.values(), collections.Counter())
    bm_share = all_swaps[pair_bm] / max(sum(all_swaps.values()), 1)
    rotation = (results["max_dz"] - results["max_dz_procrustes"]).median()

    print("\nVerificaciones:")
    ok = [
        check("todas las inicializaciones convergen a la misma solución", init_dq < 1e-4,
              f"max|Δq| = {init_dq:.1e} (umbral 1e-4)"),
        check("Bullrich y Milei son el par más cercano en toda submuestra", bool(closest),
              f"{(results[f'angle {pair_bm}'] < results[others].min(axis=1)).mean():.0%} de las submuestras"),
        check("el orden de b se preserva en toda submuestra", bool(results["b_order_preserved"].all()),
              f"{results['b_order_preserved'].mean():.0%} de las submuestras"),
        check("la mayoría de los cambios de asignación son entre Bullrich y Milei", bm_share > 0.5,
              f"{bm_share:.0%} de los cambios"),
        check("los ejes canónicos no rotan entre submuestras", rotation < 0.02,
              f"mediana de max|Δz| sin − con Procrustes = {rotation:.3f} (umbral 0.02)"),
    ]
    print(f"\n{sum(ok)}/{len(ok)} verificaciones pasan. Métricas por submuestra en {path}")


if __name__ == "__main__":
    main()
