"""Argentina 2023 (primera vuelta): ¿cuántas dimensiones sostienen los datos?

Compara cuatro variantes del bloque de signo sobre
``data/DataArg/data_modelo_generales_2d.json`` (el bloque evaluativo es el
mismo en todas, así que no entra en la comparación):

    1D            q_ij = a_j z_i + b_j
    1D + tono     q_ij = a_j z_i + b_j + v_i
    2D            q_ij = a_j . z_i + b_j
    2D + tono     q_ij = a_j . z_i + b_j + v_i    (el modelo del paper; saturado, k = d + 1)

con dos criterios:

    - log-verosimilitud sin penalizar y AIC, contando parámetros libres
      (descontado el gauge): 1D m+2k-2, 1D+tono 2m+2k-4, 2D 2m+3k-6,
      2D+tono 3m+3k-9 = mk;
    - validación cruzada por thinning binomial: cada conteo se parte al azar
      en dos mitades, se ajusta con una y se evalúa la log-verosimilitud del
      bloque de signo en la otra, en nats por mención evaluativa; se repite
      ``--cv-splits`` veces y se reporta la diferencia con el modelo del
      paper, con su error estándar.

Guarda ``script/output/arg/generales/2d/dimensions.csv`` (tabla de comparación) y
``dimensions_cv.csv`` (cada partición).

Uso (desde cualquier directorio, con el virtualenv activado; tarda unos
minutos):

    python script/arg_dimensions.py
    python script/arg_dimensions.py --cv-splits 20
"""

import argparse

import numpy as np
import pandas as pd

import sentiment_bias as sb
from arg_analysis import DATA, SIGN_REFERENCE, TOL, case_dir

OUTDIR = case_dir("generales", 2)

VARIANTS = {  # nombre: (D, tono)
    "1D": (1, False),
    "1D + tono": (1, True),
    "2D": (2, False),
    "2D + tono": (2, True),
}
PAPER = "2D + tono"


def free_parameters(m: int, k: int, d: int, tone: bool) -> int:
    """Parámetros del bloque de signo descontando el gauge."""
    raw = (m + k) * d + k + (m if tone else 0)
    gauge = d * d + d + ((d + 1) if tone else 0)
    return min(raw - gauge, m * k)


def fit(tensor: sb.MentionTensor, d: int, tone: bool, restarts: int, seed: int) -> sb.NeutralFit:
    return sb.fit_neutral(
        tensor, n_dimensions=d, n_restarts=restarts, sign_reference_outlet=SIGN_REFERENCE,
        sign_reference_positive=False, tol=TOL, seed=seed, outlet_tone=tone,
    )


def sign_log_likelihood(q: np.ndarray, counts: np.ndarray) -> float:
    s = counts[..., 2] - counts[..., 0]
    n_eval = counts[..., 2] + counts[..., 0]
    return float(np.sum(q * s - n_eval * np.logaddexp(q, -q)))


def cross_validation(tensor: sb.MentionTensor, splits: int, restarts: int) -> pd.DataFrame:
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--restarts", type=int, default=10)
    parser.add_argument("--cv-splits", type=int, default=10)
    parser.add_argument("--cv-restarts", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    OUTDIR.mkdir(parents=True, exist_ok=True)

    tensor = sb.read_json(DATA)
    m, k = tensor.n_outlets, tensor.n_subjects
    print(f"{m} medios x {k} candidatos, {tensor.n_mentions} menciones,"
          f" {int(tensor.counts[..., [0, 2]].sum())} evaluativas")

    table = []
    for name, (d, tone) in VARIANTS.items():
        result = fit(tensor, d, tone, args.restarts, args.seed)
        p = free_parameters(m, k, d, tone)
        ll = result.log_likelihood_sign
        table.append({"variant": name, "free_parameters": p, "log_likelihood": ll,
                      "AIC": -2 * ll + 2 * p, "restart_loss_range": float(np.ptp(result.losses))})
    table = pd.DataFrame(table).set_index("variant")
    print("\nAjuste completo:")
    print(table.round(2).to_string())

    print(f"\nValidación cruzada ({args.cv_splits} particiones por thinning binomial):")
    cv = cross_validation(tensor, args.cv_splits, args.cv_restarts)
    wide = cv.pivot(index="split", columns="variant", values="nats_per_mention")
    for name in VARIANTS:
        delta = wide[name] - wide[PAPER]
        se = delta.std(ddof=1) / np.sqrt(len(delta))
        table.loc[name, "cv_nats_per_mention"] = wide[name].mean()
        table.loc[name, f"cv_vs_{PAPER}"] = delta.mean()
        table.loc[name, "cv_se"] = se
        print(f"  {name:<10} {wide[name].mean():.5f} nats/mención   vs {PAPER}: {delta.mean():+.5f} ± {se:.5f}")
    table.to_csv(OUTDIR / "dimensions.csv")
    cv.to_csv(OUTDIR / "dimensions_cv.csv", index=False)
    print(f"\nTablas en {OUTDIR}")


if __name__ == "__main__":
    main()
