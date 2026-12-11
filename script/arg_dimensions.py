"""Argentina 2023 (general election): how many dimensions do the data support?

Compares four variants of the sign block on ``data/DataArg/general.json``
(the evaluative block is the same in all of them, so it does not enter the
comparison):

    1D            q_ij = a_j z_i + b_j
    1D + tone     q_ij = a_j z_i + b_j + v_i
    2D            q_ij = a_j . z_i + b_j
    2D + tone     q_ij = a_j . z_i + b_j + v_i    (the model of the paper; saturated, k = d + 1)

with two criteria:

    - unpenalised log-likelihood and AIC, counting free parameters (net of
      the gauge): 1D m+2k-2, 1D+tone 2m+2k-4, 2D 2m+3k-6,
      2D+tone 3m+3k-9 = mk;
    - cross-validation by binomial thinning: each count is split at random
      into two halves, the model is fitted on one and the sign-block
      log-likelihood is evaluated on the other, in nats per evaluative
      mention; this is repeated ``--cv-splits`` times and the difference
      with the model of the paper is reported, with its standard error.

Writes ``script/output/arg/general/2d/dimensions.csv`` (comparison table) and
``dimensions_cv.csv`` (every split).

Usage (from any directory, with the virtual environment activated; takes a
few minutes):

    python script/arg_dimensions.py
    python script/arg_dimensions.py --cv-splits 20
"""

import argparse

import numpy as np
import pandas as pd

import sentiment_bias as sb
from arg_analysis import DATA, SIGN_REFERENCE, TOL, case_dir

OUTDIR = case_dir("general", 2)

VARIANTS = {  # name: (D, tone)
    "1D": (1, False),
    "1D + tone": (1, True),
    "2D": (2, False),
    "2D + tone": (2, True),
}
PAPER = "2D + tone"


def free_parameters(m: int, k: int, d: int, tone: bool) -> int:
    """Parameters of the sign block, net of the gauge."""
    raw = (m + k) * d + k + (m if tone else 0)
    gauge = d * d + d + ((d + 1) if tone else 0)
    return min(raw - gauge, m * k)


def fit(tensor: sb.MentionTensor, d: int, tone: bool, restarts: int, seed: int) -> sb.BiasFit:
    return sb.fit(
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
        print(f"  split {split + 1}/{splits}")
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
    print(f"{m} outlets x {k} candidates, {tensor.n_mentions} mentions,"
          f" {int(tensor.counts[..., [0, 2]].sum())} evaluative")

    table = []
    for name, (d, tone) in VARIANTS.items():
        result = fit(tensor, d, tone, args.restarts, args.seed)
        p = free_parameters(m, k, d, tone)
        ll = result.log_likelihood_sign
        table.append({"variant": name, "free_parameters": p, "log_likelihood": ll,
                      "AIC": -2 * ll + 2 * p, "restart_loss_range": float(np.ptp(result.losses))})
    table = pd.DataFrame(table).set_index("variant")
    print("\nFull fit:")
    print(table.round(2).to_string())

    print(f"\nCross-validation ({args.cv_splits} splits by binomial thinning):")
    cv = cross_validation(tensor, args.cv_splits, args.cv_restarts)
    wide = cv.pivot(index="split", columns="variant", values="nats_per_mention")
    for name in VARIANTS:
        delta = wide[name] - wide[PAPER]
        se = delta.std(ddof=1) / np.sqrt(len(delta))
        table.loc[name, "cv_nats_per_mention"] = wide[name].mean()
        table.loc[name, f"cv_vs_{PAPER}"] = delta.mean()
        table.loc[name, "cv_se"] = se
        print(f"  {name:<10} {wide[name].mean():.5f} nats/mention   vs {PAPER}: {delta.mean():+.5f} ± {se:.5f}")
    table.to_csv(OUTDIR / "dimensions.csv")
    cv.to_csv(OUTDIR / "dimensions_cv.csv", index=False)
    print(f"\nTables in {OUTDIR}")


if __name__ == "__main__":
    main()
