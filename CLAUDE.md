# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A Python package (`sentiment_bias`) that estimates latent sentiment bias in media coverage. Given mention counts broken down by (outlet, subject, sentiment polarity), it fits the model of the paper by maximum penalised likelihood. There is one model and one entry point, `fit`; it fits everything by default (outlet tone and neutral mentions), with `outlet_tone=False` and `neutral=False` as the only switches. The earlier single-multinomial model was removed on 2026-12-11 (it lives in git history); do not reintroduce a parallel version.

It is **not** published to PyPI — collaborators clone the repo and `pip install -e .` into a virtualenv. `main` holds only the package, its tests, the data and `script/` (which reproduces the paper's figures). The earlier FastAPI layer and frontend were removed from `main`; they live on the `restructure` branch and the `api-v0` tag, for a later version.

## Commands

```bash
# Install (editable; -e means src/ edits take effect with no reinstall)
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,scripts]"   # core + pytest + matplotlib; plain `pip install -e .` for core only

# Reproduce the paper's figures (outputs go to script/output/, not versioned)
python script/us_analysis.py
python script/arg_analysis.py                  # before the other arg_* scripts

# Tests
pytest
pytest -m "not slow"                           # skip the end-to-end recovery test
pytest tests/test_model.py::TestLogLikelihood -v
```

There is no lint/format/typecheck tooling configured (no ruff/black/mypy config present).

## Architecture

The core is pure numpy/scipy/pandas; keep it free of web or I/O frameworks.

### The model (`src/sentiment_bias/model.py`)

Notation follows the paper, with `ξ` spelled `xi`. Each cell splits into two independent binomials: a **sign block** `n_pos ~ Bin(n_eval, expit(2q))` with `q_ij = z[i]·a[j] + b[j] + v[i]`, and an **evaluative block** `n_eval ~ Bin(n, expit(xi))` with `xi_ij = xi0 + u[i] + t[j]`. `z`, `a` are vectors of length D; high `u` means *fewer* neutrals. Derivation in the paper (a local `neutros_extension.md` may exist but is not versioned; it uses old names: `eta`, `c`).

This module is pure NumPy and vectorised, with no pandas or I/O: it is the only file that must be read to verify the mathematics. It holds the parameter algebra (`pack`/`unpack` for `[z, a, b]`, `pack_sign`/`unpack_sign` adding `v`, `pack_evaluative`/`unpack_evaluative` for `y = [xi0, u, t]`, `log_odds`, `evaluative_logit`), each block's log-likelihood and analytical gradient, `log_likelihood` (both blocks, unpenalised; `y=None` gives the sign block alone), `probabilities`, `bic`, and the three canonicalizations.

- `fit` defaults to `outlet_tone=True, neutral=True`. The low-level `model` functions keep `outlet_tone=False` as their default, and `simulate` simulates without tone unless `v` is passed. The scripts always pass `outlet_tone` explicitly.
- `neutral=False` skips the evaluative block: `xi0`, `u`, `t`, `y` and the evaluative losses are `None`, `log_likelihood` is the sign block's, and the BIC counts only evaluative mentions as observations. The sign-block estimates are identical to the full fit's, since the blocks share no parameters.
- `log_likelihood(..., penalized=False)` omits the multinomial coefficient and depends on the parameters only through `q` and `xi`, so it is invariant under every reparametrisation the model admits — it is what `BiasFit.log_likelihood` stores. `xi = log(2 cosh q)`, `v = 0` reproduces the single multinomial `P(c) ∝ exp(qc)`, and that is tested (inline, as a reference).
- `fit` calls `minimize` `n_restarts + 1` times (sign restarts, then one evaluative run), or `n_restarts` with `neutral=False`. Tests that mock it need a `side_effect` that sizes `x` from `x0` — which includes `v` by default.
- The tone flag travels as the 4th positional arg of the sign-block objective (`args=(counts, D, outlet_tone, prior_scale)`). Saturated when `k <= D + 1`.
- `prior_scale` (default `1.0`, `None` = flat) is the σ of the Gaussian prior on every parameter except `xi0`; it travels as the last positional arg of both blocks' objectives. Used only for the sensitivity analysis (`script/us_prior_sensitivity.py`): with a flat prior, cells with no mentions of one sign push `q` to the box bounds.
- `bic` is an approximation: it treats the L2 penalty's effect on the log-posterior as negligible. Lower is better.

### Identifiability — the thing to understand before touching the model

For `z`, `a`, `b` the likelihood is invariant under the whole affine group `z → A(z−c)`, `a → A⁻ᵀa`, `b → b + cᵀa` for invertible `A`: that is `D²+D` free parameters. The L2 penalty is not invariant under a general `A` and kills most of it, but it **is** invariant under orthogonal `A`. So what remains undetermined is exactly **`O(D)`** — rotations and reflections. `D=1` leaves the sign; `D=2` leaves a rotation plus reflections. The tone adds `a → a + g, v → v − z·g` and `v → v + h, b → b − h`; the evaluative block adds `u → u + h, xi0 → xi0 − h` (likewise `t`).

Consequences that keep coming up:

- **The correlation between latent dimensions is not a fact about the data.** The same counts are produced, byte for byte, by a parametrisation with `corr(z₁,z₂) = +0.914` and by its orthogonal rotation with `corr = 0`. Never report the orthogonality of the canonicalized output as a finding. Regularisation is not the obstacle — it is what narrows the ambiguity from `D²+D` to `O(D)`.
- **What is identified in `D > 1`:** the eigenvalues of `zᵀz`, the subspace `z` spans, and every `q_ij`.
- **Across two separate fits, `z` magnitudes are not comparable** — the gauge is computed from whichever outlets are present. Rankings survive; use `log_odds()` for anything else. The README's "Comparing two fits" section has the measured numbers.

**The canonicalization convention**, applied after the optimisation at **every** `D` (`canonicalize_tone` → `canonicalize`, then `canonicalize_evaluative`): `sum(a) == 0` and `sum(v) == 0` (with the tone), `sum(z) == 0` per dimension, `z` rotated to its principal axes (`zᵀz` diagonal, decreasing), `sum(z**2) == 1` globally, reflections fixed — dimension 1 by `sign_reference_outlet`, the rest by their largest-magnitude component; `sum(u) == sum(t) == 0`. It deliberately does *not* whiten `Z` and diagonalise `AᵀA`, nor normalise per column: the eigenvalue ratios of `zᵀz` are identified and would be destroyed.

It is unit **norm**, not unit variance (`var(z) == 1/m`; with zero mean the two are mutually exclusive, differing by `sqrt(m)`). It is purely presentational: the box constraints bound the raw parameter vector, not the reported `a`, and the reported sign parameters are no longer at the penalised optimum — so `loss_sign` cannot be recomputed from them, only `log_likelihood` can. `xi0` is unpenalised, which makes the evaluative optimum already satisfy `sum(u) = sum(t) = 0`; `canonicalize_evaluative` just enforces it numerically.

### The rest of the core

- `data.py` — `MentionTensor` (a frozen dataclass wrapping an `(m, k, 3)` int array plus sorted outlet/subject name lists; **the sorting determines index order everywhere downstream**), the `from_wide` / `from_long` / `from_records` / `from_array` constructors, the `to_tensor` dispatcher, and `read_csv` / `read_json`. This is the only module that knows about DataFrame column names. Duplicate `(outlet, subject, mention_type)` rows are summed; missing pairs become zeros.
- `results.py` — `BiasFit`, the frozen dataclass returned by `fit`. `z` and `a` are DataFrames indexed by name with one column per dimension (`dim_1`, …); `b`, `v`, `u`, `t` are Series. `outlets` / `subjects` join whichever were fitted. Also carries `losses` (one per sign restart, which reveals a multimodal objective), `converged`, `data` (the fitted tensor), `x` and `y`. `evaluative_logit`, `neutral_fraction` and `probabilities` raise with `neutral=False`.
- `estimate.py` — `fit`, which orchestrates `to_tensor` → `minimize` (L-BFGS-B with analytical gradient, box constraints `[-5, 5]`) over `n_restarts` random initialisations of the sign block → canonicalize → one evaluative run → `bic` → `BiasFit`. Takes `seed` so restarts are reproducible.
- `simulate.py` — the generative direction, as first-class as `fit`: `simulate(z, a, b, xi0, u, t, v=None, ...)` samples counts from known parameters, and `thin(tensor, fraction)` subsamples a tensor to a fraction of its mentions via a multivariate hypergeometric. `n_mentions` accepts a fixed `int`, `"poisson"` (with `mean_mentions`), or an explicit `(m, k)` array.

### Scripts (`script/`)

One script per analysis of the paper; they import the installed package, read `data/DataUS/mentions<year>.csv` (counts, read with `sb.read_csv`; derived by `us_mentions.py` from the original `data<year>.csv`, which still holds the MB/FC labels) and `data/DataArg/*.json`, and write to `script/output/`. `us_common.py` (US data and constants) and `arg_analysis.py` hold shared helpers that the other scripts import. `export_png.py` / `export_html.py` need `pdftoppm` and `pandoc`.

## Testing conventions

- Test files mirror the source layout: `test_model.py`, `test_data.py`, `test_results.py`, `test_estimate.py`, `test_simulate.py`.
- Tests that exercise `fit` mock `sentiment_bias.estimate.minimize` rather than actually optimising, so the suite stays fast and deterministic. For this to keep working, `estimate.py` must keep importing `minimize` at module level.
- The end-to-end recovery tests that really run the optimiser (in `test_simulate.py`) are marked `slow`.
- pytest runs with `--import-mode=importlib` (set in `pyproject.toml`), so there is no `tests/__init__.py` and no root `conftest.py` — the package resolves through the editable install, from any cwd. If imports only work from the repo root, the install is broken.
