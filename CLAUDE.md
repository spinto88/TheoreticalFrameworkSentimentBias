# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A Python package (`sentiment_bias`) that estimates latent sentiment bias in media coverage. Given mention counts broken down by (outlet, subject, sentiment polarity), it fits the model of the paper by maximum penalised likelihood: `fit_neutral` (with the outlet tone `v`, the default). `fit` is the earlier, simpler model, kept as a special case and for comparison.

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

### The model of the paper (`model_neutral.py`, `fit_neutral`, `simulate_neutral`, `NeutralFit`)

Notation follows the paper, with `ξ` spelled `xi` (renamed from `eta`/`eta0`, and the tone from `c` to `v`, on 2026-12-11). Each cell splits into two independent binomials: a **sign block** `n_pos ~ Bin(n_eval, expit(2q))` with `q = z·a + b + v`, and an **evaluative block** `n_eval ~ Bin(n, expit(xi))` with `xi = xi0 + u[i] + t[j]`. High `u` means *fewer* neutrals. Derivation in the paper (a local `neutros_extension.md` may exist but is not versioned; it uses the old names).

- `model_neutral.py` is pure NumPy and vectorised, and reuses `model.pack`/`unpack`/`log_odds`. The sign block uses the `[z, a, b]` layout and penalty of `model.py`, followed by `v` when `outlet_tone`; the evaluative block uses `y = [xi0, u, t]`.
- `fit_neutral(outlet_tone=True)` is the default and the paper's model. The low-level `model_neutral` functions keep `outlet_tone=False` as their default, and `simulate_neutral` simulates without tone unless `v` is passed. The scripts always pass `outlet_tone` explicitly.
- **Gauge:** the sign block reuses `model.canonicalize` unchanged, so everything in the identifiability section applies verbatim. It deliberately does *not* whiten `Z` and diagonalise `AᵀA`, which would destroy the identified eigenvalue ratios of `zᵀz`. With the tone, `model_neutral.canonicalize_tone` first fixes the extra symmetries `a → a + g, v → v − z·g` and `v → v + h, b → b − h` by `sum_j a[j] = 0` and `sum_i v[i] = 0`. `xi0` is unpenalised, which makes the penalised optimum already satisfy `sum(u) = sum(t) = 0`; `canonicalize_evaluative` just enforces it numerically.
- Both log-likelihoods omit the multinomial coefficient exactly as `model.log_likelihood` does, so `NeutralFit.log_likelihood` and `BiasFit.log_likelihood` are comparable. `xi = log(2 cosh q)` (and `v = 0`) reproduces the original model exactly, and that is tested.
- `fit_neutral` calls `minimize` `n_restarts + 1` times (sign restarts, then one evaluative run). Tests that mock it need a `side_effect` that sizes `x` from `x0` — which includes `v` by default.
- The tone flag travels as the 4th positional arg of the sign-block objective (`args=(counts, D, outlet_tone, prior_scale)`). Saturated when `k <= D + 1`.
- `prior_scale` (default `1.0`, `None` = flat) is the σ of the Gaussian prior on every parameter except `xi0`; it travels as the last positional arg of both blocks' objectives. Used only for the sensitivity analysis (`script/us_prior_sensitivity.py`): with a flat prior, cells with no mentions of one sign push `q` to the box bounds.

### The original model and the shared gauge (`src/sentiment_bias/model.py`)

The earlier model, still exported as `fit` / `simulate` / `BiasFit`. `model_neutral` reuses its parameter algebra, `canonicalize` and `bic`, so the gauge discussion below applies to both. The log-odds of a positive vs. negative mention for outlet *i* covering subject *j*, with *D* latent dimensions:

```
q_ij = dot(z[i], a[j]) + b[j]
```

- `z[i]` — outlet *i*'s latent bias vector, length D
- `a[j]` — subject *j*'s discrimination vector, length D (couples with `z` dimension-wise)
- `b[j]` — subject *j*'s scalar baseline sentiment, shared across all dimensions

Mention counts per (outlet, subject) follow a 3-category multinomial (negative/neutral/positive) parameterised by `q_ij`, which caps the neutral share at 1/3. Both `fit` and `fit_neutral` accept any D ≥ 1.

This module is pure NumPy, with no pandas, Pydantic or I/O. It holds `log_likelihood` / `negative_log_likelihood` / `grad_negative_log_likelihood` (objective and analytical gradient over the flat parameter vector `x`, laid out as `[z (m*D), a (k*D), b (k)]`), `pack`/`unpack`/`log_odds` (parameter algebra), `bic`, and `canonicalize`.

`log_likelihood` takes `penalized=False` to return the data term alone. That value depends on the parameters only through `q`, which makes it invariant under every reparametrisation the model admits — it is what `BiasFit.log_likelihood` stores.

`bic` is an approximation: it treats the L2 penalty's effect on the log-posterior as negligible. Lower is better, as for raw loss.

### Identifiability — the thing to understand before touching the model

The likelihood is invariant under the whole affine group `z → A(z−c)`, `a → A⁻ᵀa`, `b → b + cᵀa` for invertible `A`: that is `D²+D` free parameters. The L2 penalty is not invariant under a general `A` and kills most of it, but it **is** invariant under orthogonal `A`. So what remains undetermined is exactly **`O(D)`** — rotations and reflections. `D=1` leaves the sign; `D=2` leaves a rotation plus reflections.

Consequences that keep coming up:

- **The correlation between latent dimensions is not a fact about the data.** The same counts are produced, byte for byte, by a parametrisation with `corr(z₁,z₂) = +0.914` and by its orthogonal rotation with `corr = 0`. Never report the orthogonality of the canonicalized output as a finding. Regularisation is not the obstacle — it is what narrows the ambiguity from `D²+D` to `O(D)`.
- **What is identified in `D > 1`:** the eigenvalues of `zᵀz`, the subspace `z` spans, and every `q_ij`.
- **Across two separate fits, `z` magnitudes are not comparable** — the gauge is computed from whichever outlets are present. Rankings survive; use `log_odds()` for anything else. The README's "Comparing two fits" section has the measured numbers.

### The rest of the core

- `data.py` — `MentionTensor` (a frozen dataclass wrapping an `(m, k, 3)` int array plus sorted outlet/subject name lists; **the sorting determines index order everywhere downstream**), the `from_wide` / `from_long` / `from_records` / `from_array` constructors, the `to_tensor` dispatcher, and `read_csv` / `read_json`. This is the only module that knows about DataFrame column names. Duplicate `(outlet, subject, mention_type)` rows are summed; missing pairs become zeros.
- `results.py` — `BiasFit`, the frozen dataclass returned by `fit`. `z` and `a` are DataFrames indexed by name with one column per dimension (`dim_1`, …); `b` is a Series, not a frame, since there is genuinely one scalar per subject. Also carries `losses` (one per restart, which reveals a multimodal objective), `converged`, `data` (the fitted tensor) and `x`.

  Three numbers that are easy to confuse: `loss` is the negative **penalised** log-likelihood at the optimiser's solution, `log_likelihood` is the **unpenalised** one, and `bic` is derived from `loss`. Only `log_likelihood` can be recomputed from the reported `z`/`a`/`b`, because canonicalization moves the parameters off the penalised optimum (by ~26 in 1D and ~219 in 2D on test data — all of it the penalty term, the data term is untouched).
- `estimate.py` — `fit`, which orchestrates `to_tensor` → `minimize` (L-BFGS-B with analytical gradient, box constraints `[-5, 5]`) over `n_restarts` random initialisations → `canonicalize` → `bic` → `BiasFit`. Takes `seed` so restarts are reproducible.

The canonicalization convention, applied at **every** `D`: `sum(z) == 0` per dimension, `z` rotated to its principal axes (`zᵀz` diagonal, decreasing), `sum(z**2) == 1` globally, reflections fixed — dimension 1 by `sign_reference_outlet`, the rest by their largest-magnitude component. The scale is one global factor, never one per column: the eigenvalue ratios of `zᵀz` are identified and would be destroyed by per-column normalisation.

It is unit **norm**, not unit variance (`var(z) == 1/m`; with zero mean the two are mutually exclusive, differing by `sqrt(m)`). It runs *after* the optimisation, so it is purely presentational: the box constraints bound the raw parameter vector, not the reported `a`.
- `simulate.py` — the generative direction, as first-class as `fit`: `simulate(z, a, b, ...)` samples counts from known parameters, and `thin(tensor, fraction)` subsamples a tensor to a fraction of its mentions via a multivariate hypergeometric. `n_mentions` accepts a fixed `int`, `"poisson"` (with `mean_mentions`), or an explicit `(m, k)` array.

### Scripts (`script/`)

One script per analysis of the paper; they import the installed package, read `data/DataUS/*.csv` and `data/DataArg/*.json`, and write to `script/output/`. `us_common.py` (US data and constants) and `arg_analysis.py` hold shared helpers that the other scripts import. `export_png.py` / `export_html.py` need `pdftoppm` and `pandoc`.

## Testing conventions

- Test files mirror the source layout: `test_model.py`, `test_model_neutral.py`, `test_data.py`, `test_results.py`, `test_estimate.py`, `test_simulate.py`.
- Tests that exercise `fit` and `fit_neutral` mock `sentiment_bias.estimate.minimize` rather than actually optimising, so the suite stays fast and deterministic. For this to keep working, `estimate.py` must keep importing `minimize` at module level.
- The end-to-end recovery tests that really run the optimiser (one for `fit`, one for `fit_neutral`) are marked `slow`.
- pytest runs with `--import-mode=importlib` (set in `pyproject.toml`), so there is no `tests/__init__.py` and no root `conftest.py` — the package resolves through the editable install, from any cwd. If imports only work from the repo root, the install is broken.
