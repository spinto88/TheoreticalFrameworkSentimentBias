# Sentiment Bias

A Python package for estimating latent sentiment bias in media coverage.  Given a dataset of
mention counts broken down by outlet, subject, and sentiment polarity, the model infers a set of
parameters that explain how each outlet's editorial slant interacts with each subject's intrinsic
reception.

There are **two independent ways to use this**, and you only need to set up the one you want:

|  | What you install | What you get |
|---|---|---|
| **[The Python package](#using-the-python-package)** | `pip install -e .` | `import sentiment_bias` from any notebook or script. numpy, scipy and pandas only — nothing runs in the background, no localhost, no web stack. **This is all most people need.** |
| **[The web service](#running-the-web-service)** | `pip install -e ".[api]"` | A FastAPI server with a browser interface, for running the model without writing Python and for sharing it with people who don't. |

The service is built on top of the package, so the model behaves identically either way.  The
sections below are self-contained: each starts with its own install step, and you can skip the
other one entirely.

Requires Python 3.10 or newer.  The package is **not** on PyPI — you install it from a clone of
this repository.

---

## The Model

The log-odds of a positive vs. negative mention for outlet *i* covering subject *j* is

```
q_ij = z[i] · a[j] + b[j]
```

and the mention counts for that pair follow a three-category multinomial:

```
P(negative) = exp(-q_ij) / Z      P(neutral) = 1 / Z      P(positive) = exp(q_ij) / Z
Z = exp(-q_ij) + 1 + exp(q_ij)
```

### Parameters

| Parameter | Shape | Interpretation |
|-----------|-------|----------------|
| `z[i]` | vector of length *D*, one per outlet | Latent bias for outlet *i*. Has no standalone direction — its sign only becomes meaningful in combination with `a[j]`. |
| `a[j]` | vector of length *D*, one per subject | Discrimination parameter for subject *j*. Controls how strongly outlet bias influences sentiment toward this subject. If `z[i] · a[j] > 0` the outlet reinforces positive sentiment; if `< 0` it reinforces negative sentiment. Larger `\|a[j]\|` amplifies the effect. |
| `b[j]` | scalar, one per subject | Baseline sentiment for subject *j*, independent of which outlet covers it, and shared across all dimensions. |

*D* is the number of latent dimensions (`n_dimensions`); each dimension couples `z[i,d]` only with `a[j,d]`.  `D=1` recovers the original scalar model.

### Estimation

Parameters are estimated by maximising a **penalised log-likelihood** with Gaussian (L2) regularisation on all parameters, using SciPy's **L-BFGS-B** with an analytical gradient and box constraints `[-5, 5]`.

The objective is non-convex, so the solver can settle into different local minima depending on its initialisation.  Use `n_restarts` to run several independent restarts and keep the best; `fit.losses` reports every restart's final loss, which tells you whether they agreed.

### What the model does and does not pin down

The likelihood is invariant under the whole affine group

```
z → A(z − c)        a → A⁻ᵀa        b → b + cᵀa
```

for any invertible `A` — that is `D² + D` free parameters. The L2 penalty is *not* invariant under a general `A`, and removes almost all of it, but it **is** invariant under orthogonal `A`. What stays undetermined is therefore exactly **`O(D)`: rotations and reflections**. For `D = 1` that is just the sign; for `D = 2` it is a rotation plus reflections.

Because of this, `fit` canonicalizes its output — picking one representative of the equivalence class, leaving every `q_ij` untouched:

| | |
|---|---|
| `sum(z) = 0` along each dimension | the shift absorbed into `b` |
| `z` rotated to its principal axes | `zᵀz` diagonal, entries in decreasing order |
| `sum(z²) = 1` over all dimensions | one global factor, absorbed into `a` |
| reflections fixed | dimension 1 by `sign_reference_outlet`, the rest by their largest component |

The scale is one global factor rather than one per column on purpose: the *ratios* between the eigenvalues of `zᵀz` are rotation-invariant, hence identified, and say how much each dimension carries. Normalising each column separately would destroy them.

Two things worth knowing:

- This is unit **norm**, not unit variance. With zero mean the two are mutually exclusive — `sum(z²) = m · var(z)` — so `var(z) = 1/m` and `a` is `√m` times larger than under unit variance.
- Canonicalization runs *after* the optimisation, so it is purely a change of representation. The `[-5, 5]` box constrains the raw parameter vector, not the reported `a`. It also means the reported parameters are no longer at the penalised optimum, which is why `fit.loss` cannot be recomputed from them — use `fit.log_likelihood` for that (see below).

**With `D > 1`, do not read the orthogonality as a finding.** The dimensions come out uncorrelated because the coordinates were chosen that way, not because the data say so. The correlation between dimensions is not observable at all: the same mention counts, byte for byte, are generated by a parametrisation with `corr(z₁,z₂) = +0.914` and by its orthogonal rotation with `corr = 0.000`. No estimator can tell them apart, with or without regularisation — and note the regularisation is what *narrows* the ambiguity from `D²+D` parameters down to `O(D)`, not what causes it.

What **is** identified in `D > 1`: the eigenvalues of `zᵀz`, the subspace `z` spans, and every `q_ij`. If you need an orientation with substantive meaning, the rotational symmetry has to be broken from outside the model — anchor subjects defining the axes, a simple-structure criterion such as varimax, or a penalty that is not rotation-invariant (L1 on `a`).

### Three numbers, three meanings

| Attribute | What it is | Reproducible from the reported `z`/`a`/`b`? |
|---|---|---|
| `fit.loss` | negative **penalised** log-likelihood at the optimiser's solution | no — canonicalization changes the penalty term |
| `fit.log_likelihood` | **unpenalised** log-likelihood | yes, and it is gauge-invariant |
| `fit.bic` | model-selection criterion, computed from `loss` | — |

`log_likelihood` depends on the parameters only through `q`, so canonicalizing, rotating or reflecting leaves it unchanged. It is the number to quote alongside published parameters.

---

## Data formats

A mention record says how many times a given outlet mentioned a given subject with a given sentiment polarity.

| Field | Type | Allowed values |
|-------|------|----------------|
| `outlet` | string | any non-empty string |
| `subject` | string | any non-empty string |
| `mention_type` | string | `positive`, `neutral`, `negative` |
| `amount_of_mentions` | integer | ≥ 0 |

Outlets and subjects are ordered alphabetically, and this ordering determines the index order everywhere downstream.  Rows repeating the same `(outlet, subject, mention_type)` triple are summed; absent combinations become zeros.

### Long layout

One row per sentiment.  This is what `data/input.csv` holds and what the HTTP API receives.

```
outlet,subject,mention_type,amount_of_mentions
Reuters,Economy,positive,12
Reuters,Economy,negative,3
FoxNews,Economy,negative,9
FoxNews,Politics,positive,7
```

The JSON equivalent wraps the same records in a `data` key:

```json
{
  "data": [
    { "outlet": "Reuters", "subject": "Economy", "mention_type": "positive", "amount_of_mentions": 12 },
    { "outlet": "Reuters", "subject": "Economy", "mention_type": "negative", "amount_of_mentions": 3 }
  ]
}
```

### Wide layout

One row per (outlet, subject) pair — the tensor with its last axis unrolled.  Accepted by `fit` and produced by `tensor.to_frame("wide")`.

```
outlet,subject,negative,neutral,positive
Reuters,Economy,3,0,12
FoxNews,Economy,9,0,0
```

---

# Using the Python package

## Install

Nothing else needs to be running.  This installs the model and its three dependencies — numpy,
scipy and pandas — and no web stack at all:

```bash
git clone <repository-url>
cd TheoreticalFrameworkSentimentBias

python3 -m venv .venv
source .venv/bin/activate

pip install -e .
```

Verify it from a directory *outside* the repository.  If this prints a version, the install is
good and nothing depends on your working directory:

```bash
cd ~ && python -c "import sentiment_bias as sb; print(sb.__version__)"
```

Now use it from any notebook or script, with no `sys.path` juggling:

```python
import sentiment_bias as sb

fit = sb.fit(sb.read_csv("mentions.csv"))
```

If your notebook runs on a different kernel than this virtual environment, register it once:

```bash
pip install ipykernel
python -m ipykernel install --user --name sentiment-bias
```

**What `-e` means.** `-e` installs in *editable* mode: the virtual environment points at `src/` in
your clone rather than copying it, so your edits take effect the next time Python starts, with no
reinstall.  You only need to reinstall when `pyproject.toml` itself changes — after adding a
dependency, say.

**Upgrading a clone you already have:**

```bash
git pull
source .venv/bin/activate
pip install -e .           # only needed if pyproject.toml changed
```

If you have an older clone from before the package restructure, its virtual environment (often
`env/`) predates the new layout and will not work.  Create a fresh one as above; the old directory
can be deleted.

## Fitting your own data

```python
import sentiment_bias as sb

tensor = sb.read_csv("data/input.csv")      # or read_json(...), or a DataFrame
fit = sb.fit(tensor, n_dimensions=1, n_restarts=10, seed=0)

fit.z            # outlet bias, DataFrame indexed by outlet, one column per dimension
fit.subjects     # a and b, DataFrame indexed by subject
fit.loss, fit.bic
print(fit.summary())
```

`fit` accepts anything `to_tensor` understands: a `MentionTensor`, a wide or long DataFrame, a raw `(m, k, 3)` array, or a list of mention records.

## Generating synthetic data

The generative direction is a first-class part of the package — simulate with known parameters, fit, and check how well they are recovered:

```python
import numpy as np, sentiment_bias as sb
from scipy.stats import spearmanr

z = np.linspace(-2, 2, 50)        # 50 outlets
a = np.linspace(-1, 1, 6)         # 6 subjects
b = np.random.default_rng(0).normal(0, 0.05, 6)

tensor = sb.simulate(z, a, b, n_mentions="poisson", mean_mentions=100, seed=123457)
fit = sb.fit(tensor, n_dimensions=1, n_restarts=5, seed=1)

abs(spearmanr(z, fit.z["dim_1"]).statistic)    # ≈ 0.99
```

`n_mentions` takes three forms:

| Value | Meaning |
|---|---|
| `int` (default `100`) | the same number of mentions for every pair |
| `"poisson"` with `mean_mentions=μ` | `N_ij ~ Poisson(μ)`, drawn independently per pair |
| array of shape `(m, k)` | an explicit count for each pair |

`thin(tensor, fraction)` subsamples a tensor down to a fraction of its total mentions, drawing without replacement — useful for measuring how the fit degrades as data thins out.

## Comparing two fits

Comparing periods, or any two separate fits, needs care: the canonical gauge is computed from whichever outlets are in the sample, so it moves when the sample does.

**Rankings survive. Magnitudes do not.** In a controlled check — the same 20 outlets with *identical* true `z` in both fits, the second one simply also containing 10 new, more extreme outlets:

| | |
|---|---|
| Spearman correlation of `z` between fits | **1.0000** |
| regression slope `z₂ ~ z₁` | **0.456** |

Nothing about the shared outlets changed, yet their `z` values halved, purely because `sum(z) = 0` and `sum(z²) = 1` are computed over the outlets present. A headline like "this outlet moved toward the centre" can be pure composition effect.

**For anything across fits, use `log_odds()`.** `q_ij = z_i·a_j + b_j` is gauge-invariant, and in the same check it came out essentially untouched:

| | |
|---|---|
| correlation of `q` between the two fits | **0.999999** |
| regression slope `q₂ ~ q₁` | **0.989** |
| mean absolute error vs. the true `q` | **0.055** and **0.055** |

```python
fit_2016.log_odds()      # (outlets × subjects), comparable across fits
```

And conveniently, *"is this outlet more favourable to this candidate?"* **is** `q_ij` — the question you most likely want to ask is answered by the quantity that needs no anchoring.

| Question | Use | Comparable across fits? |
|---|---|---|
| Which outlets lean furthest, within this dataset? | `fit.z` ranking | ranking yes, values no |
| Is outlet *i* favourable to subject *j*? | `fit.log_odds()` | yes |
| Did overall polarisation change? | neither — see below | no |

Dispersion is the one thing this gauge cannot carry: `sum(z²) = 1` by construction, so the fitted spread is identical no matter how polarised the period truly was (verified: true `sd(z)` of 0.298 and 1.791 both give fitted `sd(z) = 0.1826`). The information is not lost, it moves into `a`. To measure polarisation change you need either a gauge-invariant functional of `q`, or to fix the scale externally by holding some subjects' `(a, b)` fixed across fits — standard anchor-item linking, not currently implemented here.

## Modelling neutral mentions

The model above cannot represent mostly-neutral coverage: with `P(c) ∝ exp(q c)` the neutral share is `1 / (e^q + 1 + e^-q) ≤ 1/3`, with equality only at `q = 0`. Worse, an outlet that writes descriptively has a small net sentiment, so its `q` — and hence its `z` — is pulled towards zero even when its positive/negative ratio is lopsided. `z` ends up mixing *how biased* an outlet is with *how opinionated* its style is.

`fit_neutral` / `simulate_neutral` implement the extension in `neutros_extension.md`, alongside the original model rather than replacing it. Adding the second-moment constraint and reparametrising factorises each cell into two independent binomials:

```
n_eval ~ Bin(n,      expit(eta_ij))    eta_ij = eta0 + u[i] + t[j]       evaluative vs. neutral
n_pos  ~ Bin(n_eval, expit(2 q_ij))    q_ij   = z[i] · a[j] + b[j]       sign, given evaluative
```

| Parameter | Shape | Interpretation |
|---|---|---|
| `z`, `a`, `b` | as before | Same functional form, but fitted on evaluative mentions only: `q` is now a clean positive-vs-negative log-odds, independent of the neutral rate — and of the classifier's neutrality threshold. |
| `eta0` | scalar | Global logit of the evaluative (non-neutral) share. |
| `u[i]` | one per outlet | Evaluative propensity. **High `u` means more evaluative, i.e. fewer neutrals.** Net of `t`, so not the ranking of raw neutral shares. |
| `t[j]` | one per subject | Evaluative charge the subject draws. |

```python
nfit = sb.fit_neutral(tensor, n_dimensions=1, n_restarts=10, seed=0)
nfit.outlets             # z and u, one row per outlet
nfit.subjects            # a, b and t, one row per subject
nfit.neutral_fraction()  # fitted P(neutral), outlets × subjects
nfit.log_odds()          # q_ij, as for BiasFit

tensor = sb.simulate_neutral(z, a, b, eta0, u, t, n_mentions=100, seed=0)
```

The two blocks share no parameters and are maximised separately:

- **Sign block** — same L2 penalty, `[-5, 5]` box, restarts and `canonicalize` as `fit`. So the identifiability story above carries over unchanged: the residual ambiguity is `O(D)` and the reported gauge is the same (`sum(z) = 0`, principal axes, `sum(z²) = 1`). This deliberately differs from the convention sketched in `neutros_extension.md` §5 (whitening `Z` and diagonalising `AᵀA`), which would destroy the identified eigenvalue ratios of `zᵀz`.
- **Evaluative block** — concave, so one run suffices. Its only degeneracy is additive (`u → u + c`, `η₀ → η₀ − c`, likewise `t`), fixed by `sum(u) = sum(t) = 0`. `u` and `t` carry the L2 penalty but `η₀` does not, which makes the penalised optimum satisfy those constraints on its own — so unlike the sign block, centring does not move the solution off the optimum.

`nfit.log_likelihood` (the sum of `log_likelihood_sign` and `log_likelihood_evaluative`) omits the same multinomial coefficient as `BiasFit.log_likelihood`, so the two models can be compared on the same data. The original model is the special case `eta_ij = log(2 cosh q_ij)`.

### Outlet tone

`fit_neutral(..., outlet_tone=True)` adds one parameter per outlet to the sign block:

```
q_ij = z[i] · a[j] + b[j] + c[i]
```

`c[i]` absorbs how positive or negative an outlet is with *every* subject alike — a sensationalist or denunciatory style — so that `z` measures only how differently the outlet treats the subjects. Without it, that tone leaks into `z` whenever `sum(a) != 0`. It adds one symmetry (`a → a + g`, `c → c − z·g`), fixed by `sum_j a[j] = 0`, plus `sum_i c[i] = 0`; with these, `b[j]` is still the average of `q` over outlets and `c[i]` the average over subjects of `q_ij − b[j]`. `nfit.c` is `None` when the tone is not fitted.

With `k <= D + 1` subjects the sign block becomes saturated — one parameter per cell and outlet — so the tone is only a testable addition when there are more subjects than `D + 1` (e.g. 1D with 3 or more subjects).

On synthetic data with 64% neutral mentions (30 outlets, 5 subjects, ~150 mentions per cell), `fit_neutral` recovered `z` with correlation 0.993 against the truth and `u`, `t` with 0.994 and 0.999; `fit` on the same counts reached 0.848 for `z`, and its log-likelihood was lower by ~7360.

## Public API

| Name | Purpose |
|---|---|
| `fit` | Estimate parameters from mention counts |
| `fit_neutral` | Estimate the neutral-aware model |
| `simulate`, `thin` | Draw synthetic counts; subsample counts |
| `simulate_neutral` | Draw synthetic counts from the neutral-aware model |
| `BiasFit`, `NeutralFit` | Fitted parameters and diagnostics |
| `MentionTensor` | The `(m, k, 3)` count container |
| `to_tensor`, `from_wide`, `from_long`, `from_records`, `from_array` | Build a tensor from any input shape |
| `read_csv`, `read_json` | Load counts from disk |
| `model` | The raw likelihood, gradient, BIC and canonicalization functions |
| `model_neutral` | Likelihoods and gradients of the neutral-aware model's two blocks |

---

# Running the web service

Everything from here down is optional.  Skip it if you only want the package.

## Install

The `api` extra adds FastAPI and uvicorn **on top of** the package, so this one install gives you
both — you do not need to install the package separately first:

```bash
git clone <repository-url>
cd TheoreticalFrameworkSentimentBias

python3 -m venv .venv
source .venv/bin/activate

pip install -e ".[api]"
```

If you already have a plain `pip install -e .` environment, just re-run it with the extra; pip
adds the missing pieces in place.  Editable mode applies here too, and the frontend needs even
less — its files are served straight from `src/`, so a page reload picks up any edit.

## Start the server

The virtual environment must be **activated**: `run.sh` calls the `sentiment-bias-api` console
script, which lives inside it and is not on your `PATH` otherwise.

```bash
source .venv/bin/activate

sentiment-bias-api                             # foreground
bash run.sh                                    # background, writes server.pid and server.log
uvicorn sentiment_bias.api.app:app --reload    # development, reloads on source edits
```

The application is then at `http://localhost:8000`, with interactive API docs at `/docs`.  Stop the backgrounded server with `kill $(cat server.pid)`.

Host and port come from the environment, defaulting to `0.0.0.0:8000`:

```bash
SENTIMENT_BIAS_HOST=127.0.0.1 SENTIMENT_BIAS_PORT=9000 sentiment-bias-api
```

Note the default binds to **all** interfaces, so the server is reachable from other machines as soon as the port is open.  Use `127.0.0.1` to keep it local.

## API reference

### `POST /analyze`

Runs the model on mention data.  Request body (`AnalysisInput`):

```json
{
  "data": [ ... mention records ... ],
  "n_dimensions": 1,
  "n_restarts": 1,
  "sign_reference_outlet": null,
  "sign_reference_positive": true
}
```

Response (`AnalysisOutput`):

```json
{
  "outlets": [ { "outlet": "Reuters", "z": [1.52] } ],
  "subjects": [ { "subject": "Economy", "a": [0.94], "b": 0.31 } ],
  "loss": 26.27,
  "bic": 78.70,
  "n_restarts": 1
}
```

`sign_reference_outlet` is only valid when `n_dimensions` is 1, and must name an outlet present in the data.

### `POST /generate`

Samples synthetic mention data from known parameters, and returns it as an `AnalysisInput` ready to feed back into `/analyze`.  Request body (`GenerateInput`):

```json
{
  "outlets": [ { "outlet": "A", "z": [1.0] } ],
  "subjects": [ { "subject": "X", "a": [0.8], "b": 0.1 } ],
  "amount_of_mentions": 100,
  "poisson": false
}
```

With `"poisson": true`, `amount_of_mentions` is read as the Poisson mean rather than an exact per-pair count.

### `GET /`

Serves the frontend.

Interactive API documentation is at `http://localhost:8000/docs` while the server is running.

## The browser frontend

A self-contained single-page application with no build step, bundled with the package under `sentiment_bias/api/static/`.

- **Input**: drag & drop or click-to-upload accepting `.json` and `.csv`.  CSV is parsed client-side and converted to JSON before being sent, so the backend always receives JSON.
- **Charts**: three bar charts rendered with [Chart.js](https://www.chartjs.org/), one per parameter family (*z*, *a*, *b*).
- **Export**: each chart downloads as a high-resolution PNG or as a true vector SVG.

## Deploy on a server

`run.sh` is fine for a quick session, but it dies with your shell and won't come back after a reboot.  For something you leave running, use a systemd unit.

Install the package as a dedicated user, then create `/etc/systemd/system/sentiment-bias.service`:

```ini
[Unit]
Description=Sentiment Bias Analyzer
After=network.target

[Service]
Type=simple
User=sentiment-bias
WorkingDirectory=/srv/sentiment-bias
Environment=SENTIMENT_BIAS_HOST=127.0.0.1
Environment=SENTIMENT_BIAS_PORT=8000
ExecStart=/srv/sentiment-bias/.venv/bin/sentiment-bias-api
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now sentiment-bias
systemctl status sentiment-bias
journalctl -u sentiment-bias -f        # logs
```

Pointing `ExecStart` straight at the console script inside the virtual environment means there is nothing to activate — no shell involved.

### Behind a reverse proxy

Bind the app to `127.0.0.1` (as above) and let nginx terminate TLS and face the network:

```nginx
server {
    listen 443 ssl;
    server_name sentiment-bias.example.edu;

    # ssl_certificate / ssl_certificate_key ...

    client_max_body_size 32m;          # mention files can be large

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 300s;       # a fit with many restarts is slow
    }
}
```

Two things worth knowing before you expose this:

- **Requests are CPU-bound.** The routes are synchronous, so FastAPI runs them in a thread pool rather than blocking the event loop — but the optimiser is pure Python, so concurrent fits contend for the GIL and each one slows the others down. A fit with a large dataset and many restarts can take minutes, hence the generous proxy timeout. If several people will use it at once, run separate worker *processes* instead of the console script: `ExecStart=/srv/sentiment-bias/.venv/bin/uvicorn sentiment_bias.api.app:app --host 127.0.0.1 --workers 4`.
- **There is no authentication, rate limiting or request-size cap in the app.** Anyone who can reach the port can post an arbitrarily large job. On a public address, put access control in the proxy (HTTP basic auth, an IP allowlist, or a VPN) or keep it on an internal network.

### Updating a deployment

```bash
cd /srv/sentiment-bias
sudo -u sentiment-bias git pull
sudo -u sentiment-bias .venv/bin/pip install -e ".[api]"   # only if pyproject.toml changed
sudo systemctl restart sentiment-bias
```

---

# Development

## Install

```bash
pip install -e ".[api,dev,nb]"   # package + service + pytest + notebook tooling
```

The extras are `api` (FastAPI, uvicorn, pydantic), `dev` (pytest, httpx) and `nb` (jupyter,
matplotlib, requests); combine whichever you need.

## Tests

```bash
pip install -e ".[api,dev]"
pytest
```

Tests that exercise `fit` mock the solver rather than optimising, so the suite stays fast and deterministic.  The end-to-end recovery test that does run the optimiser is marked `slow`; skip it with `pytest -m "not slow"`.

## Project structure

```
.
├── pyproject.toml
├── run.sh                        # start the API in the background
├── data/
│   ├── input.json                # sample input, JSON
│   └── input.csv                 # sample input, CSV (same data)
├── src/sentiment_bias/
│   ├── model.py                  # likelihood, gradient, BIC, canonicalization
│   ├── model_neutral.py          # neutral-aware model: sign and evaluative blocks
│   ├── data.py                   # MentionTensor, conversions, loaders
│   ├── results.py                # BiasFit, NeutralFit
│   ├── estimate.py               # fit(), fit_neutral()
│   ├── simulate.py               # simulate(), simulate_neutral(), thin()
│   └── api/                      # optional HTTP layer
│       ├── app.py                # FastAPI routes
│       ├── schemas.py            # Pydantic request/response models
│       ├── adapters.py           # Pydantic ↔ core translation
│       ├── __main__.py           # sentiment-bias-api entry point
│       └── static/               # frontend (index.html, main.js, charts.js, utils.js)
├── tests/
└── notebooks/
```

## Notebooks

- **`Usar_paquete.ipynb`** — start here. Uses the package directly, in-process: loading data, fitting, generating synthetic data, verifying parameter recovery, and the `thin()` consistency curve.
- `Ejemplo_llamar_API_modelo.ipynb` — calling the HTTP API from Python.
- `DataFitting*.ipynb`, `SyntheticDataEstimation*.ipynb`, `Model_consistency.ipynb` — self-contained research notebooks that predate the package and re-implement the model inline.  They are kept as the record of the analyses behind the paper; new work should use the package instead.
