# Sentiment Bias

A Python package for estimating latent sentiment bias in media coverage, with the scripts that
reproduce the figures of the paper.  Given a dataset of mention counts broken down by outlet,
subject, and sentiment polarity, the model infers a set of parameters that explain how each
outlet's editorial slant interacts with each subject's intrinsic reception.

It depends only on numpy, scipy and pandas.  Requires Python 3.10 or newer.  The package is
**not** on PyPI — you install it from a clone of this repository into a virtual environment
([Install](#install)).

---

## The model

Every mention of subject *j* (a candidate, say) by outlet *i* is negative, neutral or positive.  The model describes the counts of each (outlet, subject) pair in two parts that share no parameters: whether a mention is **evaluative** (positive or negative) rather than neutral, and, given that it is evaluative, whether it is **positive** or negative.

```
P(evaluative)             = expit(ξ_ij)       ξ_ij = ξ0 + u[i] + t[j]
P(positive | evaluative)  = expit(2 q_ij)     q_ij = z[i] · a[j] + b[j] + v[i]
```

where `expit(x) = 1 / (1 + e^(−x))` is the logistic function, the inverse of the logit: it turns a log-odds into a probability (`scipy.special.expit`).  So `ξ_ij` is the log-odds of an evaluative vs. a neutral mention, and `2 q_ij` that of a positive vs. a negative one, i.e. `P(positive | evaluative) = e^q / (e^q + e^(−q))`.  Then `P(neutral) = 1 − expit(ξ_ij)` and `P(±) = expit(ξ_ij) · expit(±2 q_ij)`.  Equivalently, with `n_eval = n_pos + n_neg`, each cell is two independent binomials:

```
n_eval ~ Bin(n,      expit(ξ_ij))      evaluative vs. neutral
n_pos  ~ Bin(n_eval, expit(2 q_ij))    positive vs. negative, among the evaluative
```

The derivation (maximum entropy with constraints on the first two moments of the sentiment, then a reparametrisation that decouples them) is in the paper.

### Parameters

In the code `ξ` is spelled `xi`; every other name is the paper's.

| Parameter | Code | Shape | Interpretation |
|---|---|---|---|
| `z[i]` | `fit.z` | vector of length *D*, one per outlet | Ideological position of outlet *i*. Has no standalone direction — its sign only becomes meaningful in combination with `a[j]`. |
| `a[j]` | `fit.a` | vector of length *D*, one per subject | Ideological position of subject *j*. If `z[i] · a[j] > 0` the outlet is aligned with the subject and leans positive; if `< 0`, negative. |
| `b[j]` | `fit.b` | scalar, one per subject | Context: how favourably subject *j* is covered by every outlet alike. |
| `v[i]` | `fit.v` | scalar, one per outlet | Tone: how positive outlet *i* is with every subject alike (a sensationalist or denunciatory style). |
| `ξ0` | `fit.xi0` | scalar | Global logit of the evaluative (non-neutral) share. |
| `u[i]` | `fit.u` | scalar, one per outlet | Valence propensity. **High `u` means more evaluative, i.e. fewer neutrals.** Net of `t`, so not the ranking of raw neutral shares. |
| `t[j]` | `fit.t` | scalar, one per subject | Valence the subject draws. |

*D* is the number of latent dimensions (`n_dimensions`); each dimension couples `z[i,d]` only with `a[j,d]`.

`q` is a clean positive-vs-negative log-odds: it is fitted on evaluative mentions only, so it does not depend on how many neutral mentions there are — nor on the threshold the sentiment classifier uses for neutrality.

### Estimation

`fit` maximises a **penalised log-likelihood**: a Gaussian prior of standard deviation 1 (an L2 penalty) on every parameter except `ξ0`, using SciPy's **L-BFGS-B** with an analytical gradient and box constraints `[-5, 5]`.  The two parts share no parameters, so they are maximised separately:

- **Sign part** (`z`, `a`, `b`, `v`) — non-convex, so the solver can settle into different local minima depending on its initialisation.  `n_restarts` runs several independent restarts and keeps the best; `fit.losses` reports every restart's final loss, which tells you whether they agreed.
- **Evaluative part** (`ξ0`, `u`, `t`) — concave, so one run suffices.

`prior_scale=σ` changes the width of the prior and `prior_scale=None` makes it flat (bounded only by the box); the paper uses these only for the sensitivity analysis.  With a flat prior, cells with no mentions of one sign push `q` to the box bounds.

With `k <= D + 1` subjects the sign part is saturated — as many parameters as cells — so the tone `v` cannot be told apart from the rest; pass `outlet_tone=False` to drop it.

`neutral=False` ignores the neutral mentions: only the sign part is fitted, and `xi0`, `u` and `t` come back as `None`.  Since the two parts share no parameters, `z`, `a`, `b` and `v` are the same as in the full fit; only the likelihood, the BIC and the evaluative quantities change.

### What the model does and does not pin down

`q` and `ξ` are what the data determine.  How they split into parameters is fixed by conventions, which `fit` applies after optimising — picking one representative of each equivalence class while leaving every `q_ij` and `ξ_ij` untouched.

For `z`, `a` and `b` the likelihood is invariant under the whole affine group

```
z → A(z − c)        a → A⁻ᵀa        b → b + cᵀa
```

for any invertible `A` — that is `D² + D` free parameters. The L2 penalty is *not* invariant under a general `A`, and removes almost all of it, but it **is** invariant under orthogonal `A`. What stays undetermined is therefore exactly **`O(D)`: rotations and reflections**. For `D = 1` that is just the sign; for `D = 2` it is a rotation plus reflections.  The tone adds two more symmetries (`a → a + g, v → v − z·g` and `v → v + h, b → b − h`), and the evaluative part has the additive ones `u → u + h, ξ0 → ξ0 − h` (likewise `t`).

The conventions:

| | |
|---|---|
| `sum(z) = 0` along each dimension | the shift absorbed into `b` |
| `sum(a) = 0` along each dimension | the shift absorbed into `v` |
| `sum(v) = 0` | the level absorbed into `b` |
| `sum(u) = sum(t) = 0` | the levels absorbed into `ξ0` |
| `z` rotated to its principal axes | `zᵀz` diagonal, entries in decreasing order |
| `sum(z²) = 1` over all dimensions | one global factor, absorbed into `a` |
| reflections fixed | dimension 1 by `sign_reference_outlet`, the rest by their largest component |

With the three centrings, the split of `q` is a two-way analysis of variance: `b[j]` is the average of `q_ij` over outlets (context), `v[i]` the average over subjects of `q_ij − b[j]` (tone), and `z[i] · a[j]` what is left, with zero row and column means (alignment).  "Average" means over the outlets and subjects in the sample, so `b` and `v` depend on the sample, like the scale of `z` (see [Comparing two fits](#comparing-two-fits)).  The same holds for `ξ`, with `ξ0` the grand mean and `u`, `t` the row and column deviations.

The scale is one global factor rather than one per column on purpose: the *ratios* between the eigenvalues of `zᵀz` are rotation-invariant, hence identified, and say how much each dimension carries. Normalising each column separately would destroy them.

Two things worth knowing:

- This is unit **norm**, not unit variance. With zero mean the two are mutually exclusive — `sum(z²) = m · var(z)` — so `var(z) = 1/m` and `a` is `√m` times larger than under unit variance.
- Canonicalization runs *after* the optimisation, so it is purely a change of representation. The `[-5, 5]` box constrains the raw parameter vector, not the reported `a`. It also means the reported sign-part parameters are no longer at the penalised optimum, which is why `loss_sign` cannot be recomputed from them — use `log_likelihood` for that (see below).  The evaluative part is not affected: `ξ0` is unpenalised, so the penalised optimum already satisfies `sum(u) = sum(t) = 0`.

**With `D > 1`, do not read the orthogonality as a finding.** The dimensions come out uncorrelated because the coordinates were chosen that way, not because the data say so. The correlation between dimensions is not observable at all: the same mention counts, byte for byte, are generated by a parametrisation with `corr(z₁,z₂) = +0.914` and by its orthogonal rotation with `corr = 0.000`. No estimator can tell them apart, with or without regularisation — and note the regularisation is what *narrows* the ambiguity from `D²+D` parameters down to `O(D)`, not what causes it.

What **is** identified in `D > 1`: the eigenvalues of `zᵀz`, the subspace `z` spans, and every `q_ij`. If you need an orientation with substantive meaning, the rotational symmetry has to be broken from outside the model — anchor subjects defining the axes, a simple-structure criterion such as varimax, or a penalty that is not rotation-invariant (L1 on `a`).

### Three numbers, three meanings

| Attribute | What it is | Reproducible from the reported parameters? |
|---|---|---|
| `fit.loss_sign`, `fit.loss_evaluative` | negative **penalised** log-likelihood of each part at the optimiser's solution | no — canonicalization changes the penalty term |
| `fit.log_likelihood` | **unpenalised** log-likelihood, `log_likelihood_sign + log_likelihood_evaluative` | yes, and it is gauge-invariant |
| `fit.bic` | model-selection criterion, computed from the two losses | — |

`log_likelihood` depends on the parameters only through `q` and `ξ`, so canonicalizing, rotating or reflecting leaves it unchanged. It is the number to quote alongside published parameters.

### Why two parts

A single three-category multinomial, `P(c) ∝ exp(q c)` with `c = −1, 0, +1`, is the special case `v = 0`, `ξ_ij = log(2 cosh q_ij)`.  It caps the neutral share at `1 / (e^q + 1 + e^-q) ≤ 1/3`, and an outlet that writes descriptively has a small net sentiment, so its `q` — and hence its `z` — is pulled towards zero even when its positive/negative ratio is lopsided: `z` mixes *how biased* an outlet is with *how opinionated* its style is.  On synthetic data with 64% neutral mentions (30 outlets, 5 subjects, ~150 mentions per cell), the two-part model without tone recovered `z` with correlation 0.993 against the truth; the single multinomial reached 0.848, and its log-likelihood was lower by ~7360.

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

One row per sentiment.

```
outlet,subject,mention_type,amount_of_mentions
Reuters,Economy,positive,12
Reuters,Economy,negative,3
FoxNews,Economy,negative,9
FoxNews,Politics,positive,7
```

The JSON equivalent wraps the same records in a `data` key (a bare list of records is also accepted); `data/DataSample/input.json` is a complete example:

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

# Using the package

## Install

This installs the model and its three dependencies — numpy, scipy and pandas:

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

tensor = sb.read_json("data/DataSample/input.json")   # or read_csv(...), or a DataFrame
fit = sb.fit(tensor, n_dimensions=1, n_restarts=10, seed=0)

fit.outlets             # z, v and u, one row per outlet
fit.subjects            # a, b and t, one row per subject
fit.xi0
fit.log_odds()          # q_ij, outlets × subjects
fit.neutral_fraction()  # fitted P(neutral), outlets × subjects
fit.log_likelihood, fit.bic
print(fit.summary())
```

`fit` accepts anything `to_tensor` understands: a `MentionTensor`, a wide or long DataFrame, a raw `(m, k, 3)` array, or a list of mention records.  `sign_reference_outlet` names the outlet whose `z` (first dimension) is made positive.

## Generating synthetic data

The generative direction is a first-class part of the package — simulate with known parameters, fit, and check how well they are recovered:

```python
import numpy as np, sentiment_bias as sb
from scipy.stats import spearmanr

rng = np.random.default_rng(0)
m, k = 30, 5                                   # outlets, subjects
z = np.linspace(-2, 2, m)
a = np.array([1.0, -1.0, 0.5, -0.5, 0.0])
b = rng.normal(0, 0.3, k)
v = rng.permutation(np.linspace(-0.5, 0.5, m))
u = np.linspace(-1, 1, m)
t = np.linspace(-0.5, 0.5, k)

tensor = sb.simulate(z, a, b, -0.5, u, t, v=v, n_mentions="poisson", mean_mentions=150, seed=1)
fit = sb.fit(tensor, n_restarts=5, seed=1)

abs(spearmanr(z, fit.z["dim_1"]).statistic)    # ≈ 0.996
```

The fourth argument of `simulate` is `ξ0`; leave out `v` to simulate without tone.  `n_mentions` takes three forms:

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

## What the package exports

| Name | Purpose |
|---|---|
| `fit` | Estimate the model from mention counts |
| `simulate` | Draw synthetic counts from known parameters |
| `thin` | Subsample counts |
| `BiasFit` | Fitted parameters and diagnostics |
| `MentionTensor` | The `(m, k, 3)` count container |
| `to_tensor`, `from_wide`, `from_long`, `from_records`, `from_array` | Build a tensor from any input shape |
| `read_csv`, `read_json` | Load counts from disk |
| `model` | Likelihoods, gradients and canonicalization of the two parts of the model |

---

# Reproducing the paper's figures

`script/` holds one script per analysis of the paper.  They need matplotlib on top of the package:

```bash
pip install -e ".[scripts]"
```

and read the data in `data/`:

| Folder | Content |
|---|---|
| `data/DataUS/mentions<year>.csv` | United States, 2016, 2020 and 2024: mentions of the presidential and vice-presidential candidates per Facebook page, one row per (outlet, candidate) pair |
| `data/DataUS/data<year>.csv` | the original US files: the same counts, one row per outlet, plus the Media Bias / Fact Check rating of each outlet |
| `data/DataArg/*.json` | Argentina, 2023: primaries (`primary.json`), general election (`general.json`) and runoff (`runoff.json`) |
| `data/DataSample/input.json` | a small example in the long JSON layout |

Every mention file loads directly into the package:

```python
import sentiment_bias as sb

tensor = sb.read_csv("data/DataUS/mentions2024.csv")   # columns outlet, subject, negative, neutral, positive
tensor = sb.read_json("data/DataArg/general.json")     # long layout, one record per sentiment
result = sb.fit(tensor)
```

`mentions<year>.csv` is derived from `data<year>.csv` by `script/us_mentions.py`, which leaves the originals untouched.

Run them from the repository root.  Every output goes to `script/output/` (not versioned):

| Script | What it produces |
|---|---|
| `us_mentions.py` | United States: regenerates `data/DataUS/mentions<year>.csv` from the original files |
| `us_analysis.py` | United States: fitted parameters, Figs. 2–3 and the outlet, candidate, alignment and validation figures of the SM |
| `us_robustness.py` | United States: robustness to subsampling (SM) |
| `us_prior_sensitivity.py` | United States: sensitivity to the width of the Gaussian prior (SM) |
| `arg_analysis.py` | Argentina: fitted parameters and figures for the three elections; **run before the other `arg_*` scripts** |
| `arg_figure_validation.py` | Argentina: validation figure of the main text |
| `arg_dimensions.py` | Argentina: how many latent dimensions the data support |
| `arg_robustness.py` | Argentina: robustness of the 2D fit to subsampling |
| `arg_sankey.py`, `arg_support.py` | Argentina: favoured candidate and media support across rounds |
| `synthetic_recovery.py` | Appendix A: parameter recovery from synthetic data |
| `figure1_schema.py`, `figure1_model.py` | Fig. 1: schematic of the model |
| `sentiment_validation.py` | SM: confusion matrices of the sentiment classifiers |
| `export_png.py`, `export_html.py` | PNG copies of every PDF figure and HTML copies of the Markdown summaries |

```bash
python script/us_analysis.py
python script/arg_analysis.py
```

Each script documents its options in its docstring (`python script/<name>.py --help`).  The export scripts use `pdftoppm` (poppler) and `pandoc`, which must be on the `PATH`.

---

# Development

## Install

```bash
pip install -e ".[dev,scripts]"   # package + pytest + matplotlib
```

## Tests

```bash
pytest
pytest -m "not slow"              # skip the end-to-end recovery tests
```

Tests that exercise `fit` mock the solver rather than optimising, so the suite stays fast and deterministic.  The end-to-end recovery tests that do run the optimiser are marked `slow`.

## Project structure

```
.
├── pyproject.toml
├── data/
│   ├── DataSample/input.json     # sample input, long JSON layout
│   ├── DataUS/                   # United States, 2016–2024
│   └── DataArg/                  # Argentina, 2023
├── src/sentiment_bias/
│   ├── model.py                  # likelihoods, gradients, BIC, canonicalization
│   ├── data.py                   # MentionTensor, conversions, loaders
│   ├── results.py                # BiasFit
│   ├── estimate.py               # fit()
│   └── simulate.py               # simulate(), thin()
├── script/                       # reproduces the figures of the paper
└── tests/
```
