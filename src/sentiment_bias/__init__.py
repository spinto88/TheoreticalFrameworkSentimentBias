"""
Latent sentiment bias in media coverage.

Given mention counts broken down by (outlet, subject, sentiment polarity),
this package fits the model of the paper by maximum penalised likelihood.
Each mention of subject *j* by outlet *i* is evaluative (positive or
negative) or neutral, and, if evaluative, positive or negative::

    P(evaluative)            = expit(xi_ij)     xi_ij = xi0 + u[i] + t[j]
    P(positive | evaluative) = expit(2 q_ij)    q_ij  = dot(z[i], a[j]) + b[j] + v[i]

``z[i]`` and ``a[j]`` are the ideological positions of outlets and subjects
(vectors of length D), ``b[j]`` the context of each subject, ``v[i]`` the
tone of each outlet, and ``u[i]``, ``t[j]`` the propensity to evaluative
rather than neutral mentions. See ``sentiment_bias.model_neutral``.

Fitting::

    import sentiment_bias as sb

    tensor = sb.read_json("mentions.json")
    fit = sb.fit_neutral(tensor, n_dimensions=1, n_restarts=10, seed=0)
    fit.outlets    # z, v and u, one row per outlet
    fit.subjects   # a, b and t, one row per subject

Simulating::

    tensor = sb.simulate_neutral(z, a, b, xi0, u, t, v=v, n_mentions=100, seed=0)
    reduced = sb.thin(tensor, fraction=0.5, seed=0)

The original model of a single three-category multinomial (no tone, neutral
share capped at 1/3) is kept as ``fit`` / ``simulate`` / ``BiasFit``; see
``sentiment_bias.model``.
"""

from sentiment_bias import model, model_neutral
from sentiment_bias.data import (
    SENTIMENTS,
    MentionTensor,
    from_array,
    from_long,
    from_records,
    from_wide,
    read_csv,
    read_json,
    to_tensor,
)
from sentiment_bias.estimate import fit, fit_neutral
from sentiment_bias.results import BiasFit, NeutralFit
from sentiment_bias.simulate import simulate, simulate_neutral, thin

__version__ = "0.1.0"

__all__ = [
    "BiasFit",
    "MentionTensor",
    "NeutralFit",
    "SENTIMENTS",
    "__version__",
    "fit",
    "fit_neutral",
    "from_array",
    "from_long",
    "from_records",
    "from_wide",
    "model",
    "model_neutral",
    "read_csv",
    "read_json",
    "simulate",
    "simulate_neutral",
    "thin",
    "to_tensor",
]
