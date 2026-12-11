"""
The model of the paper: likelihood, gradient and parameter algebra.

Pure NumPy — no pandas, no Pydantic, no I/O. This is the only module that
needs to be read to verify the mathematics of the model of the paper (with
the parameter algebra and gauge it reuses from :mod:`sentiment_bias.model`).
The derivation is in the paper's Model section; ``xi`` here is the paper's
ξ.

Why a second parameter: in the original model ``P(c) ∝ exp(q c)`` the
neutral share is capped at ``P(0) <= 1/3``, so a cell with mostly
descriptive coverage is misspecified and its ``q`` is pulled towards zero —
``z`` ends up mixing *how biased* an outlet is with *how opinionated* its
style is. Adding the second-moment constraint gives

    P(c) ∝ exp(q c + lambda (1 - c^2))

and the reparametrisation ``xi = log(2 cosh q) - lambda`` (ξ in the paper)
factorises the partition function, splitting each cell into two independent
binomials:

    n_eval ~ Bin(n,      pi)   pi = expit(xi)          evaluative vs. neutral
    n_pos  ~ Bin(n_eval, p)    p  = expit(2 q)         sign, given evaluative

with ``n_eval = n_pos + n_neg``. The two blocks share no parameters:

  - **sign block**, ``q_ij = dot(z[i], a[j]) + b[j]`` — exactly the
    functional form, flat layout and penalty of :mod:`sentiment_bias.model`,
    so it inherits the same symmetry group and the same
    :func:`sentiment_bias.model.canonicalize`;
  - **evaluative block**, ``xi_ij = xi0 + u[i] + t[j]`` — ``u[i]`` is the
    outlet's evaluative propensity (high ``u`` means *fewer* neutrals) and
    ``t[j]`` the evaluative charge the subject draws.

Log-likelihoods, both omitting the multinomial coefficient exactly as
:func:`sentiment_bias.model.log_likelihood` does, so the totals of the two
models are on the same scale and can be compared on the same data::

    l_sign = sum_ij [ q s - n_eval log(2 cosh q) ]          s = n_pos - n_neg
    l_eval = sum_ij [ n_eval xi - n log(1 + exp(xi)) ]

Setting ``xi = log(2 cosh q)`` (i.e. ``lambda = 0``) recovers the original
model's likelihood exactly.

The sign block carries an outlet tone ``v[i]`` (optional at this level;
:func:`sentiment_bias.fit_neutral` includes it by default)::

    q_ij = dot(z[i], a[j]) + b[j] + v[i]

capturing an outlet that is more positive or negative with every subject
alike (a sensationalist or denunciatory style), so that ``z`` measures only
how differently an outlet treats the subjects. It adds one symmetry, ``a ->
a + g``, ``v -> v - z.g``, fixed by ``sum_j a[j] == 0``; see
:func:`canonicalize_tone`. With ``k <= D + 1`` subjects the sign block
becomes saturated (one parameter per cell and outlet).

Flat layouts: the sign block uses ``x = [z (m*D), a (k*D), b (k)]`` as in
:mod:`sentiment_bias.model`, followed by ``v (m)`` when the outlet tone is
included; the evaluative block uses ``y = [xi0, u (m), t (k)]``.
"""

import numpy as np
from numpy.typing import NDArray

from sentiment_bias import model

__all__ = [
    "pack_sign",
    "unpack_sign",
    "sign_log_odds",
    "canonicalize_tone",
    "pack_evaluative",
    "unpack_evaluative",
    "evaluative_logit",
    "sign_log_likelihood",
    "negative_sign_log_likelihood",
    "grad_negative_sign_log_likelihood",
    "evaluative_log_likelihood",
    "negative_evaluative_log_likelihood",
    "grad_negative_evaluative_log_likelihood",
    "log_likelihood",
    "probabilities",
    "canonicalize_evaluative",
]


def _cell_statistics(
    counts: NDArray[np.int_],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(s, n_eval, n)``, each of shape ``(m, k)``.

    Index order of the last axis follows ``SENTIMENTS``: negative, neutral,
    positive.
    """
    counts = counts.astype(np.float64)
    s = counts[..., 2] - counts[..., 0]
    n_eval = counts[..., 2] + counts[..., 0]
    n = counts.sum(axis=-1)
    return s, n_eval, n


def pack_sign(
    z: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    v: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Flatten the sign block's ``(z, a, b)``, plus ``v`` if given."""
    x = model.pack(z, a, b)
    return x if v is None else np.concatenate([x, np.ravel(v)])


def unpack_sign(
    x: NDArray[np.float64],
    n_outlets: int,
    n_subjects: int,
    n_dimensions: int = 1,
    outlet_tone: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Split the sign block's vector into ``(z, a, b, v)``.

    Without the outlet tone ``v`` is returned as zeros, so ``q`` can always
    be computed as ``sign_log_odds(z, a, b, v)``.
    """
    if outlet_tone:
        z, a, b = model.unpack(x[:-n_outlets], n_outlets, n_subjects, n_dimensions)
        return z, a, b, x[-n_outlets:]
    z, a, b = model.unpack(x, n_outlets, n_subjects, n_dimensions)
    return z, a, b, np.zeros(n_outlets)


def sign_log_odds(
    z: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    v: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """``q_ij = dot(z[i], a[j]) + b[j] (+ v[i])``, shape ``(m, k)``."""
    q = model.log_odds(z, a, b)
    return q if v is None else q + np.asarray(v)[:, None]


def canonicalize_tone(
    z: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    v: NDArray[np.float64],
    sign_reference_idx: int = 0,
    sign_reference_positive: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Canonical gauge for the sign block with an outlet tone.

    Every ``q_ij`` is left unchanged. On top of the symmetries handled by
    :func:`sentiment_bias.model.canonicalize`, the tone adds two:

    - ``a[j] -> a[j] + g``, ``v[i] -> v[i] - dot(z[i], g)``: fixed by
      ``sum_j a[j] == 0`` (per dimension);
    - ``v[i] -> v[i] + d``, ``b[j] -> b[j] - d``: fixed by ``sum_i v[i] == 0``.

    Then ``b[j]`` is still the average of ``q_ij`` over outlets, and ``v[i]``
    is the average over subjects of ``q_ij - b[j]``: how much more positive
    outlet *i* is than average, with every subject alike. The remaining
    steps (principal axes, unit norm, reflections) are those of
    :func:`sentiment_bias.model.canonicalize`, which preserve both sums.

    Returns:
        The canonicalized ``(z, a, b, v)``.
    """
    centre = z.mean(axis=0)
    z = z - centre
    b = b + a @ centre
    shift = a.mean(axis=0)
    a = a - shift
    v = v + z @ shift
    level = float(np.mean(v))
    v = v - level
    b = b + level
    z, a, b = model.canonicalize(
        z, a, b, sign_reference_idx=sign_reference_idx, sign_reference_positive=sign_reference_positive,
    )
    return z, a, b, v


def pack_evaluative(
    xi0: float,
    u: NDArray[np.float64],
    t: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Flatten ``(xi0, u, t)`` into the evaluative block's vector.

    Args:
        xi0: Global evaluative logit.
        u: Outlet evaluative propensity, shape ``(m,)``.
        t: Subject evaluative charge, shape ``(k,)``.

    Returns:
        Flat vector of length ``1 + m + k``.
    """
    return np.concatenate([[float(xi0)], np.ravel(u), np.ravel(t)])


def unpack_evaluative(
    y: NDArray[np.float64],
    n_outlets: int,
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """Split the evaluative block's vector back into ``(xi0, u, t)``.

    Args:
        y: Flat vector of length ``1 + m + k``.
        n_outlets: Number of outlets *m*.

    Returns:
        ``(xi0, u, t)`` with ``u`` of shape ``(m,)`` and ``t`` of
        shape ``(k,)``.
    """
    return float(y[0]), y[1:1 + n_outlets], y[1 + n_outlets:]


def evaluative_logit(
    xi0: float,
    u: NDArray[np.float64],
    t: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute ``xi_ij = xi0 + u[i] + t[j]``, the logit of P(evaluative).

    Args:
        xi0: Global evaluative logit.
        u: Outlet evaluative propensity, shape ``(m,)``.
        t: Subject evaluative charge, shape ``(k,)``.

    Returns:
        Array of shape ``(m, k)``. The neutral share of cell ``(i, j)`` is
        ``1 / (1 + exp(xi_ij))``.
    """
    return xi0 + np.asarray(u)[:, None] + np.asarray(t)[None, :]


# --------------------------------------------------------------------------
# Sign block
# --------------------------------------------------------------------------


def _precision(prior_scale: float | None) -> float:
    """Weight ``1 / sigma**2`` of the L2 penalty; ``None`` is a flat prior."""
    if prior_scale is None:
        return 0.0
    if prior_scale <= 0:
        raise ValueError(f"prior_scale must be > 0 or None, got {prior_scale}")
    return 1.0 / prior_scale ** 2


def sign_log_likelihood(
    x: NDArray[np.float64],
    counts: NDArray[np.int_],
    n_dimensions: int = 1,
    outlet_tone: bool = False,
    prior_scale: float | None = 1.0,
    *,
    penalized: bool = True,
) -> float:
    """Log-likelihood of the sign block, ``sum[q s - n_eval log(2 cosh q)]``.

    Neutral mentions do not enter: a cell with no evaluative mentions
    contributes nothing, rather than being treated as ``q = 0``.

    Args:
        x: Flat parameter vector ``[z, a, b]`` of length ``(m + k) * D + k``,
            followed by ``v`` (length ``m``) if ``outlet_tone``.
        counts: Mention counts, shape ``(m, k, 3)``.
        n_dimensions: Number of latent dimensions D.
        outlet_tone: Whether ``x`` includes the outlet tone ``v``.
        prior_scale: Standard deviation ``sigma`` of the Gaussian prior on
            every scalar of ``x``; the penalty is ``0.5 * sum(x**2) /
            sigma**2``. ``None`` is a flat prior (no penalty).
        penalized: Whether to subtract the L2 penalty. With the default
            ``prior_scale=1`` it is the same as
            :func:`sentiment_bias.model.log_likelihood`. The unpenalised
            value depends on the parameters only through ``q``.

    Returns:
        The log-likelihood (higher is better).
    """
    m, k = counts.shape[0], counts.shape[1]
    z, a, b, v = unpack_sign(x, m, k, n_dimensions, outlet_tone)
    s, n_eval, _ = _cell_statistics(counts)
    q = sign_log_odds(z, a, b, v)

    logl = float(np.sum(q * s - n_eval * np.logaddexp(q, -q)))
    if penalized:
        logl -= 0.5 * _precision(prior_scale) * float(np.sum(x ** 2))
    return logl


def negative_sign_log_likelihood(
    x: NDArray[np.float64],
    counts: NDArray[np.int_],
    n_dimensions: int = 1,
    outlet_tone: bool = False,
    prior_scale: float | None = 1.0,
) -> float:
    """Return ``-sign_log_likelihood(x, counts, n_dimensions, outlet_tone, prior_scale)``, penalised."""
    return -sign_log_likelihood(x, counts, n_dimensions, outlet_tone, prior_scale)


def grad_negative_sign_log_likelihood(
    x: NDArray[np.float64],
    counts: NDArray[np.int_],
    n_dimensions: int = 1,
    outlet_tone: bool = False,
    prior_scale: float | None = 1.0,
) -> NDArray[np.float64]:
    """Gradient of the negative penalised sign log-likelihood.

    With the residual ``r_ij = s_ij - n_eval_ij * tanh(q_ij)`` and
    ``prior_scale=1`` (otherwise the penalty terms are divided by
    ``sigma**2``):

    - ``dL/dz[i] = sum_j r_ij a[j] - z[i]``
    - ``dL/da[j] = sum_i r_ij z[i] - a[j]``
    - ``dL/db[j] = sum_i r_ij      - b[j]``
    - ``dL/dc[i] = sum_j r_ij      - v[i]``   (with the outlet tone)

    Args:
        x: Flat parameter vector ``[z, a, b]``, plus ``v`` if ``outlet_tone``.
        counts: Mention counts, shape ``(m, k, 3)``.
        n_dimensions: Number of latent dimensions D.
        outlet_tone: Whether ``x`` includes the outlet tone ``v``.
        prior_scale: Standard deviation of the Gaussian prior, ``None`` for flat.

    Returns:
        Gradient vector, same length as ``x``.
    """
    m, k = counts.shape[0], counts.shape[1]
    z, a, b, v = unpack_sign(x, m, k, n_dimensions, outlet_tone)
    s, n_eval, _ = _cell_statistics(counts)
    r = s - n_eval * np.tanh(sign_log_odds(z, a, b, v))

    grad = pack_sign(r @ a, r.T @ z, r.sum(axis=0), r.sum(axis=1) if outlet_tone else None) - _precision(prior_scale) * x
    return -grad


# --------------------------------------------------------------------------
# Evaluative block
# --------------------------------------------------------------------------


def evaluative_log_likelihood(
    y: NDArray[np.float64],
    counts: NDArray[np.int_],
    prior_scale: float | None = 1.0,
    *,
    penalized: bool = True,
) -> float:
    """Log-likelihood of the evaluative block, ``sum[n_eval xi - n log(1+e^xi)]``.

    The sign of the evaluative mentions does not enter.

    Args:
        y: Flat vector ``[xi0, u, t]`` of length ``1 + m + k``.
        counts: Mention counts, shape ``(m, k, 3)``.
        prior_scale: Standard deviation ``sigma`` of the Gaussian prior on
            ``u`` and ``t``; ``None`` is a flat prior.
        penalized: Whether to subtract ``0.5 * (sum(u**2) + sum(t**2)) /
            sigma**2``.
            ``xi0`` is deliberately left unpenalised: then the
            optimality condition for ``xi0`` forces ``sum(u) ==
            sum(t) == 0`` at the optimum, so the penalised optimum is
            already in the canonical gauge.

    Returns:
        The log-likelihood (higher is better).
    """
    m = counts.shape[0]
    xi0, u, t = unpack_evaluative(y, m)
    _, n_eval, n = _cell_statistics(counts)
    xi = evaluative_logit(xi0, u, t)

    logl = float(np.sum(n_eval * xi - n * np.logaddexp(0.0, xi)))
    if penalized:
        logl -= 0.5 * _precision(prior_scale) * float(np.sum(u ** 2) + np.sum(t ** 2))
    return logl


def negative_evaluative_log_likelihood(
    y: NDArray[np.float64],
    counts: NDArray[np.int_],
    prior_scale: float | None = 1.0,
) -> float:
    """Return ``-evaluative_log_likelihood(y, counts, prior_scale)``, penalised."""
    return -evaluative_log_likelihood(y, counts, prior_scale)


def grad_negative_evaluative_log_likelihood(
    y: NDArray[np.float64],
    counts: NDArray[np.int_],
    prior_scale: float | None = 1.0,
) -> NDArray[np.float64]:
    """Gradient of the negative penalised evaluative log-likelihood.

    With the residual ``r_ij = n_eval_ij - n_ij * expit(xi_ij)`` and
    ``prior_scale=1`` (otherwise ``u`` and ``t`` are divided by
    ``sigma**2``):

    - ``dL/deta0 = sum_ij r_ij``
    - ``dL/du[i]    = sum_j  r_ij - u[i]``
    - ``dL/dt[j]    = sum_i  r_ij - t[j]``

    Args:
        y: Flat vector ``[xi0, u, t]``.
        counts: Mention counts, shape ``(m, k, 3)``.
        prior_scale: Standard deviation of the Gaussian prior, ``None`` for flat.

    Returns:
        Gradient vector, same length as ``y``.
    """
    m = counts.shape[0]
    xi0, u, t = unpack_evaluative(y, m)
    _, n_eval, n = _cell_statistics(counts)
    xi = evaluative_logit(xi0, u, t)
    r = n_eval - n / (1.0 + np.exp(-xi))

    w = _precision(prior_scale)
    grad = pack_evaluative(r.sum(), r.sum(axis=1) - w * u, r.sum(axis=0) - w * t)
    return -grad


# --------------------------------------------------------------------------
# Both blocks
# --------------------------------------------------------------------------


def log_likelihood(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    counts: NDArray[np.int_],
    n_dimensions: int = 1,
    outlet_tone: bool = False,
) -> float:
    """Unpenalised log-likelihood of the full model, ``l_sign + l_eval``.

    Depends on the parameters only through ``q`` and ``xi``, hence is
    invariant under every reparametrisation the model admits, and is on the
    same scale as ``sentiment_bias.model.log_likelihood(..., penalized=False)``.
    """
    return (
        sign_log_likelihood(x, counts, n_dimensions, outlet_tone, penalized=False)
        + evaluative_log_likelihood(y, counts, penalized=False)
    )


def probabilities(
    q: NDArray[np.float64],
    xi: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Category probabilities for every cell.

    ``P(+-1) = pi * expit(+-2q)`` and ``P(0) = 1 - pi``, with
    ``pi = expit(xi)``.

    Args:
        q: Sign log-odds, shape ``(m, k)``.
        xi: Evaluative logits, shape ``(m, k)``.

    Returns:
        Array of shape ``(m, k, 3)`` ordered (negative, neutral, positive),
        summing to one along the last axis.
    """
    pi = 1.0 / (1.0 + np.exp(-xi))
    p_pos = 1.0 / (1.0 + np.exp(-2.0 * q))
    return np.stack([pi * (1.0 - p_pos), 1.0 - pi, pi * p_pos], axis=-1)


def canonicalize_evaluative(
    xi0: float,
    u: NDArray[np.float64],
    t: NDArray[np.float64],
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """Fix the evaluative block's gauge: ``sum(u) == sum(t) == 0``.

    The likelihood is invariant under ``u -> u + d, xi0 -> xi0 - d``
    and likewise for ``t``. This centres both and absorbs the means into
    ``xi0``, leaving every ``xi_ij`` unchanged. Unlike
    :func:`sentiment_bias.model.canonicalize` it does not move the solution
    off the penalised optimum, which already satisfies these constraints.

    Returns:
        The centred ``(xi0, u, t)``.
    """
    u_mean, t_mean = float(np.mean(u)), float(np.mean(t))
    return float(xi0) + u_mean + t_mean, u - u_mean, t - t_mean
