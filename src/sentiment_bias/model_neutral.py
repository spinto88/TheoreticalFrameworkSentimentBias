"""
Neutral-aware bias model: likelihood, gradient and parameter algebra.

Pure NumPy — no pandas, no Pydantic, no I/O. This is the counterpart of
:mod:`sentiment_bias.model` for the extension that models neutral mentions
explicitly, and the only module that needs to be read to verify its
mathematics. The derivation is in ``neutros_extension.md``.

Why a second parameter: in the original model ``P(c) ∝ exp(q c)`` the
neutral share is capped at ``P(0) <= 1/3``, so a cell with mostly
descriptive coverage is misspecified and its ``q`` is pulled towards zero —
``z`` ends up mixing *how biased* an outlet is with *how opinionated* its
style is. Adding the second-moment constraint gives

    P(c) ∝ exp(q c + lambda (1 - c^2))

and the reparametrisation ``lt = log(2 cosh q) - lambda`` (written λ̃ in the
notes) factorises the partition function, splitting each cell into two
independent binomials:

    n_eval ~ Bin(n,      pi)   pi = expit(lt)          evaluative vs. neutral
    n_pos  ~ Bin(n_eval, p)    p  = expit(2 q)         sign, given evaluative

with ``n_eval = n_pos + n_neg``. The two blocks share no parameters:

  - **sign block**, ``q_ij = dot(z[i], a[j]) + b[j]`` — exactly the
    functional form, flat layout and penalty of :mod:`sentiment_bias.model`,
    so it inherits the same symmetry group and the same
    :func:`sentiment_bias.model.canonicalize`;
  - **evaluative block**, ``lt_ij = lambda0 + u[i] + t[j]`` — ``u[i]`` is the
    outlet's evaluative propensity (high ``u`` means *fewer* neutrals) and
    ``t[j]`` the evaluative charge the subject draws.

Log-likelihoods, both omitting the multinomial coefficient exactly as
:func:`sentiment_bias.model.log_likelihood` does, so the totals of the two
models are on the same scale and can be compared on the same data::

    l_sign = sum_ij [ q s - n_eval log(2 cosh q) ]          s = n_pos - n_neg
    l_eval = sum_ij [ n_eval lt - n log(1 + exp(lt)) ]

Setting ``lt = log(2 cosh q)`` (i.e. ``lambda = 0``) recovers the original
model's likelihood exactly.

Flat layouts: the sign block uses ``x = [z (m*D), a (k*D), b (k)]`` as in
:mod:`sentiment_bias.model`; the evaluative block uses
``y = [lambda0, u (m), t (k)]``.
"""

import numpy as np
from numpy.typing import NDArray

from sentiment_bias import model

__all__ = [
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
    c = counts.astype(np.float64)
    s = c[..., 2] - c[..., 0]
    n_eval = c[..., 2] + c[..., 0]
    n = c.sum(axis=-1)
    return s, n_eval, n


def pack_evaluative(
    lambda0: float,
    u: NDArray[np.float64],
    t: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Flatten ``(lambda0, u, t)`` into the evaluative block's vector.

    Args:
        lambda0: Global evaluative logit.
        u: Outlet evaluative propensity, shape ``(m,)``.
        t: Subject evaluative charge, shape ``(k,)``.

    Returns:
        Flat vector of length ``1 + m + k``.
    """
    return np.concatenate([[float(lambda0)], np.ravel(u), np.ravel(t)])


def unpack_evaluative(
    y: NDArray[np.float64],
    n_outlets: int,
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """Split the evaluative block's vector back into ``(lambda0, u, t)``.

    Args:
        y: Flat vector of length ``1 + m + k``.
        n_outlets: Number of outlets *m*.

    Returns:
        ``(lambda0, u, t)`` with ``u`` of shape ``(m,)`` and ``t`` of
        shape ``(k,)``.
    """
    return float(y[0]), y[1:1 + n_outlets], y[1 + n_outlets:]


def evaluative_logit(
    lambda0: float,
    u: NDArray[np.float64],
    t: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute ``lt_ij = lambda0 + u[i] + t[j]``, the logit of P(evaluative).

    Args:
        lambda0: Global evaluative logit.
        u: Outlet evaluative propensity, shape ``(m,)``.
        t: Subject evaluative charge, shape ``(k,)``.

    Returns:
        Array of shape ``(m, k)``. The neutral share of cell ``(i, j)`` is
        ``1 / (1 + exp(lt_ij))``.
    """
    return lambda0 + np.asarray(u)[:, None] + np.asarray(t)[None, :]


# --------------------------------------------------------------------------
# Sign block
# --------------------------------------------------------------------------


def sign_log_likelihood(
    x: NDArray[np.float64],
    counts: NDArray[np.int_],
    n_dimensions: int = 1,
    *,
    penalized: bool = True,
) -> float:
    """Log-likelihood of the sign block, ``sum[q s - n_eval log(2 cosh q)]``.

    Neutral mentions do not enter: a cell with no evaluative mentions
    contributes nothing, rather than being treated as ``q = 0``.

    Args:
        x: Flat parameter vector ``[z, a, b]`` of length ``(m + k) * D + k``.
        counts: Mention counts, shape ``(m, k, 3)``.
        n_dimensions: Number of latent dimensions D.
        penalized: Whether to subtract the same L2 penalty as
            :func:`sentiment_bias.model.log_likelihood`, on every scalar of
            ``z``, ``a`` and ``b``. The unpenalised value depends on the
            parameters only through ``q``.

    Returns:
        The log-likelihood (higher is better).
    """
    m, k = counts.shape[0], counts.shape[1]
    z, a, b = model.unpack(x, m, k, n_dimensions)
    s, n_eval, _ = _cell_statistics(counts)
    q = model.log_odds(z, a, b)

    logl = float(np.sum(q * s - n_eval * np.logaddexp(q, -q)))
    if penalized:
        logl -= 0.5 * float(np.sum(x ** 2))
    return logl


def negative_sign_log_likelihood(
    x: NDArray[np.float64],
    counts: NDArray[np.int_],
    n_dimensions: int = 1,
) -> float:
    """Return ``-sign_log_likelihood(x, counts, n_dimensions)``, penalised."""
    return -sign_log_likelihood(x, counts, n_dimensions)


def grad_negative_sign_log_likelihood(
    x: NDArray[np.float64],
    counts: NDArray[np.int_],
    n_dimensions: int = 1,
) -> NDArray[np.float64]:
    """Gradient of the negative penalised sign log-likelihood.

    With the residual ``r_ij = s_ij - n_eval_ij * tanh(q_ij)``:

    - ``dL/dz[i] = sum_j r_ij a[j] - z[i]``
    - ``dL/da[j] = sum_i r_ij z[i] - a[j]``
    - ``dL/db[j] = sum_i r_ij      - b[j]``

    Args:
        x: Flat parameter vector ``[z, a, b]``.
        counts: Mention counts, shape ``(m, k, 3)``.
        n_dimensions: Number of latent dimensions D.

    Returns:
        Gradient vector, same length as ``x``.
    """
    m, k = counts.shape[0], counts.shape[1]
    z, a, b = model.unpack(x, m, k, n_dimensions)
    s, n_eval, _ = _cell_statistics(counts)
    r = s - n_eval * np.tanh(model.log_odds(z, a, b))

    grad = model.pack(r @ a, r.T @ z, r.sum(axis=0)) - x
    return -grad


# --------------------------------------------------------------------------
# Evaluative block
# --------------------------------------------------------------------------


def evaluative_log_likelihood(
    y: NDArray[np.float64],
    counts: NDArray[np.int_],
    *,
    penalized: bool = True,
) -> float:
    """Log-likelihood of the evaluative block, ``sum[n_eval lt - n log(1+e^lt)]``.

    The sign of the evaluative mentions does not enter.

    Args:
        y: Flat vector ``[lambda0, u, t]`` of length ``1 + m + k``.
        counts: Mention counts, shape ``(m, k, 3)``.
        penalized: Whether to subtract ``0.5 * (sum(u**2) + sum(t**2))``.
            ``lambda0`` is deliberately left unpenalised: then the
            optimality condition for ``lambda0`` forces ``sum(u) ==
            sum(t) == 0`` at the optimum, so the penalised optimum is
            already in the canonical gauge.

    Returns:
        The log-likelihood (higher is better).
    """
    m = counts.shape[0]
    lambda0, u, t = unpack_evaluative(y, m)
    _, n_eval, n = _cell_statistics(counts)
    lt = evaluative_logit(lambda0, u, t)

    logl = float(np.sum(n_eval * lt - n * np.logaddexp(0.0, lt)))
    if penalized:
        logl -= 0.5 * float(np.sum(u ** 2) + np.sum(t ** 2))
    return logl


def negative_evaluative_log_likelihood(
    y: NDArray[np.float64],
    counts: NDArray[np.int_],
) -> float:
    """Return ``-evaluative_log_likelihood(y, counts)``, penalised."""
    return -evaluative_log_likelihood(y, counts)


def grad_negative_evaluative_log_likelihood(
    y: NDArray[np.float64],
    counts: NDArray[np.int_],
) -> NDArray[np.float64]:
    """Gradient of the negative penalised evaluative log-likelihood.

    With the residual ``r_ij = n_eval_ij - n_ij * expit(lt_ij)``:

    - ``dL/dlambda0 = sum_ij r_ij``
    - ``dL/du[i]    = sum_j  r_ij - u[i]``
    - ``dL/dt[j]    = sum_i  r_ij - t[j]``

    Args:
        y: Flat vector ``[lambda0, u, t]``.
        counts: Mention counts, shape ``(m, k, 3)``.

    Returns:
        Gradient vector, same length as ``y``.
    """
    m = counts.shape[0]
    lambda0, u, t = unpack_evaluative(y, m)
    _, n_eval, n = _cell_statistics(counts)
    lt = evaluative_logit(lambda0, u, t)
    r = n_eval - n / (1.0 + np.exp(-lt))

    grad = pack_evaluative(r.sum(), r.sum(axis=1) - u, r.sum(axis=0) - t)
    return -grad


# --------------------------------------------------------------------------
# Both blocks
# --------------------------------------------------------------------------


def log_likelihood(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    counts: NDArray[np.int_],
    n_dimensions: int = 1,
) -> float:
    """Unpenalised log-likelihood of the full model, ``l_sign + l_eval``.

    Depends on the parameters only through ``q`` and ``lt``, hence is
    invariant under every reparametrisation the model admits, and is on the
    same scale as ``sentiment_bias.model.log_likelihood(..., penalized=False)``.
    """
    return (
        sign_log_likelihood(x, counts, n_dimensions, penalized=False)
        + evaluative_log_likelihood(y, counts, penalized=False)
    )


def probabilities(
    q: NDArray[np.float64],
    lt: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Category probabilities for every cell.

    ``P(+-1) = pi * expit(+-2q)`` and ``P(0) = 1 - pi``, with
    ``pi = expit(lt)``.

    Args:
        q: Sign log-odds, shape ``(m, k)``.
        lt: Evaluative logits, shape ``(m, k)``.

    Returns:
        Array of shape ``(m, k, 3)`` ordered (negative, neutral, positive),
        summing to one along the last axis.
    """
    pi = 1.0 / (1.0 + np.exp(-lt))
    p_pos = 1.0 / (1.0 + np.exp(-2.0 * q))
    return np.stack([pi * (1.0 - p_pos), 1.0 - pi, pi * p_pos], axis=-1)


def canonicalize_evaluative(
    lambda0: float,
    u: NDArray[np.float64],
    t: NDArray[np.float64],
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """Fix the evaluative block's gauge: ``sum(u) == sum(t) == 0``.

    The likelihood is invariant under ``u -> u + c, lambda0 -> lambda0 - c``
    and likewise for ``t``. This centres both and absorbs the means into
    ``lambda0``, leaving every ``lt_ij`` unchanged. Unlike
    :func:`sentiment_bias.model.canonicalize` it does not move the solution
    off the penalised optimum, which already satisfies these constraints.

    Returns:
        The centred ``(lambda0, u, t)``.
    """
    u_mean, t_mean = float(np.mean(u)), float(np.mean(t))
    return float(lambda0) + u_mean + t_mean, u - u_mean, t - t_mean
