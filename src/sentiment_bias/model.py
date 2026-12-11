"""
The model of the paper: likelihood, gradient and parameter algebra.

Pure NumPy — no pandas, no I/O. This is the only module that needs to be read
to verify the mathematics. The derivation is in the paper's Model section;
``xi`` here is the paper's ξ.

Each mention of subject *j* by outlet *i* is negative, neutral or positive
(``c = -1, 0, +1``). Maximum entropy with constraints on the first two
moments of ``c`` gives

    P(c) ∝ exp(q c + lambda (1 - c^2))

and the reparametrisation ``xi = log(2 cosh q) - lambda`` factorises the
partition function, splitting each cell into two independent binomials:

    n_eval ~ Bin(n,      pi)   pi = expit(xi)          evaluative vs. neutral
    n_pos  ~ Bin(n_eval, p)    p  = expit(2 q)         sign, given evaluative

with ``n_eval = n_pos + n_neg``. The two blocks share no parameters:

  - **sign block**, ``q_ij = dot(z[i], a[j]) + b[j] + v[i]``: ``z[i]`` and
    ``a[j]`` are the ideological positions of outlets and subjects (length
    D, coupled dimension by dimension), ``b[j]`` the context of each subject
    and ``v[i]`` the tone of each outlet (optional at this level;
    :func:`sentiment_bias.fit` includes it by default);
  - **evaluative block**, ``xi_ij = xi0 + u[i] + t[j]``: ``u[i]`` is the
    outlet's valence propensity (high ``u`` means *fewer* neutrals) and
    ``t[j]`` the valence the subject draws.

Log-likelihoods, omitting the multinomial coefficient::

    l_sign = sum_ij [ q s - n_eval log(2 cosh q) ]          s = n_pos - n_neg
    l_eval = sum_ij [ n_eval xi - n log(1 + exp(xi)) ]

Setting ``xi = log(2 cosh q)`` (i.e. ``lambda = 0``) gives the
three-category multinomial ``P(c) ∝ exp(q c)``, whose neutral share is capped
at 1/3.

The tone adds the symmetries ``a -> a + g, v -> v - z.g`` and ``v -> v + h,
b -> b - h``, fixed by ``sum_j a[j] == 0`` and ``sum_i v[i] == 0``; see
:func:`canonicalize_tone`. With ``k <= D + 1`` subjects the sign block is
saturated (one parameter per cell and outlet).

Flat layouts: the sign block uses ``x = [z (m*D), a (k*D), b (k)]``,
followed by ``v (m)`` when the outlet tone is included (:func:`pack_sign`);
the evaluative block uses ``y = [xi0, u (m), t (k)]``.
"""

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "pack",
    "unpack",
    "pack_sign",
    "unpack_sign",
    "log_odds",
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
    "bic",
    "canonicalize",
    "canonicalize_tone",
    "canonicalize_evaluative",
]


# --------------------------------------------------------------------------
# Parameter algebra
# --------------------------------------------------------------------------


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


def pack(
    z: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Flatten ``(z, a, b)`` into the ``[z, a, b]`` part of the sign vector.

    Args:
        z: Outlet positions, shape ``(m, D)``.
        a: Subject positions, shape ``(k, D)``.
        b: Subject context, shape ``(k,)``.

    Returns:
        Flat vector of length ``(m + k) * D + k``.
    """
    return np.concatenate([np.ravel(z), np.ravel(a), np.ravel(b)])


def unpack(
    x: NDArray[np.float64],
    n_outlets: int,
    n_subjects: int,
    n_dimensions: int = 1,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Split the ``[z, a, b]`` part of the sign vector back into ``(z, a, b)``.

    Args:
        x: Flat parameter vector of length ``(m + k) * D + k``.
        n_outlets: Number of outlets *m*.
        n_subjects: Number of subjects *k*.
        n_dimensions: Number of latent dimensions D.

    Returns:
        ``(z, a, b)`` with shapes ``(m, D)``, ``(k, D)`` and ``(k,)``.
    """
    split_z = n_outlets * n_dimensions
    split_a = split_z + n_subjects * n_dimensions
    z = x[:split_z].reshape(n_outlets, n_dimensions)
    a = x[split_z:split_a].reshape(n_subjects, n_dimensions)
    b = x[split_a:]
    return z, a, b


def pack_sign(
    z: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    v: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Flatten the sign block's ``(z, a, b)``, plus ``v`` if given."""
    x = pack(z, a, b)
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
    be computed as ``log_odds(z, a, b, v)``.
    """
    if outlet_tone:
        z, a, b = unpack(x[:-n_outlets], n_outlets, n_subjects, n_dimensions)
        return z, a, b, x[-n_outlets:]
    z, a, b = unpack(x, n_outlets, n_subjects, n_dimensions)
    return z, a, b, np.zeros(n_outlets)


def log_odds(
    z: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    v: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Compute the sign log-odds ``q_ij = dot(z[i], a[j]) + b[j] (+ v[i])``.

    Args:
        z: Ideological positions of the outlets, shape ``(m, D)``.
        a: Ideological positions of the subjects, shape ``(k, D)``.
        b: Context of each subject, shape ``(k,)``.
        v: Optional tone of each outlet, shape ``(m,)``.

    Returns:
        Array of shape ``(m, k)``.
    """
    q = z @ a.T + b
    return q if v is None else q + np.asarray(v)[:, None]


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
        penalized: Whether to subtract the L2 penalty. The unpenalised
            value depends on the parameters only through ``q``.

    Returns:
        The log-likelihood (higher is better).
    """
    m, k = counts.shape[0], counts.shape[1]
    z, a, b, v = unpack_sign(x, m, k, n_dimensions, outlet_tone)
    s, n_eval, _ = _cell_statistics(counts)
    q = log_odds(z, a, b, v)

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
    r = s - n_eval * np.tanh(log_odds(z, a, b, v))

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
    y: NDArray[np.float64] | None,
    counts: NDArray[np.int_],
    n_dimensions: int = 1,
    outlet_tone: bool = False,
) -> float:
    """Unpenalised log-likelihood of the full model, ``l_sign + l_eval``.

    Depends on the parameters only through ``q`` and ``xi``, hence is
    invariant under every reparametrisation the model admits. With ``y=None``
    (a fit that ignores neutral mentions) it is ``l_sign`` alone.
    """
    logl = sign_log_likelihood(x, counts, n_dimensions, outlet_tone, penalized=False)
    if y is not None:
        logl += evaluative_log_likelihood(y, counts, penalized=False)
    return logl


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


def bic(neg_log_likelihood: float, n_parameters: int, n_observations: int) -> float:
    """Return the approximate Bayesian Information Criterion.

    It is approximate because the L2 penalty's effect on the log-posterior
    is treated as negligible, i.e. the log-posterior is taken to be close
    to the log-likelihood.  Lower is better.

    Args:
        neg_log_likelihood: Minimised negative log-likelihood.
        n_parameters: Number of free parameters, ``m * D + k * (D + 1)``.
        n_observations: Number of independent mentions.

    Returns:
        The BIC value.
    """
    return 2 * neg_log_likelihood + n_parameters * np.log(n_observations)


# --------------------------------------------------------------------------
# Canonical gauge
# --------------------------------------------------------------------------


def canonicalize(
    z: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    sign_reference_idx: int = 0,
    sign_reference_positive: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Put the fitted parameters in a canonical gauge, for any D.

    The likelihood is invariant under the whole affine group
    ``z -> A(z - c)``, ``a -> A^-T a``, ``b -> b + c.a`` for any
    invertible ``A``, so the raw optimizer output has no fixed location,
    scale, orientation or sign. The L2 penalty removes most of that
    freedom but is itself invariant under orthogonal ``A``, leaving
    exactly ``O(D)`` — rotations and reflections — undetermined. This
    picks one representative, leaving every ``q_ij`` unchanged:

    1. ``sum(z) == 0`` along each dimension, the shift absorbed into ``b``.
    2. ``z`` rotated to its principal axes, so ``z.T @ z`` is diagonal with
       entries in decreasing order. Without this the orientation is
       arbitrary and a rerun from a different seed returns a different one.
    3. ``sum(z**2) == 1`` summed over all dimensions, via a single global
       factor absorbed into ``a``. Deliberately not one factor per column:
       the ratios between the eigenvalues of ``z.T @ z`` are rotation
       invariant, hence identified, and say how much each dimension
       carries — rescaling columns separately would destroy them.
    4. Reflections fixed one dimension at a time. Dimension 1 follows
       ``sign_reference_idx``; the rest put their largest-magnitude
       component positive, since the reference outlet may sit near zero
       on the higher dimensions.

    Note step 3 is unit *norm*, not unit variance: with zero mean the two
    are mutually exclusive, since ``sum(z**2) == m * var(z)``. For D=1
    that means ``var(z) == 1 / m`` and ``a`` is ``sqrt(m)`` times larger
    than it would be under unit variance.

    Two caveats worth knowing:

    - This runs *after* the optimisation, so it is purely a change of
      representation. The box constraints apply to the raw parameter
      vector, and the ``a`` returned here is not bounded by them. It also
      means the result is no longer at the penalised optimum, so
      :func:`negative_sign_log_likelihood` evaluated here exceeds the
      optimiser's final value; the unpenalised likelihood is unchanged.
    - When two singular values of ``z`` coincide the rotation is not
      unique, and the result stops being deterministic within that
      subspace.

    Args:
        z: Estimated outlet positions, shape ``(m, D)``.
        a: Estimated subject positions, shape ``(k, D)``.
        b: Estimated subject context, shape ``(k,)``.
        sign_reference_idx: Index of the outlet whose sign on dimension 1
            determines that dimension's sign convention.
        sign_reference_positive: If True, the reference outlet's first
            component is made positive; if False, negative.

    Returns:
        The canonicalized ``(z, a, b)``, shaped as the inputs.
    """
    centre = z.mean(axis=0)
    z_new = z - centre
    b_new = b + a @ centre

    scale = float(np.linalg.norm(z_new))
    if scale == 0:
        return z, a, b  # degenerate: all outlets identical (or a single outlet)

    # Rotate onto the principal axes of z. numpy orders the singular values
    # decreasingly, so dimension 1 is the one carrying the most variation.
    rotation = np.linalg.svd(z_new, full_matrices=False)[2].T
    z_new = z_new @ rotation
    a_new = (a @ rotation) * scale
    z_new = z_new / scale

    for d in range(z_new.shape[1]):
        column = z_new[:, d]
        if d == 0:
            reference = column[sign_reference_idx]
            flip = reference < 0 if sign_reference_positive else reference > 0
        else:
            flip = column[np.argmax(np.abs(column))] < 0
        if flip:
            z_new[:, d] = -column
            a_new[:, d] = -a_new[:, d]

    return z_new, a_new, b_new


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
    :func:`canonicalize`, the tone adds two:

    - ``a[j] -> a[j] + g``, ``v[i] -> v[i] - dot(z[i], g)``: fixed by
      ``sum_j a[j] == 0`` (per dimension);
    - ``v[i] -> v[i] + d``, ``b[j] -> b[j] - d``: fixed by ``sum_i v[i] == 0``.

    Then ``b[j]`` is still the average of ``q_ij`` over outlets, and ``v[i]``
    is the average over subjects of ``q_ij - b[j]``: how much more positive
    outlet *i* is than average, with every subject alike. The remaining
    steps (principal axes, unit norm, reflections) are those of
    :func:`canonicalize`, which preserve both sums.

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
    z, a, b = canonicalize(
        z, a, b, sign_reference_idx=sign_reference_idx, sign_reference_positive=sign_reference_positive,
    )
    return z, a, b, v


def canonicalize_evaluative(
    xi0: float,
    u: NDArray[np.float64],
    t: NDArray[np.float64],
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """Fix the evaluative block's gauge: ``sum(u) == sum(t) == 0``.

    The likelihood is invariant under ``u -> u + d, xi0 -> xi0 - d``
    and likewise for ``t``. This centres both and absorbs the means into
    ``xi0``, leaving every ``xi_ij`` unchanged. Unlike
    :func:`canonicalize` it does not move the solution
    off the penalised optimum, which already satisfies these constraints.

    Returns:
        The centred ``(xi0, u, t)``.
    """
    u_mean, t_mean = float(np.mean(u)), float(np.mean(t))
    return float(xi0) + u_mean + t_mean, u - u_mean, t - t_mean
