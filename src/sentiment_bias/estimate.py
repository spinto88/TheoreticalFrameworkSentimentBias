"""Maximum penalised likelihood estimation of the model of the paper."""

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import Bounds, OptimizeResult, minimize

from sentiment_bias import model
from sentiment_bias.data import to_tensor
from sentiment_bias.results import BiasFit, dimension_columns

__all__ = ["fit"]


def fit(
    data: Any,
    n_dimensions: int = 1,
    *,
    n_restarts: int = 1,
    sign_reference_outlet: str | None = None,
    sign_reference_positive: bool = True,
    bounds: tuple[float, float] = (-5.0, 5.0),
    tol: float = 1e-6,
    seed: int | np.random.Generator | None = None,
    outlet_tone: bool = True,
    neutral: bool = True,
    prior_scale: float | None = 1.0,
) -> BiasFit:
    """Estimate the model of the paper from mention counts.

    With the defaults the model is the one of the paper::

        P(evaluative)            = expit(xi_ij)     xi_ij = xi0 + u[i] + t[j]
        P(positive | evaluative) = expit(2 q_ij)    q_ij  = dot(z[i], a[j]) + b[j] + v[i]

    It factorises into two blocks that share no parameters (see
    :mod:`sentiment_bias.model`), so each is maximised on its own, by
    L-BFGS-B with an analytical gradient under symmetric box constraints:

    1. **Sign block** (``z``, ``a``, ``b``, ``v``), fitted on the evaluative
       mentions only. Non-convex, so the solver can settle into different
       local minima depending on its random initialisation: it runs
       ``n_restarts`` times from independent starting points and keeps the
       restart with the lowest loss. Then canonicalized (see
       :func:`sentiment_bias.model.canonicalize_tone`): ``sum(z) == 0``,
       principal axes, ``sum(z**2) == 1``, reflections fixed, and with the
       tone ``sum_j a[j] == 0`` and ``sum_i v[i] == 0``.
    2. **Evaluative block** (``xi0``, ``u``, ``t``). Concave, so a single run
       from the pooled evaluative share suffices; then centred so
       ``sum(u) == sum(t) == 0``.

    Args:
        data: Mention counts in any form accepted by
            :func:`sentiment_bias.to_tensor` — a ``MentionTensor``, a wide or
            long DataFrame, an ``(m, k, 3)`` array, or mention records.
        n_dimensions: Number of latent dimensions D.
        n_restarts: Number of independent restarts of the sign block.
        sign_reference_outlet: The outlet whose sign on dimension 1 is
            pinned by ``sign_reference_positive``. Defaults to the first
            outlet alphabetically. The remaining dimensions fix their own
            signs (see :func:`sentiment_bias.model.canonicalize`).
        sign_reference_positive: Whether the reference outlet's first
            component should come out positive (default) or negative.
        bounds: Lower and upper box constraint applied to every parameter.
        tol: Convergence tolerance handed to the solver.
        seed: Seed or generator for the restart initialisations, making the
            fit reproducible.
        outlet_tone: Whether to fit the tone ``v`` of each outlet (default).
            With ``k <= D + 1`` subjects the sign block is saturated and
            ``v`` cannot be told apart from the rest; pass False to drop it.
        neutral: Whether to fit the evaluative block (default). With False
            the neutral mentions are ignored: only the sign block is fitted
            and ``xi0``, ``u`` and ``t`` are None.
        prior_scale: Standard deviation of the Gaussian prior on every
            parameter except ``xi0`` (``None`` for a flat prior, bounded
            only by ``bounds``). The default 1 is the model of the paper;
            other values are for sensitivity analyses.

    Returns:
        A :class:`~sentiment_bias.results.BiasFit` with the best restart's
        parameters and diagnostics.
    """
    if n_dimensions < 1:
        raise ValueError(f"n_dimensions must be >= 1, got {n_dimensions}")
    if n_restarts < 1:
        raise ValueError(f"n_restarts must be >= 1, got {n_restarts}")

    tensor = to_tensor(data)
    counts = tensor.counts
    m, k = tensor.n_outlets, tensor.n_subjects
    rng = np.random.default_rng(seed)

    # Sign block
    n_sign = (m + k) * n_dimensions + k + (m if outlet_tone else 0)
    box_sign = Bounds([bounds[0]] * n_sign, [bounds[1]] * n_sign)
    best: OptimizeResult | None = None
    losses: list[float] = []
    for _ in range(n_restarts):
        x0: NDArray[np.float64] = rng.normal(size=n_sign)
        solution: OptimizeResult = minimize(
            fun=model.negative_sign_log_likelihood,
            x0=x0,
            args=(counts, n_dimensions, outlet_tone, prior_scale),
            method="L-BFGS-B",
            jac=model.grad_negative_sign_log_likelihood,
            bounds=box_sign,
            tol=tol,
        )
        losses.append(float(solution.fun))
        if best is None or solution.fun < best.fun:
            best = solution

    z, a, b, v = model.unpack_sign(best.x, m, k, n_dimensions, outlet_tone)
    index = (
        tensor.outlets.index(sign_reference_outlet)
        if sign_reference_outlet is not None
        else 0
    )
    if outlet_tone:
        z, a, b, v = model.canonicalize_tone(
            z, a, b, v,
            sign_reference_idx=index,
            sign_reference_positive=sign_reference_positive,
        )
    else:
        z, a, b = model.canonicalize(
            z, a, b,
            sign_reference_idx=index,
            sign_reference_positive=sign_reference_positive,
        )
        v = None
    x = model.pack_sign(z, a, b, v)

    # Evaluative block
    xi0 = u = t = y = None
    loss_evaluative = ll_evaluative = None
    n_eval = 0
    converged = bool(best.success)
    if neutral:
        n_eval = 1 + m + k
        evaluative = counts[..., 0].sum() + counts[..., 2].sum()
        share = (evaluative + 0.5) / (counts.sum() + 1.0)
        y0 = np.zeros(n_eval)
        y0[0] = np.clip(np.log(share / (1.0 - share)), *bounds)
        evaluative_solution: OptimizeResult = minimize(
            fun=model.negative_evaluative_log_likelihood,
            x0=y0,
            args=(counts, prior_scale),
            method="L-BFGS-B",
            jac=model.grad_negative_evaluative_log_likelihood,
            bounds=Bounds([bounds[0]] * n_eval, [bounds[1]] * n_eval),
            tol=tol,
        )
        xi0, u, t = model.unpack_evaluative(evaluative_solution.x, m)
        xi0, u, t = model.canonicalize_evaluative(xi0, u, t)
        y = model.pack_evaluative(xi0, u, t)
        loss_evaluative = float(evaluative_solution.fun)
        ll_evaluative = model.evaluative_log_likelihood(y, counts, penalized=False)
        converged = converged and bool(evaluative_solution.success)

    loss_sign = float(best.fun)  # penalised with prior_scale
    ll_sign = model.sign_log_likelihood(x, counts, n_dimensions, outlet_tone, penalized=False)
    if neutral:
        loss, ll, n_observations = loss_sign + loss_evaluative, ll_sign + ll_evaluative, tensor.n_mentions
    else:
        loss, ll, n_observations = loss_sign, ll_sign, int(counts[..., [0, 2]].sum())
    outlets = pd.Index(tensor.outlets, name="outlet")
    subjects = pd.Index(tensor.subjects, name="subject")
    columns = dimension_columns(n_dimensions)
    return BiasFit(
        z=pd.DataFrame(z, index=outlets, columns=columns),
        a=pd.DataFrame(a, index=subjects, columns=columns),
        b=pd.Series(b, index=subjects, name="b"),
        loss_sign=loss_sign,
        log_likelihood_sign=ll_sign,
        log_likelihood=ll,
        bic=float(model.bic(loss, n_sign + n_eval, n_observations)),
        n_dimensions=n_dimensions,
        n_restarts=n_restarts,
        converged=converged,
        losses=losses,
        data=tensor,
        x=x,
        v=None if v is None else pd.Series(v, index=outlets, name="v"),
        xi0=xi0,
        u=None if u is None else pd.Series(u, index=outlets, name="u"),
        t=None if t is None else pd.Series(t, index=subjects, name="t"),
        y=y,
        loss_evaluative=loss_evaluative,
        log_likelihood_evaluative=ll_evaluative,
    )
