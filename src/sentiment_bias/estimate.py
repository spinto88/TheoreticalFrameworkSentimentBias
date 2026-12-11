"""Maximum penalised likelihood estimation of the bias model."""

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import Bounds, OptimizeResult, minimize

from sentiment_bias import model, model_neutral
from sentiment_bias.data import to_tensor
from sentiment_bias.results import BiasFit, NeutralFit, dimension_columns

__all__ = ["fit", "fit_neutral"]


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
) -> BiasFit:
    """Estimate the original model from mention counts.

    A single three-category multinomial with ``q_ij = dot(z[i], a[j]) +
    b[j]``; the model of the paper is :func:`fit_neutral`.

    Maximises the L2-penalised log-likelihood with L-BFGS-B and an analytical
    gradient, under symmetric box constraints on every parameter.

    Because the objective is non-convex the solver can settle into different
    local minima depending on its random initialisation. When ``n_restarts >
    1`` the optimisation runs that many times from independent starting
    points and the restart with the lowest loss is kept.

    The fitted parameters are canonicalized (see
    :func:`sentiment_bias.model.canonicalize`), since the model is only
    identified up to an affine reparametrization of ``z``.

    Args:
        data: Mention counts in any form accepted by
            :func:`sentiment_bias.to_tensor` — a ``MentionTensor``, a wide or
            long DataFrame, an ``(m, k, 3)`` array, or mention records.
        n_dimensions: Number of latent dimensions D to fit.
        n_restarts: Number of independent optimisation restarts.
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
    n_parameters = (m + k) * n_dimensions + k

    rng = np.random.default_rng(seed)
    box = Bounds([bounds[0]] * n_parameters, [bounds[1]] * n_parameters)

    best: OptimizeResult | None = None
    losses: list[float] = []
    for _ in range(n_restarts):
        x0: NDArray[np.float64] = rng.normal(size=n_parameters)
        solution: OptimizeResult = minimize(
            fun=model.negative_log_likelihood,
            x0=x0,
            args=(counts, n_dimensions),
            method="L-BFGS-B",
            jac=model.grad_negative_log_likelihood,
            bounds=box,
            tol=tol,
        )
        losses.append(float(solution.fun))
        if best is None or solution.fun < best.fun:
            best = solution

    z, a, b = model.unpack(best.x, m, k, n_dimensions)

    index = (
        tensor.outlets.index(sign_reference_outlet)
        if sign_reference_outlet is not None
        else 0
    )
    z, a, b = model.canonicalize(
        z, a, b,
        sign_reference_idx=index,
        sign_reference_positive=sign_reference_positive,
    )

    x = model.pack(z, a, b)
    loss = float(best.fun)
    columns = dimension_columns(n_dimensions)
    return BiasFit(
        z=pd.DataFrame(z, index=pd.Index(tensor.outlets, name="outlet"), columns=columns),
        a=pd.DataFrame(a, index=pd.Index(tensor.subjects, name="subject"), columns=columns),
        b=pd.Series(b, index=pd.Index(tensor.subjects, name="subject"), name="b"),
        loss=loss,
        log_likelihood=model.log_likelihood(x, counts, n_dimensions, penalized=False),
        bic=float(model.bic(loss, n_parameters, tensor.n_mentions)),
        n_dimensions=n_dimensions,
        n_restarts=n_restarts,
        converged=bool(best.success),
        losses=losses,
        data=tensor,
        x=x,
    )


def fit_neutral(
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
    prior_scale: float | None = 1.0,
) -> NeutralFit:
    """Estimate the model of the paper from mention counts.

    With the defaults (``outlet_tone=True``, ``prior_scale=1``) this is the
    model of the paper: ``q_ij = dot(z[i], a[j]) + b[j] + v[i]`` and
    ``xi_ij = xi0 + u[i] + t[j]``.

    The model (see :mod:`sentiment_bias.model_neutral`) factorises into two
    blocks that share no parameters, so each is maximised on its own:

    1. **Sign block**, ``q_ij = dot(z[i], a[j]) + b[j]`` fitted on the
       evaluative mentions only. Same objective structure, L2 penalty, box
       constraints and restarts as :func:`fit`, and the same
       :func:`sentiment_bias.model.canonicalize` afterwards — so the
       residual ``O(D)`` ambiguity and the reported gauge are exactly those
       of :func:`fit`.
    2. **Evaluative block**, ``xi_ij = xi0 + u[i] + t[j]``. Concave, so
       a single run from the pooled evaluative share suffices; then
       centred so ``sum(u) == sum(t) == 0``.

    Takes the same arguments as :func:`fit`; ``n_restarts`` applies to the
    sign block only and ``bounds`` to every parameter of both blocks.

    With ``outlet_tone=True`` (the default) the sign block is ``q_ij = dot(z[i],
    a[j]) + b[j] + v[i]``: ``v`` absorbs how positive or negative an outlet
    is with every subject alike, so that ``z`` measures only how differently
    it treats them. The fit is then canonicalized with
    :func:`sentiment_bias.model_neutral.canonicalize_tone`, which adds
    ``sum_j a[j] == 0`` and ``sum_i v[i] == 0`` to the usual gauge. With
    ``k <= D + 1`` subjects the sign block is saturated; pass
    ``outlet_tone=False`` to drop ``v``.

    ``prior_scale`` is the standard deviation of the Gaussian prior on every
    parameter except ``xi0`` (``None`` for a flat prior, bounded only by
    ``bounds``). The default 1 is the model of the paper; other values are
    for sensitivity analyses.

    Returns:
        A :class:`~sentiment_bias.results.NeutralFit`.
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
            fun=model_neutral.negative_sign_log_likelihood,
            x0=x0,
            args=(counts, n_dimensions, outlet_tone, prior_scale),
            method="L-BFGS-B",
            jac=model_neutral.grad_negative_sign_log_likelihood,
            bounds=box_sign,
            tol=tol,
        )
        losses.append(float(solution.fun))
        if best is None or solution.fun < best.fun:
            best = solution

    z, a, b, v = model_neutral.unpack_sign(best.x, m, k, n_dimensions, outlet_tone)
    index = (
        tensor.outlets.index(sign_reference_outlet)
        if sign_reference_outlet is not None
        else 0
    )
    if outlet_tone:
        z, a, b, v = model_neutral.canonicalize_tone(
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
    x = model_neutral.pack_sign(z, a, b, v)

    # Evaluative block
    n_eval = 1 + m + k
    evaluative = counts[..., 0].sum() + counts[..., 2].sum()
    share = (evaluative + 0.5) / (counts.sum() + 1.0)
    y0 = np.zeros(n_eval)
    y0[0] = np.clip(np.log(share / (1.0 - share)), *bounds)
    evaluative_solution: OptimizeResult = minimize(
        fun=model_neutral.negative_evaluative_log_likelihood,
        x0=y0,
        args=(counts, prior_scale),
        method="L-BFGS-B",
        jac=model_neutral.grad_negative_evaluative_log_likelihood,
        bounds=Bounds([bounds[0]] * n_eval, [bounds[1]] * n_eval),
        tol=tol,
    )
    xi0, u, t = model_neutral.unpack_evaluative(evaluative_solution.x, m)
    xi0, u, t = model_neutral.canonicalize_evaluative(xi0, u, t)
    y = model_neutral.pack_evaluative(xi0, u, t)

    loss_sign = float(best.fun)  # penalised with prior_scale
    loss_evaluative = float(evaluative_solution.fun)
    ll_sign = model_neutral.sign_log_likelihood(x, counts, n_dimensions, outlet_tone, penalized=False)
    ll_evaluative = model_neutral.evaluative_log_likelihood(y, counts, penalized=False)
    outlets = pd.Index(tensor.outlets, name="outlet")
    subjects = pd.Index(tensor.subjects, name="subject")
    columns = dimension_columns(n_dimensions)
    return NeutralFit(
        z=pd.DataFrame(z, index=outlets, columns=columns),
        a=pd.DataFrame(a, index=subjects, columns=columns),
        b=pd.Series(b, index=subjects, name="b"),
        xi0=xi0,
        u=pd.Series(u, index=outlets, name="u"),
        t=pd.Series(t, index=subjects, name="t"),
        loss_sign=loss_sign,
        loss_evaluative=loss_evaluative,
        log_likelihood_sign=ll_sign,
        log_likelihood_evaluative=ll_evaluative,
        log_likelihood=ll_sign + ll_evaluative,
        bic=float(model.bic(loss_sign + loss_evaluative, n_sign + n_eval, tensor.n_mentions)),
        n_dimensions=n_dimensions,
        n_restarts=n_restarts,
        converged=bool(best.success) and bool(evaluative_solution.success),
        losses=losses,
        data=tensor,
        x=x,
        y=y,
        v=None if v is None else pd.Series(v, index=outlets, name="v"),
    )
