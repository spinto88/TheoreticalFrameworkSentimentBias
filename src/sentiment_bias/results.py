"""The fitted-model container returned by :func:`sentiment_bias.fit`."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from sentiment_bias import model, model_neutral
from sentiment_bias.data import MentionTensor

__all__ = ["BiasFit", "NeutralFit", "dimension_columns"]


def dimension_columns(n_dimensions: int) -> list[str]:
    """Return the column labels used for latent dimensions."""
    return [f"dim_{d + 1}" for d in range(n_dimensions)]


@dataclass(frozen=True)
class BiasFit:
    """Estimated parameters and diagnostics of the original model.

    Returned by :func:`sentiment_bias.fit`. For the model of the paper see
    :class:`NeutralFit`.

    Attributes:
        z: Outlet bias scores, indexed by outlet name, one column per
            latent dimension.
        a: Subject discrimination parameters, indexed by subject name,
            same columns as ``z``.
        b: Subject baseline sentiment, indexed by subject name. A Series,
            not a frame: there is genuinely one scalar per subject.
        loss: Minimised negative penalised log-likelihood, evaluated at the
            optimiser's solution — which is *not* the canonicalized point
            reported here, since canonicalization changes the penalty term.
        log_likelihood: Unpenalised log-likelihood. Unlike ``loss`` this
            depends on the parameters only through ``q``, so it is
            invariant under canonicalization and is the number that can be
            recomputed from the ``z``/``a``/``b`` reported here.
        bic: Approximate Bayesian Information Criterion (lower is better),
            computed from ``loss``.
        n_dimensions: Number of latent dimensions D that were fitted.
        n_restarts: Number of independent optimisation restarts that were run.
        converged: Whether the best restart reported success.
        losses: Final loss of every restart, in the order they were run —
            answers "did the restarts agree, or is the objective multimodal?".
        data: The mention counts that were fitted.
        x: Flat parameter vector of the best restart, after canonicalization.
    """

    z: pd.DataFrame
    a: pd.DataFrame
    b: pd.Series
    loss: float
    log_likelihood: float
    bic: float
    n_dimensions: int
    n_restarts: int
    converged: bool
    losses: list[float]
    data: MentionTensor
    x: NDArray[np.float64]

    @property
    def outlets(self) -> list[str]:
        """Outlet names, in the order used by ``z``."""
        return list(self.z.index)

    @property
    def subjects(self) -> pd.DataFrame:
        """``a`` and ``b`` joined, one row per subject."""
        return self.a.join(self.b)

    @property
    def n_parameters(self) -> int:
        """Number of free parameters, ``m * D + k * (D + 1)``."""
        m, k = len(self.z), len(self.a)
        return (m + k) * self.n_dimensions + k

    def log_odds(self) -> pd.DataFrame:
        """Fitted log-odds ``q_ij`` for every (outlet, subject) pair.

        Returns:
            Frame of shape ``(m, k)``, indexed by outlet with subjects as
            columns.
        """
        q = model.log_odds(self.z.to_numpy(), self.a.to_numpy(), self.b.to_numpy())
        return pd.DataFrame(q, index=self.z.index, columns=self.a.index)

    def summary(self) -> str:
        """Return a human-readable multi-line summary of the fit."""
        head = (
            f"BiasFit: D={self.n_dimensions}, {len(self.z)} outlets, {len(self.a)} subjects\n"
            f"  loss={self.loss:.4f}  bic={self.bic:.2f}  "
            f"restarts={self.n_restarts}  {'converged' if self.converged else 'NOT CONVERGED'}\n"
            f"  {self.data.n_mentions} mentions, {self.n_parameters} parameters\n"
        )
        first = self.z.columns[0]
        ranked = self.z[first].sort_values()
        extremes = pd.concat([ranked.head(5), ranked.tail(5)]).drop_duplicates()
        return (
            f"{head}\nOutlet bias ({first}), most negative to most positive:\n"
            f"{extremes.to_string()}\n\nSubjects:\n{self.subjects.to_string()}"
        )

    def to_dict(self) -> dict:
        """Return a plain JSON-serialisable view of the estimated parameters."""
        return {
            "outlets": [
                {"outlet": name, "z": row.tolist()}
                for name, row in zip(self.z.index, self.z.to_numpy())
            ],
            "subjects": [
                {"subject": name, "a": row.tolist(), "b": float(self.b.loc[name])}
                for name, row in zip(self.a.index, self.a.to_numpy())
            ],
            "loss": self.loss,
            "bic": self.bic,
            "n_restarts": self.n_restarts,
        }

    def __repr__(self) -> str:
        status = "converged" if self.converged else "not-converged"
        return (
            f"<BiasFit D={self.n_dimensions} outlets={len(self.z)} subjects={len(self.a)} "
            f"loss={self.loss:.2f} bic={self.bic:.1f} restarts={self.n_restarts} {status}>"
        )


@dataclass(frozen=True)
class NeutralFit:
    """Estimated parameters and diagnostics of the model of the paper.

    Returned by :func:`sentiment_bias.fit_neutral`. The model has two
    independent blocks (see :mod:`sentiment_bias.model_neutral`): the sign
    block ``q_ij = dot(z[i], a[j]) + b[j]`` (``+ v[i]`` with the outlet
    tone), fitted on evaluative mentions only, and the evaluative block ``xi_ij = xi0 + u[i] + t[j]``, the
    logit of the share of non-neutral mentions.

    Attributes:
        z: Outlet bias scores, indexed by outlet, one column per dimension.
            Same gauge as :attr:`BiasFit.z`.
        a: Subject discrimination parameters, same columns as ``z``.
        b: Subject baseline sentiment.
        xi0: Global evaluative logit.
        u: Outlet evaluative propensity, summing to zero. High ``u`` means
            *more* evaluative, i.e. *fewer* neutral mentions; it is net of
            ``t`` and so not the ranking of raw neutral shares.
        t: Subject evaluative charge, summing to zero.
        loss_sign: Minimised negative penalised log-likelihood of the sign
            block, at the optimiser's solution (before canonicalization).
        loss_evaluative: Same for the evaluative block.
        log_likelihood_sign: Unpenalised sign-block log-likelihood.
        log_likelihood_evaluative: Unpenalised evaluative-block log-likelihood.
        log_likelihood: Their sum. Gauge-invariant, and on the same scale as
            :attr:`BiasFit.log_likelihood`, so the two models can be
            compared on the same data.
        bic: Approximate BIC (lower is better), from
            ``loss_sign + loss_evaluative``.
        n_dimensions: Number of latent dimensions D in the sign block.
        n_restarts: Number of sign-block restarts.
        converged: Whether both blocks reported success.
        losses: Final sign-block loss of every restart.
        data: The mention counts that were fitted.
        x: Sign-block vector ``[z, a, b]`` (plus ``v``), after canonicalization.
        y: Evaluative-block vector ``[xi0, u, t]``, after canonicalization.
        v: Outlet tone, summing to zero, or None if it was not fitted. How
            much more positive than average an outlet is with every subject
            alike; with it, ``sum_j a[j] == 0`` and ``z`` measures only how
            differently an outlet treats the subjects.
    """

    z: pd.DataFrame
    a: pd.DataFrame
    b: pd.Series
    xi0: float
    u: pd.Series
    t: pd.Series
    loss_sign: float
    loss_evaluative: float
    log_likelihood_sign: float
    log_likelihood_evaluative: float
    log_likelihood: float
    bic: float
    n_dimensions: int
    n_restarts: int
    converged: bool
    losses: list[float]
    data: MentionTensor
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    v: pd.Series | None = None

    @property
    def outlet_tone(self) -> bool:
        """Whether the sign block includes the outlet tone ``v``."""
        return self.v is not None

    @property
    def outlets(self) -> pd.DataFrame:
        """``z``, ``v`` (if fitted) and ``u`` joined, one row per outlet."""
        frame = self.z if self.v is None else self.z.join(self.v)
        return frame.join(self.u)

    @property
    def subjects(self) -> pd.DataFrame:
        """``a``, ``b`` and ``t`` joined, one row per subject."""
        return self.a.join(self.b).join(self.t)

    @property
    def n_parameters(self) -> int:
        """Raw parameter count, ``(m + k) * D + k + 1 + m + k``, plus ``m`` with the tone.

        Counted the same way as :attr:`BiasFit.n_parameters`, without
        discounting gauge directions, so the two BICs are comparable.
        """
        m, k = len(self.z), len(self.a)
        return (m + k) * self.n_dimensions + k + 1 + m + k + (m if self.outlet_tone else 0)

    def log_odds(self) -> pd.DataFrame:
        """Fitted sign log-odds ``q_ij``, outlets by subjects."""
        q = model_neutral.sign_log_odds(
            self.z.to_numpy(), self.a.to_numpy(), self.b.to_numpy(),
            None if self.v is None else self.v.to_numpy(),
        )
        return pd.DataFrame(q, index=self.z.index, columns=self.a.index)

    def evaluative_logit(self) -> pd.DataFrame:
        """Fitted evaluative logits ``xi_ij``, outlets by subjects."""
        xi = model_neutral.evaluative_logit(self.xi0, self.u.to_numpy(), self.t.to_numpy())
        return pd.DataFrame(xi, index=self.z.index, columns=self.a.index)

    def neutral_fraction(self) -> pd.DataFrame:
        """Fitted probability of a neutral mention, outlets by subjects."""
        return 1.0 / (1.0 + np.exp(self.evaluative_logit()))

    def probabilities(self) -> NDArray[np.float64]:
        """Fitted category probabilities, shape ``(m, k, 3)`` (neg, neu, pos)."""
        return model_neutral.probabilities(
            self.log_odds().to_numpy(), self.evaluative_logit().to_numpy()
        )

    def summary(self) -> str:
        """Return a human-readable multi-line summary of the fit."""
        head = (
            f"NeutralFit: D={self.n_dimensions}, {len(self.z)} outlets, {len(self.a)} subjects"
            f"{', outlet tone' if self.outlet_tone else ''}\n"
            f"  loglik={self.log_likelihood:.4f} (sign {self.log_likelihood_sign:.4f}, "
            f"evaluative {self.log_likelihood_evaluative:.4f})  bic={self.bic:.2f}\n"
            f"  restarts={self.n_restarts}  {'converged' if self.converged else 'NOT CONVERGED'}  "
            f"xi0={self.xi0:.4f}\n"
            f"  {self.data.n_mentions} mentions, {self.n_parameters} parameters\n"
        )
        return (
            f"{head}\nOutlets:\n{self.outlets.to_string()}"
            f"\n\nSubjects:\n{self.subjects.to_string()}"
        )

    def to_dict(self) -> dict:
        """Return a plain JSON-serialisable view of the estimated parameters."""
        return {
            "outlets": [
                {
                    "outlet": name,
                    "z": row.tolist(),
                    "u": float(self.u.loc[name]),
                    **({} if self.v is None else {"v": float(self.v.loc[name])}),
                }
                for name, row in zip(self.z.index, self.z.to_numpy())
            ],
            "subjects": [
                {
                    "subject": name,
                    "a": row.tolist(),
                    "b": float(self.b.loc[name]),
                    "t": float(self.t.loc[name]),
                }
                for name, row in zip(self.a.index, self.a.to_numpy())
            ],
            "xi0": self.xi0,
            "log_likelihood": self.log_likelihood,
            "bic": self.bic,
            "n_restarts": self.n_restarts,
        }

    def __repr__(self) -> str:
        status = "converged" if self.converged else "not-converged"
        return (
            f"<NeutralFit D={self.n_dimensions} outlets={len(self.z)} subjects={len(self.a)} "
            f"{'tone ' if self.outlet_tone else ''}"
            f"loglik={self.log_likelihood:.2f} bic={self.bic:.1f} "
            f"restarts={self.n_restarts} {status}>"
        )
