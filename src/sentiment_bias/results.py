"""The fitted-model container returned by :func:`sentiment_bias.fit`."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from sentiment_bias import model
from sentiment_bias.data import MentionTensor

__all__ = ["BiasFit", "dimension_columns"]


def dimension_columns(n_dimensions: int) -> list[str]:
    """Return the column labels used for latent dimensions."""
    return [f"dim_{d + 1}" for d in range(n_dimensions)]


@dataclass(frozen=True)
class BiasFit:
    """Estimated parameters and diagnostics of the model of the paper.

    Returned by :func:`sentiment_bias.fit`. The model has two independent
    blocks (see :mod:`sentiment_bias.model`): the sign block ``q_ij =
    dot(z[i], a[j]) + b[j] + v[i]``, fitted on evaluative mentions only, and
    the evaluative block ``xi_ij = xi0 + u[i] + t[j]``, the logit of the
    share of evaluative (non-neutral) mentions.

    Attributes:
        z: Ideological positions of the outlets, indexed by outlet, one
            column per dimension (``dim_1``, …).
        a: Ideological positions of the subjects, same columns as ``z``.
        b: Context of each subject.
        loss_sign: Minimised negative penalised log-likelihood of the sign
            block, at the optimiser's solution (before canonicalization).
        log_likelihood_sign: Unpenalised sign-block log-likelihood.
        log_likelihood: Unpenalised log-likelihood of the whole model,
            ``log_likelihood_sign + log_likelihood_evaluative``. Depends on
            the parameters only through ``q`` and ``xi``, so it is
            gauge-invariant and can be recomputed from the reported values.
        bic: Approximate BIC (lower is better), from the penalised losses.
        n_dimensions: Number of latent dimensions D.
        n_restarts: Number of sign-block restarts.
        converged: Whether every block reported success.
        losses: Final sign-block loss of every restart.
        data: The mention counts that were fitted.
        x: Sign-block vector ``[z, a, b]`` (plus ``v``), after
            canonicalization.
        v: Tone of each outlet, summing to zero: how much more positive than
            average it is with every subject alike. None if fitted with
            ``outlet_tone=False``.
        xi0: Global logit of the evaluative share.
        u: Valence propensity of each outlet, summing to zero. High ``u``
            means *more* evaluative, i.e. *fewer* neutral mentions; it is
            net of ``t`` and so not the ranking of raw neutral shares.
        t: Valence each subject draws, summing to zero.
        y: Evaluative-block vector ``[xi0, u, t]``, after canonicalization.
        loss_evaluative: Minimised negative penalised log-likelihood of the
            evaluative block.
        log_likelihood_evaluative: Unpenalised evaluative-block
            log-likelihood.

    ``xi0``, ``u``, ``t``, ``y`` and the evaluative losses are None when
    fitted with ``neutral=False``.
    """

    z: pd.DataFrame
    a: pd.DataFrame
    b: pd.Series
    loss_sign: float
    log_likelihood_sign: float
    log_likelihood: float
    bic: float
    n_dimensions: int
    n_restarts: int
    converged: bool
    losses: list[float]
    data: MentionTensor
    x: NDArray[np.float64]
    v: pd.Series | None = None
    xi0: float | None = None
    u: pd.Series | None = None
    t: pd.Series | None = None
    y: NDArray[np.float64] | None = None
    loss_evaluative: float | None = None
    log_likelihood_evaluative: float | None = None

    @property
    def outlet_tone(self) -> bool:
        """Whether the sign block includes the outlet tone ``v``."""
        return self.v is not None

    @property
    def neutral(self) -> bool:
        """Whether the evaluative block (``xi0``, ``u``, ``t``) was fitted."""
        return self.u is not None

    @property
    def outlets(self) -> pd.DataFrame:
        """``z``, ``v`` and ``u`` (those fitted) joined, one row per outlet."""
        frame = self.z
        for column in (self.v, self.u):
            if column is not None:
                frame = frame.join(column)
        return frame

    @property
    def subjects(self) -> pd.DataFrame:
        """``a``, ``b`` and ``t`` (if fitted) joined, one row per subject."""
        frame = self.a.join(self.b)
        return frame if self.t is None else frame.join(self.t)

    @property
    def n_parameters(self) -> int:
        """Raw parameter count, without discounting gauge directions.

        ``(m + k) * D + k``, plus ``m`` with the tone, plus ``1 + m + k``
        with the evaluative block.
        """
        m, k = len(self.z), len(self.a)
        n = (m + k) * self.n_dimensions + k
        if self.outlet_tone:
            n += m
        if self.neutral:
            n += 1 + m + k
        return n

    def log_odds(self) -> pd.DataFrame:
        """Fitted sign log-odds ``q_ij``, outlets by subjects."""
        q = model.log_odds(
            self.z.to_numpy(), self.a.to_numpy(), self.b.to_numpy(),
            None if self.v is None else self.v.to_numpy(),
        )
        return pd.DataFrame(q, index=self.z.index, columns=self.a.index)

    def evaluative_logit(self) -> pd.DataFrame:
        """Fitted evaluative logits ``xi_ij``, outlets by subjects."""
        self._require_neutral("evaluative_logit")
        xi = model.evaluative_logit(self.xi0, self.u.to_numpy(), self.t.to_numpy())
        return pd.DataFrame(xi, index=self.z.index, columns=self.a.index)

    def neutral_fraction(self) -> pd.DataFrame:
        """Fitted probability of a neutral mention, outlets by subjects."""
        return 1.0 / (1.0 + np.exp(self.evaluative_logit()))

    def probabilities(self) -> NDArray[np.float64]:
        """Fitted category probabilities, shape ``(m, k, 3)`` (neg, neu, pos)."""
        return model.probabilities(
            self.log_odds().to_numpy(), self.evaluative_logit().to_numpy()
        )

    def _require_neutral(self, name: str) -> None:
        if not self.neutral:
            raise ValueError(f"{name} needs the evaluative block, which was not fitted (neutral=False)")

    def _flags(self) -> str:
        return "".join([
            ", outlet tone" if self.outlet_tone else ", no tone",
            "" if self.neutral else ", neutral mentions ignored",
        ])

    def summary(self) -> str:
        """Return a human-readable multi-line summary of the fit."""
        loglik = f"  loglik={self.log_likelihood:.4f}"
        if self.neutral:
            loglik += (
                f" (sign {self.log_likelihood_sign:.4f}, "
                f"evaluative {self.log_likelihood_evaluative:.4f})"
            )
        head = (
            f"BiasFit: D={self.n_dimensions}, {len(self.z)} outlets, {len(self.a)} subjects"
            f"{self._flags()}\n"
            f"{loglik}  bic={self.bic:.2f}\n"
            f"  restarts={self.n_restarts}  {'converged' if self.converged else 'NOT CONVERGED'}"
            f"{f'  xi0={self.xi0:.4f}' if self.neutral else ''}\n"
            f"  {self.data.n_mentions} mentions, {self.n_parameters} parameters\n"
        )
        return (
            f"{head}\nOutlets:\n{self.outlets.to_string()}"
            f"\n\nSubjects:\n{self.subjects.to_string()}"
        )

    def to_dict(self) -> dict:
        """Return a plain JSON-serialisable view of the estimated parameters."""

        def scalars(series_by_name: dict[str, pd.Series | None], name: str) -> dict:
            return {
                key: float(series.loc[name])
                for key, series in series_by_name.items()
                if series is not None
            }

        result = {
            "outlets": [
                {"outlet": name, "z": row.tolist(), **scalars({"v": self.v, "u": self.u}, name)}
                for name, row in zip(self.z.index, self.z.to_numpy())
            ],
            "subjects": [
                {
                    "subject": name,
                    "a": row.tolist(),
                    "b": float(self.b.loc[name]),
                    **scalars({"t": self.t}, name),
                }
                for name, row in zip(self.a.index, self.a.to_numpy())
            ],
            "log_likelihood": self.log_likelihood,
            "bic": self.bic,
            "n_restarts": self.n_restarts,
        }
        if self.neutral:
            result["xi0"] = self.xi0
        return result

    def __repr__(self) -> str:
        status = "converged" if self.converged else "not-converged"
        return (
            f"<BiasFit D={self.n_dimensions} outlets={len(self.z)} subjects={len(self.a)}"
            f"{' tone' if self.outlet_tone else ''}{'' if self.neutral else ' no-neutral'} "
            f"loglik={self.log_likelihood:.2f} bic={self.bic:.1f} "
            f"restarts={self.n_restarts} {status}>"
        )
