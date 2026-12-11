"""
Unit tests for sentiment_bias.estimate.fit.

`minimize` is patched out throughout, so these tests check the orchestration
around the solver — tensor building, the two blocks, canonicalization, restart
selection and BIC — without paying for a real optimisation.

The tests that actually optimise live in test_simulate.py, marked slow.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from sentiment_bias import fit, model
from sentiment_bias.results import BiasFit


def n_params(m: int, k: int, n_dimensions: int = 1) -> int:
    """Length of the sign vector [z, a, b], without the tone."""
    return (m + k) * n_dimensions + k


def record(outlet: str, subject: str, mention_type: str, n: int) -> dict:
    return {
        "outlet": outlet,
        "subject": subject,
        "mention_type": mention_type,
        "amount_of_mentions": n,
    }


def side_effect_for(m: int, k: int, n_dimensions: int = 1, *, success: bool = True):
    """Stand-in solutions for fit's calls: sign restarts, then one evaluative run."""
    rng = np.random.default_rng(7)

    def side_effect(*args, **kwargs):
        mock = MagicMock()
        mock.x = rng.uniform(-1, 1, len(kwargs["x0"]))
        mock.fun = 5.0
        mock.success = success
        return mock

    return side_effect


COUNTS = np.array(
    [
        [[3, 10, 5], [1, 20, 2]],
        [[6, 8, 1], [0, 0, 0]],
        [[2, 30, 2], [4, 1, 9]],
    ]
)


class TestFit:
    @patch("sentiment_bias.estimate.minimize")
    def test_returns_bias_fit(self, mock_min):

        mock_min.side_effect = side_effect_for(3, 2)
        assert isinstance(fit(COUNTS), BiasFit)

    @patch("sentiment_bias.estimate.minimize")
    def test_one_call_per_restart_plus_one(self, mock_min):

        mock_min.side_effect = side_effect_for(3, 2)
        fit(COUNTS, n_restarts=4, seed=0)
        assert mock_min.call_count == 5

    @pytest.mark.parametrize("n_dimensions", [1, 2])
    @patch("sentiment_bias.estimate.minimize")
    def test_x0_lengths(self, mock_min, n_dimensions):

        mock_min.side_effect = side_effect_for(3, 2, n_dimensions)
        fit(COUNTS, n_dimensions=n_dimensions, outlet_tone=False)
        sign_call, evaluative_call = mock_min.call_args_list
        assert len(sign_call.kwargs["x0"]) == n_params(3, 2, n_dimensions)
        assert len(evaluative_call.kwargs["x0"]) == 1 + 3 + 2

    @patch("sentiment_bias.estimate.minimize")
    def test_evaluative_start_is_pooled_share(self, mock_min):

        mock_min.side_effect = side_effect_for(3, 2)
        fit(COUNTS)
        y0 = mock_min.call_args_list[-1].kwargs["x0"]
        evaluative = COUNTS[..., [0, 2]].sum()
        share = (evaluative + 0.5) / (COUNTS.sum() + 1.0)
        assert y0[0] == pytest.approx(np.log(share / (1 - share)))
        np.testing.assert_array_equal(y0[1:], 0.0)

    @patch("sentiment_bias.estimate.minimize")
    def test_both_blocks_are_canonicalized(self, mock_min):

        mock_min.side_effect = side_effect_for(3, 2, 2)
        result = fit(COUNTS, n_dimensions=2)
        np.testing.assert_allclose(result.z.sum().to_numpy(), 0.0, atol=1e-12)
        assert np.linalg.norm(result.z.to_numpy()) == pytest.approx(1.0)
        assert result.u.sum() == pytest.approx(0.0, abs=1e-12)
        assert result.t.sum() == pytest.approx(0.0, abs=1e-12)

    @patch("sentiment_bias.estimate.minimize")
    def test_vectors_match_reported_parameters(self, mock_min):

        mock_min.side_effect = side_effect_for(3, 2)
        result = fit(COUNTS, outlet_tone=False)
        np.testing.assert_allclose(
            result.x,
            model.pack_sign(result.z.to_numpy(), result.a.to_numpy(), result.b.to_numpy()),
        )
        np.testing.assert_allclose(
            result.y,
            model.pack_evaluative(result.xi0, result.u.to_numpy(), result.t.to_numpy()),
        )

    @patch("sentiment_bias.estimate.minimize")
    def test_log_likelihood_is_recomputable_from_reported_parameters(self, mock_min):

        mock_min.side_effect = side_effect_for(3, 2)
        result = fit(COUNTS, outlet_tone=False)
        assert result.log_likelihood == pytest.approx(
            model.log_likelihood(result.x, result.y, COUNTS)
        )
        assert result.log_likelihood == pytest.approx(
            result.log_likelihood_sign + result.log_likelihood_evaluative
        )

    @patch("sentiment_bias.estimate.minimize")
    def test_names_are_sorted(self, mock_min):

        mock_min.side_effect = side_effect_for(3, 1)
        records = [
            record("Zeta", "X", "positive", 3),
            record("Alpha", "X", "neutral", 3),
            record("Mid", "X", "negative", 3),
        ]
        result = fit(records)
        assert list(result.z.index) == ["Alpha", "Mid", "Zeta"]
        assert list(result.u.index) == ["Alpha", "Mid", "Zeta"]

    @patch("sentiment_bias.estimate.minimize")
    def test_not_converged_if_either_block_fails(self, mock_min):

        mock_min.side_effect = side_effect_for(3, 2, success=False)
        assert not fit(COUNTS).converged

    @patch("sentiment_bias.estimate.minimize")
    def test_losses_are_sign_restarts(self, mock_min):

        mock_min.side_effect = side_effect_for(3, 2)
        assert len(fit(COUNTS, n_restarts=3, seed=0).losses) == 3

    def test_rejects_bad_arguments(self):

        with pytest.raises(ValueError):
            fit(COUNTS, n_dimensions=0)
        with pytest.raises(ValueError):
            fit(COUNTS, n_restarts=0)


class TestOutletTone:
    @patch("sentiment_bias.estimate.minimize")
    def test_tone_is_fitted_by_default(self, mock_min):

        mock_min.side_effect = side_effect_for(3, 2)
        fit(COUNTS)
        sign_call = mock_min.call_args_list[0]
        assert len(sign_call.kwargs["x0"]) == n_params(3, 2) + 3
        assert sign_call.kwargs["args"][2] is True

    @patch("sentiment_bias.estimate.minimize")
    def test_prior_scale_reaches_both_blocks(self, mock_min):

        mock_min.side_effect = side_effect_for(3, 2)
        fit(COUNTS, prior_scale=2.5)
        sign_call, evaluative_call = mock_min.call_args_list
        assert sign_call.kwargs["args"][-1] == 2.5
        assert evaluative_call.kwargs["args"][-1] == 2.5

    @patch("sentiment_bias.estimate.minimize")
    def test_without_tone_v_is_none(self, mock_min):

        mock_min.side_effect = side_effect_for(3, 2)
        result = fit(COUNTS, outlet_tone=False)
        assert result.v is None and not result.outlet_tone

    @pytest.mark.parametrize("n_dimensions", [1, 2])
    @patch("sentiment_bias.estimate.minimize")
    def test_tone_gauge_is_applied(self, mock_min, n_dimensions):

        counts = np.random.default_rng(3).integers(1, 20, size=(6, 4, 3))
        mock_min.side_effect = side_effect_for(6, 4, n_dimensions)
        result = fit(counts, n_dimensions=n_dimensions, outlet_tone=True)
        assert result.outlet_tone
        np.testing.assert_allclose(result.a.sum().to_numpy(), 0.0, atol=1e-12)
        assert result.v.sum() == pytest.approx(0.0, abs=1e-12)
        np.testing.assert_allclose(result.b.to_numpy(), result.log_odds().mean(axis=0).to_numpy())

    @patch("sentiment_bias.estimate.minimize")
    def test_tone_log_likelihood_is_recomputable(self, mock_min):

        mock_min.side_effect = side_effect_for(3, 2)
        result = fit(COUNTS, outlet_tone=True)
        assert result.log_likelihood == pytest.approx(
            model.log_likelihood(result.x, result.y, COUNTS, 1, True)
        )


class TestRestartsAndBIC:
    @patch("sentiment_bias.estimate.minimize")
    def test_lowest_loss_restart_is_kept(self, mock_min):
        rng = np.random.default_rng(0)
        sign_xs = [rng.uniform(-1, 1, n_params(3, 2) + 3) for _ in range(3)]
        funs = iter([9.0, 4.0, 7.0, 1.0])  # three sign restarts, then the evaluative run

        def side_effect(*args, **kwargs):
            mock = MagicMock()
            n = len(kwargs["x0"])
            mock.x = sign_xs.pop(0) if n == n_params(3, 2) + 3 else rng.uniform(-1, 1, n)
            mock.fun = next(funs)
            mock.success = True
            return mock

        mock_min.side_effect = side_effect
        result = fit(COUNTS, n_restarts=3, seed=0)
        assert result.losses == [9.0, 4.0, 7.0]
        assert result.loss_sign == 4.0

    @patch("sentiment_bias.estimate.minimize")
    def test_bic_formula(self, mock_min):
        mock_min.side_effect = side_effect_for(3, 2)
        result = fit(COUNTS)
        expected = 2 * (result.loss_sign + result.loss_evaluative) + result.n_parameters * np.log(COUNTS.sum())
        assert result.bic == pytest.approx(expected)

    @patch("sentiment_bias.estimate.minimize")
    def test_sign_reference_outlet(self, mock_min):
        for positive in (True, False):
            mock_min.side_effect = side_effect_for(3, 2)
            result = fit(COUNTS, sign_reference_outlet="outlet_01", sign_reference_positive=positive)
            assert (result.z.loc["outlet_01", "dim_1"] > 0) == positive


class TestWithoutNeutral:
    @patch("sentiment_bias.estimate.minimize")
    def test_only_the_sign_block_is_optimised(self, mock_min):
        mock_min.side_effect = side_effect_for(3, 2)
        fit(COUNTS, n_restarts=2, neutral=False)
        assert mock_min.call_count == 2
        assert all(call.kwargs["fun"] is model.negative_sign_log_likelihood for call in mock_min.call_args_list)

    @patch("sentiment_bias.estimate.minimize")
    def test_evaluative_parameters_are_none(self, mock_min):
        mock_min.side_effect = side_effect_for(3, 2)
        result = fit(COUNTS, neutral=False)
        assert not result.neutral
        assert result.xi0 is None and result.u is None and result.t is None and result.y is None
        assert result.outlet_tone

    @patch("sentiment_bias.estimate.minimize")
    def test_likelihood_and_bic_are_sign_block_only(self, mock_min):
        mock_min.side_effect = side_effect_for(3, 2)
        result = fit(COUNTS, neutral=False)
        assert result.log_likelihood == pytest.approx(result.log_likelihood_sign)
        assert result.log_likelihood == pytest.approx(model.log_likelihood(result.x, None, COUNTS, 1, True))
        n_evaluative = COUNTS[..., [0, 2]].sum()
        assert result.bic == pytest.approx(2 * result.loss_sign + result.n_parameters * np.log(n_evaluative))

    @patch("sentiment_bias.estimate.minimize")
    def test_sign_block_matches_the_full_fit(self, mock_min):
        mock_min.side_effect = side_effect_for(3, 2)
        full = fit(COUNTS, seed=0)
        mock_min.side_effect = side_effect_for(3, 2)
        sign_only = fit(COUNTS, seed=0, neutral=False)
        np.testing.assert_allclose(sign_only.log_odds().to_numpy(), full.log_odds().to_numpy())
