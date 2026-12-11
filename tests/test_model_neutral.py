"""
Unit tests for sentiment_bias.model_neutral.

Mirror test_model.py: the objective and its gradient, the reduction to the
original model, and the symmetries each block's likelihood must respect.
"""

import numpy as np
import pytest
from scipy.optimize import check_grad

from sentiment_bias import model
from sentiment_bias import model_neutral as mn

M, K = 6, 4


@pytest.fixture
def counts() -> np.ndarray:
    return np.random.default_rng(0).integers(0, 30, size=(M, K, 3))


def random_x(n_dimensions: int, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(M + K) * n_dimensions + K)


def random_y(seed: int = 2) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=1 + M + K)


# ---------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------

class TestPacking:
    def test_evaluative_round_trip(self):
        u, t = np.arange(M, dtype=float), np.arange(K, dtype=float) + 10
        eta0, u_back, t_back = mn.unpack_evaluative(mn.pack_evaluative(0.3, u, t), M)
        assert eta0 == pytest.approx(0.3)
        np.testing.assert_array_equal(u_back, u)
        np.testing.assert_array_equal(t_back, t)

    def test_evaluative_logit_is_additive(self):
        u, t = np.array([0.0, 1.0]), np.array([0.0, 10.0, 20.0])
        eta = mn.evaluative_logit(0.5, u, t)
        assert eta.shape == (2, 3)
        assert eta[1, 2] == pytest.approx(0.5 + 1.0 + 20.0)


# ---------------------------------------------------------------------------
# Likelihood values
# ---------------------------------------------------------------------------

class TestLikelihood:
    @pytest.mark.parametrize("n_dimensions", [1, 2])
    def test_reduces_to_original_model_at_zero_crystal_field(self, counts, n_dimensions):
        """eta = log(2 cosh q), i.e. lambda = 0, gives back model.log_likelihood exactly."""
        x = random_x(n_dimensions)
        z, a, b = model.unpack(x, M, K, n_dimensions)
        q = model.log_odds(z, a, b)
        eta = np.logaddexp(q, -q)
        n_eval = counts[..., 0] + counts[..., 2]
        n = counts.sum(axis=-1)

        total = (
            mn.sign_log_likelihood(x, counts, n_dimensions, penalized=False)
            + np.sum(n_eval * eta - n * np.logaddexp(0.0, eta))
        )
        expected = model.log_likelihood(x, counts, n_dimensions, penalized=False)
        assert total == pytest.approx(expected, rel=1e-12)

    def test_all_neutral_cell_does_not_enter_sign_block(self, counts):
        x = random_x(1)
        changed = counts.copy()
        changed[0, 0] = [0, 50, 0]
        before = counts.copy()
        before[0, 0] = [0, 7, 0]
        assert mn.sign_log_likelihood(x, changed) == pytest.approx(
            mn.sign_log_likelihood(x, before)
        )

    def test_sign_penalty_matches_original_model(self, counts):
        x = random_x(2)
        diff = mn.sign_log_likelihood(x, counts, 2, penalized=False) - mn.sign_log_likelihood(
            x, counts, 2
        )
        assert diff == pytest.approx(0.5 * np.sum(x ** 2))

    def test_evaluative_penalty_leaves_eta0_free(self, counts):
        y = random_y()
        diff = mn.evaluative_log_likelihood(y, counts, penalized=False) - (
            mn.evaluative_log_likelihood(y, counts)
        )
        assert diff == pytest.approx(0.5 * np.sum(y[1:] ** 2))

    def test_total_is_sum_of_blocks(self, counts):
        x, y = random_x(1), random_y()
        assert mn.log_likelihood(x, y, counts) == pytest.approx(
            mn.sign_log_likelihood(x, counts, penalized=False)
            + mn.evaluative_log_likelihood(y, counts, penalized=False)
        )

    def test_negatives_are_negated(self, counts):
        x, y = random_x(1), random_y()
        assert mn.negative_sign_log_likelihood(x, counts) == -mn.sign_log_likelihood(x, counts)
        assert mn.negative_evaluative_log_likelihood(y, counts) == (
            -mn.evaluative_log_likelihood(y, counts)
        )


# ---------------------------------------------------------------------------
# Gradients
# ---------------------------------------------------------------------------

class TestGradients:
    @pytest.mark.parametrize("n_dimensions", [1, 2])
    def test_sign_gradient_matches_finite_differences(self, counts, n_dimensions):
        x = random_x(n_dimensions)
        error = check_grad(
            mn.negative_sign_log_likelihood,
            mn.grad_negative_sign_log_likelihood,
            x, counts, n_dimensions,
        )
        scale = np.linalg.norm(mn.grad_negative_sign_log_likelihood(x, counts, n_dimensions))
        assert error / scale < 1e-5

    def test_evaluative_gradient_matches_finite_differences(self, counts):
        y = random_y()
        error = check_grad(
            mn.negative_evaluative_log_likelihood,
            mn.grad_negative_evaluative_log_likelihood,
            y, counts,
        )
        scale = np.linalg.norm(mn.grad_negative_evaluative_log_likelihood(y, counts))
        assert error / scale < 1e-5


# ---------------------------------------------------------------------------
# Symmetries
# ---------------------------------------------------------------------------

class TestSymmetries:
    def test_sign_block_invariant_under_affine_group(self, counts):
        """z -> A(z - c), a -> A^-T a, b -> b + a.c leaves every q, hence l_sign, unchanged."""
        x = random_x(2)
        z, a, b = model.unpack(x, M, K, 2)
        A = np.array([[2.0, 0.7], [-0.3, 0.5]])
        c = np.array([0.4, -1.1])
        moved = model.pack((z - c) @ A.T, a @ np.linalg.inv(A), b + a @ c)
        assert mn.sign_log_likelihood(moved, counts, 2, penalized=False) == pytest.approx(
            mn.sign_log_likelihood(x, counts, 2, penalized=False), rel=1e-12
        )

    def test_sign_penalty_invariant_under_rotation(self, counts):
        x = random_x(2)
        z, a, b = model.unpack(x, M, K, 2)
        angle = 0.9
        R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        rotated = model.pack(z @ R.T, a @ R.T, b)
        assert mn.sign_log_likelihood(rotated, counts, 2) == pytest.approx(
            mn.sign_log_likelihood(x, counts, 2), rel=1e-12
        )

    def test_canonicalize_leaves_q_unchanged(self, counts):
        x = random_x(2)
        z, a, b = model.unpack(x, M, K, 2)
        z2, a2, b2 = model.canonicalize(z, a, b)
        np.testing.assert_allclose(model.log_odds(z2, a2, b2), model.log_odds(z, a, b))

    def test_evaluative_block_invariant_under_shifts(self, counts):
        eta0, u, t = mn.unpack_evaluative(random_y(), M)
        shifted = mn.pack_evaluative(eta0 - 0.8 + 0.3, u + 0.8, t - 0.3)
        assert mn.evaluative_log_likelihood(shifted, counts, penalized=False) == pytest.approx(
            mn.evaluative_log_likelihood(random_y(), counts, penalized=False), rel=1e-12
        )

    def test_canonicalize_evaluative_centres_and_preserves_logits(self):
        eta0, u, t = mn.unpack_evaluative(random_y(), M)
        l2, u2, t2 = mn.canonicalize_evaluative(eta0, u, t)
        assert u2.sum() == pytest.approx(0.0, abs=1e-12)
        assert t2.sum() == pytest.approx(0.0, abs=1e-12)
        np.testing.assert_allclose(
            mn.evaluative_logit(l2, u2, t2), mn.evaluative_logit(eta0, u, t)
        )


# ---------------------------------------------------------------------------
# Probabilities
# ---------------------------------------------------------------------------

class TestProbabilities:
    def test_sum_to_one(self):
        rng = np.random.default_rng(3)
        p = mn.probabilities(rng.normal(size=(M, K)), rng.normal(size=(M, K)))
        assert p.shape == (M, K, 3)
        np.testing.assert_allclose(p.sum(axis=-1), 1.0)

    def test_neutral_share_is_not_capped_at_one_third(self):
        p = mn.probabilities(np.zeros((1, 1)), np.full((1, 1), -2.0))
        assert p[0, 0, 1] > 0.8

    def test_neutral_share_does_not_depend_on_q(self):
        eta = np.full((1, 3), 0.4)
        p = mn.probabilities(np.array([[-3.0, 0.0, 3.0]]), eta)
        np.testing.assert_allclose(p[0, :, 1], 1 / (1 + np.exp(0.4)))

    def test_matches_original_model_at_zero_crystal_field(self):
        q = np.array([[-1.2, 0.0, 0.7]])
        p = mn.probabilities(q, np.logaddexp(q, -q))
        weights = np.stack([np.exp(-q), np.ones_like(q), np.exp(q)], axis=-1)
        np.testing.assert_allclose(p, weights / weights.sum(axis=-1, keepdims=True))


# ---------------------------------------------------------------------------
# Outlet tone
# ---------------------------------------------------------------------------

def random_x_tone(n_dimensions: int, seed: int = 4) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(M + K) * n_dimensions + K + M)


class TestOutletTone:
    def test_pack_unpack_round_trip(self):
        x = random_x_tone(2)
        z, a, b, c = mn.unpack_sign(x, M, K, 2, outlet_tone=True)
        assert c.shape == (M,)
        np.testing.assert_array_equal(mn.pack_sign(z, a, b, c), x)

    def test_unpack_without_tone_gives_zero_c(self):
        z, a, b, c = mn.unpack_sign(random_x(1), M, K, 1)
        np.testing.assert_array_equal(c, 0.0)

    def test_tone_shifts_every_subject_of_an_outlet(self):
        x = random_x_tone(1)
        z, a, b, c = mn.unpack_sign(x, M, K, 1, outlet_tone=True)
        np.testing.assert_allclose(
            mn.sign_log_odds(z, a, b, c) - mn.sign_log_odds(z, a, b), np.repeat(c[:, None], K, axis=1)
        )

    def test_zero_tone_matches_model_without_tone(self, counts):
        x = random_x(2)
        with_zero = np.concatenate([x, np.zeros(M)])
        assert mn.sign_log_likelihood(with_zero, counts, 2, True) == pytest.approx(
            mn.sign_log_likelihood(x, counts, 2)
        )

    @pytest.mark.parametrize("n_dimensions", [1, 2])
    def test_gradient_matches_finite_differences(self, counts, n_dimensions):
        x = random_x_tone(n_dimensions)
        error = check_grad(
            mn.negative_sign_log_likelihood,
            mn.grad_negative_sign_log_likelihood,
            x, counts, n_dimensions, True,
        )
        scale = np.linalg.norm(mn.grad_negative_sign_log_likelihood(x, counts, n_dimensions, True))
        assert error / scale < 1e-5

    def test_likelihood_invariant_under_shift_of_a(self, counts):
        """a -> a + g, c -> c - z.g leaves every q unchanged."""
        x = random_x_tone(2)
        z, a, b, c = mn.unpack_sign(x, M, K, 2, outlet_tone=True)
        g = np.array([0.7, -1.3])
        moved = mn.pack_sign(z, a + g, b, c - z @ g)
        assert mn.sign_log_likelihood(moved, counts, 2, True, penalized=False) == pytest.approx(
            mn.sign_log_likelihood(x, counts, 2, True, penalized=False), rel=1e-12
        )

    @pytest.mark.parametrize("n_dimensions", [1, 2])
    def test_canonicalize_tone_preserves_q_and_fixes_gauge(self, n_dimensions):
        z, a, b, c = mn.unpack_sign(random_x_tone(n_dimensions), M, K, n_dimensions, outlet_tone=True)
        q = mn.sign_log_odds(z, a, b, c)
        z2, a2, b2, c2 = mn.canonicalize_tone(z, a, b, c)
        np.testing.assert_allclose(mn.sign_log_odds(z2, a2, b2, c2), q)
        np.testing.assert_allclose(z2.sum(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(a2.sum(axis=0), 0.0, atol=1e-12)
        assert c2.sum() == pytest.approx(0.0, abs=1e-12)
        assert np.sum(z2 ** 2) == pytest.approx(1.0)

    def test_canonical_b_and_c_are_averages_of_q(self):
        z, a, b, c = mn.unpack_sign(random_x_tone(2), M, K, 2, outlet_tone=True)
        q = mn.sign_log_odds(z, a, b, c)
        _, _, b2, c2 = mn.canonicalize_tone(z, a, b, c)
        np.testing.assert_allclose(b2, q.mean(axis=0))
        np.testing.assert_allclose(c2, (q - b2).mean(axis=1))


# ---------------------------------------------------------------------------
# Prior scale
# ---------------------------------------------------------------------------

class TestPriorScale:
    @pytest.mark.parametrize("sigma", [0.5, 2.0])
    def test_sign_penalty_scales_as_inverse_variance(self, counts, sigma):
        x = random_x(1)
        diff = mn.sign_log_likelihood(x, counts, 1, False, sigma, penalized=False) - mn.sign_log_likelihood(
            x, counts, 1, False, sigma
        )
        assert diff == pytest.approx(0.5 * np.sum(x ** 2) / sigma ** 2)

    def test_flat_prior_is_unpenalised(self, counts):
        x, y = random_x(2), random_y()
        assert mn.sign_log_likelihood(x, counts, 2, False, None) == pytest.approx(
            mn.sign_log_likelihood(x, counts, 2, penalized=False)
        )
        assert mn.evaluative_log_likelihood(y, counts, None) == pytest.approx(
            mn.evaluative_log_likelihood(y, counts, penalized=False)
        )

    def test_nonpositive_scale_is_rejected(self, counts):
        with pytest.raises(ValueError, match="prior_scale"):
            mn.sign_log_likelihood(random_x(1), counts, 1, False, 0.0)

    @pytest.mark.parametrize("sigma", [0.5, 3.0, None])
    def test_gradients_match_finite_differences(self, counts, sigma):
        x, y = random_x_tone(2), random_y()
        error = check_grad(
            mn.negative_sign_log_likelihood, mn.grad_negative_sign_log_likelihood, x, counts, 2, True, sigma
        )
        assert error / np.linalg.norm(mn.grad_negative_sign_log_likelihood(x, counts, 2, True, sigma)) < 1e-5
        error = check_grad(
            mn.negative_evaluative_log_likelihood, mn.grad_negative_evaluative_log_likelihood, y, counts, sigma
        )
        assert error / np.linalg.norm(mn.grad_negative_evaluative_log_likelihood(y, counts, sigma)) < 1e-5
