"""
Unit tests for sentiment_bias.model — the pure-numpy core.

Covers:
- pack / unpack / log_odds : parameter algebra round-trips and shapes
- bic : the formula 2*neglogl + n_params*ln(n_data)
- canonicalize   : canonical gauge and q-invariance, any D
- the two blocks' likelihoods and gradients, their symmetries, the
  probabilities, the outlet tone and the prior scale

Parameter vector layout: x = [z (m*D), a (k*D), b (k)]
Total length: (m + k) * D + k
"""

import numpy as np
import pytest
from scipy.optimize import check_grad

from sentiment_bias import model
from sentiment_bias.model import bic, canonicalize, log_odds, pack, unpack


def n_params(m: int, k: int, n_dimensions: int = 1) -> int:
    """Total parameter count for the flat optimisation vector."""
    return (m + k) * n_dimensions + k


# ---------------------------------------------------------------------------
# pack / unpack
# ---------------------------------------------------------------------------

class TestPackUnpack:
    def test_pack_length_1d(self):
        z = np.array([[1.0], [2.0], [3.0]])   # (3, 1)
        a = np.array([[0.5], [-0.5]])          # (2, 1)
        b = np.array([0.1, 0.2])               # (2,)
        assert pack(z, a, b).shape == (n_params(3, 2, 1),)

    def test_pack_length_2d(self):
        z = np.zeros((3, 2))
        a = np.zeros((2, 2))
        b = np.zeros(2)
        assert pack(z, a, b).shape == (n_params(3, 2, 2),)

    def test_pack_layout_is_z_then_a_then_b(self):
        z = np.array([[1.0], [2.0]])
        a = np.array([[3.0]])
        b = np.array([4.0])
        np.testing.assert_allclose(pack(z, a, b), [1.0, 2.0, 3.0, 4.0])

    def test_unpack_shapes_1d(self):
        x = np.arange(n_params(3, 2, 1), dtype=float)
        z, a, b = unpack(x, 3, 2, 1)
        assert z.shape == (3, 1)
        assert a.shape == (2, 1)
        assert b.shape == (2,)

    def test_unpack_shapes_2d(self):
        x = np.arange(n_params(3, 2, 2), dtype=float)
        z, a, b = unpack(x, 3, 2, 2)
        assert z.shape == (3, 2)
        assert a.shape == (2, 2)
        assert b.shape == (2,)

    def test_unpack_values(self):
        x = np.array([1.0, 2.0, 3.0, 4.0])   # m=2, k=1, D=1
        z, a, b = unpack(x, 2, 1, 1)
        np.testing.assert_allclose(z, [[1.0], [2.0]])
        np.testing.assert_allclose(a, [[3.0]])
        np.testing.assert_allclose(b, [4.0])

    def test_round_trip_1d(self):
        x = np.random.default_rng(0).normal(size=n_params(4, 3, 1))
        np.testing.assert_allclose(pack(*unpack(x, 4, 3, 1)), x)

    def test_round_trip_2d(self):
        x = np.random.default_rng(1).normal(size=n_params(4, 3, 2))
        np.testing.assert_allclose(pack(*unpack(x, 4, 3, 2)), x)

    def test_unpack_default_is_one_dimension(self):
        x = np.arange(n_params(2, 1, 1), dtype=float)
        assert unpack(x, 2, 1)[0].shape == (2, 1)


# ---------------------------------------------------------------------------
# log_odds
# ---------------------------------------------------------------------------

class TestLogOdds:
    def test_shape(self):
        z = np.zeros((4, 2))
        a = np.zeros((3, 2))
        b = np.zeros(3)
        assert log_odds(z, a, b).shape == (4, 3)

    def test_values_1d(self):
        z = np.array([[2.0], [-1.0]])
        a = np.array([[3.0], [0.5]])
        b = np.array([1.0, -1.0])
        # q[0,0] = 2*3 + 1 = 7 ; q[0,1] = 2*0.5 - 1 = 0
        # q[1,0] = -1*3 + 1 = -2 ; q[1,1] = -1*0.5 - 1 = -1.5
        np.testing.assert_allclose(log_odds(z, a, b), [[7.0, 0.0], [-2.0, -1.5]])

    def test_values_2d_sums_over_dimensions(self):
        z = np.array([[1.0, 2.0]])
        a = np.array([[3.0, 4.0]])
        b = np.array([0.5])
        # 1*3 + 2*4 + 0.5 = 11.5
        np.testing.assert_allclose(log_odds(z, a, b), [[11.5]])

    def test_baseline_shared_across_dimensions(self):
        z = np.zeros((2, 2))
        a = np.zeros((2, 2))
        b = np.array([0.7, -0.3])
        np.testing.assert_allclose(log_odds(z, a, b), [[0.7, -0.3], [0.7, -0.3]])


# ---------------------------------------------------------------------------
# bic
# ---------------------------------------------------------------------------

class TestBIC:
    """Unit tests for the BIC formula: 2*neglogl + n_params*ln(n_data)."""

    def test_known_value_zero_penalty(self):
        # ln(1) == 0, so the penalty term vanishes
        assert bic(5.0, 4, 1) == pytest.approx(10.0)

    def test_known_value_explicit(self):
        expected = 2 * 7.0 + 3 * np.log(100)
        assert bic(7.0, 3, 100) == pytest.approx(expected)

    def test_returns_float(self):
        assert isinstance(bic(1.0, 2, 10), float)

    def test_result_is_finite(self):
        assert np.isfinite(bic(5.0, 6, 50))

    def test_increases_with_more_parameters(self):
        assert bic(5.0, 10, 100) > bic(5.0, 3, 100)

    def test_increases_with_higher_neglogl(self):
        assert bic(10.0, 4, 50) > bic(2.0, 4, 50)

    def test_zero_neglogl_equals_penalty_term(self):
        assert bic(0.0, 5, 20) == pytest.approx(5 * np.log(20))


# ---------------------------------------------------------------------------
# canonicalize
# ---------------------------------------------------------------------------

class TestCanonicalize:
    """z/a/b are only identified up to z -> A(z-c), a -> A^-T a, b -> b + c.a."""

    def _q(self, z, a, b):
        """q_ij = dot(z_i, a_j) + b_j for every outlet/subject pair."""
        return z @ a.T + b[np.newaxis, :]

    def test_z_has_zero_sum_and_unit_norm(self):
        z = np.array([[3.0], [1.0], [-2.0]])
        a = np.array([[0.6], [-1.4]])
        b = np.array([0.3, -0.1])
        z_new, _, _ = canonicalize(z, a, b)
        assert z_new.sum() == pytest.approx(0.0, abs=1e-12)
        assert (z_new ** 2).sum() == pytest.approx(1.0)

    @pytest.mark.parametrize("m", [2, 3, 10, 50])
    def test_unit_norm_holds_for_any_number_of_outlets(self, m):
        rng = np.random.default_rng(0)
        z = rng.normal(size=(m, 1))
        a = np.array([[0.6], [-1.4]])
        b = np.array([0.3, -0.1])
        z_new, _, _ = canonicalize(z, a, b)
        assert (z_new ** 2).sum() == pytest.approx(1.0)
        # Unit norm, not unit variance: the two differ by sqrt(m).
        assert z_new.var() == pytest.approx(1.0 / m)

    def test_a_absorbs_the_full_scale(self):
        z = np.array([[3.0], [1.0], [-2.0]])
        a = np.array([[0.6], [-1.4]])
        b = np.array([0.3, -0.1])
        scale = np.sqrt(((z[:, 0] - z[:, 0].mean()) ** 2).sum())
        _, a_new, _ = canonicalize(z, a, b)
        np.testing.assert_allclose(np.abs(a_new[:, 0]), np.abs(a[:, 0] * scale))

    def test_q_is_invariant(self):
        z = np.array([[3.0], [1.0], [-2.0]])
        a = np.array([[0.6], [-1.4]])
        b = np.array([0.3, -0.1])
        q_before = self._q(z, a, b)
        z_new, a_new, b_new = canonicalize(z, a, b)
        assert self._q(z_new, a_new, b_new) == pytest.approx(q_before)

    def test_default_reference_is_outlet_zero_positive(self):
        z = np.array([[-3.0], [1.0], [2.0]])
        a = np.array([[0.6]])
        b = np.array([0.3])
        z_new, _, _ = canonicalize(z, a, b)
        assert z_new[0, 0] > 0

    def test_sign_reference_negative(self):
        z = np.array([[-3.0], [1.0], [2.0]])
        a = np.array([[0.6]])
        b = np.array([0.3])
        z_new, _, _ = canonicalize(z, a, b, sign_reference_idx=0, sign_reference_positive=False)
        assert z_new[0, 0] < 0

    def test_sign_reference_selects_other_outlet(self):
        z = np.array([[-3.0], [1.0], [2.0]])
        a = np.array([[0.6]])
        b = np.array([0.3])
        z_new, _, _ = canonicalize(z, a, b, sign_reference_idx=2, sign_reference_positive=False)
        assert z_new[2, 0] < 0

    def test_degenerate_single_outlet_returns_unchanged(self):
        z = np.array([[2.0]])
        a = np.array([[0.6], [-1.4]])
        b = np.array([0.3, -0.1])
        z_new, a_new, b_new = canonicalize(z, a, b)
        assert z_new is z
        assert a_new is a
        assert b_new is b

    def test_degenerate_identical_outlets_returns_unchanged(self):
        z = np.array([[2.0], [2.0]])
        a = np.array([[0.6]])
        b = np.array([0.3])
        z_new, a_new, b_new = canonicalize(z, a, b)
        assert z_new is z
        assert a_new is a
        assert b_new is b

    def test_output_shapes_preserved(self):
        z = np.array([[3.0], [1.0], [-2.0]])
        a = np.array([[0.6], [-1.4]])
        b = np.array([0.3, -0.1])
        z_new, a_new, b_new = canonicalize(z, a, b)
        assert z_new.shape == (3, 1)
        assert a_new.shape == (2, 1)
        assert b_new.shape == (2,)

    def test_matches_the_previous_1d_implementation(self):
        """Regression: the general routine must not move the 1-D gauge.

        This is the closed form the 1-D-only version used — centre, divide by
        the norm of the centred vector, then fix the sign.
        """
        rng = np.random.default_rng(3)
        for m, k in [(3, 2), (7, 4), (20, 1)]:
            z = rng.normal(size=(m, 1))
            a = rng.normal(size=(k, 1))
            b = rng.normal(size=k)

            flat = z[:, 0]
            centred = flat - flat.mean()
            scale = np.sqrt((centred ** 2).sum())
            expected_z = centred / scale
            expected_a = a[:, 0] * scale
            expected_b = b + flat.mean() * a[:, 0]
            if expected_z[0] < 0:
                expected_z, expected_a = -expected_z, -expected_a

            z_new, a_new, b_new = canonicalize(z, a, b)
            np.testing.assert_allclose(z_new[:, 0], expected_z)
            np.testing.assert_allclose(a_new[:, 0], expected_a)
            np.testing.assert_allclose(b_new, expected_b)


# ---------------------------------------------------------------------------
# canonicalize, D > 1
# ---------------------------------------------------------------------------

class TestCanonicalizeMultiDimensional:
    """In D dimensions the penalty leaves O(D) — rotations and reflections."""

    @pytest.fixture
    def params(self):
        rng = np.random.default_rng(0)
        # Columns deliberately correlated, to prove the rotation undoes it.
        z = rng.normal(size=(25, 2)) @ np.array([[1.0, 0.9], [0.0, 0.45]])
        a = rng.normal(size=(6, 2))
        b = rng.normal(size=6)
        return z, a, b

    def _q(self, z, a, b):
        return z @ a.T + b[np.newaxis, :]

    def test_each_dimension_has_zero_sum(self, params):
        z_new, _, _ = canonicalize(*params)
        np.testing.assert_allclose(z_new.sum(axis=0), [0.0, 0.0], atol=1e-12)

    def test_unit_norm_is_global_not_per_column(self, params):
        z_new, _, _ = canonicalize(*params)
        assert (z_new ** 2).sum() == pytest.approx(1.0)
        # Each column keeps its own share; they are not separately normalised.
        assert (z_new[:, 0] ** 2).sum() != pytest.approx(1.0)

    def test_columns_are_orthogonal(self, params):
        z_new, _, _ = canonicalize(*params)
        gram = z_new.T @ z_new
        assert abs(gram[0, 1]) == pytest.approx(0.0, abs=1e-12)

    def test_dimensions_ordered_by_decreasing_weight(self, params):
        z_new, _, _ = canonicalize(*params)
        gram = z_new.T @ z_new
        assert gram[0, 0] >= gram[1, 1]

    def test_q_is_invariant(self, params):
        z, a, b = params
        q_before = self._q(z, a, b)
        assert self._q(*canonicalize(z, a, b)) == pytest.approx(q_before)

    def test_is_idempotent(self, params):
        once = canonicalize(*params)
        twice = canonicalize(*once)
        for first, second in zip(once, twice):
            np.testing.assert_allclose(first, second, atol=1e-12)

    def test_rotating_the_input_does_not_change_the_output(self, params):
        """The whole point: a rotated fit canonicalizes to the same place."""
        z, a, b = params
        angle = 0.7
        cos, sin = np.cos(angle), np.sin(angle)
        rotation = np.array([[cos, -sin], [sin, cos]])

        plain = canonicalize(z, a, b)
        rotated = canonicalize(z @ rotation.T, a @ rotation.T, b)
        for first, second in zip(plain, rotated):
            np.testing.assert_allclose(first, second, atol=1e-10)

    def test_first_dimension_follows_sign_reference(self, params):
        z, a, b = params
        assert canonicalize(z, a, b, sign_reference_idx=4)[0][4, 0] > 0
        assert canonicalize(
            z, a, b, sign_reference_idx=4, sign_reference_positive=False
        )[0][4, 0] < 0

    def test_higher_dimensions_put_their_largest_component_positive(self, params):
        z_new, _, _ = canonicalize(*params)
        column = z_new[:, 1]
        assert column[np.argmax(np.abs(column))] > 0

    def test_sign_reference_does_not_touch_higher_dimensions(self, params):
        z, a, b = params
        flipped = canonicalize(z, a, b, sign_reference_positive=False)[0]
        plain = canonicalize(z, a, b)[0]
        np.testing.assert_allclose(flipped[:, 0], -plain[:, 0])
        np.testing.assert_allclose(flipped[:, 1], plain[:, 1])


# ===========================================================================
# The two blocks of the model
# ===========================================================================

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
        xi0, u_back, t_back = model.unpack_evaluative(model.pack_evaluative(0.3, u, t), M)
        assert xi0 == pytest.approx(0.3)
        np.testing.assert_array_equal(u_back, u)
        np.testing.assert_array_equal(t_back, t)

    def test_evaluative_logit_is_additive(self):
        u, t = np.array([0.0, 1.0]), np.array([0.0, 10.0, 20.0])
        xi = model.evaluative_logit(0.5, u, t)
        assert xi.shape == (2, 3)
        assert xi[1, 2] == pytest.approx(0.5 + 1.0 + 20.0)


# ---------------------------------------------------------------------------
# Likelihood values
# ---------------------------------------------------------------------------

class TestLikelihood:
    @pytest.mark.parametrize("n_dimensions", [1, 2])
    def test_reduces_to_single_multinomial_at_zero_crystal_field(self, counts, n_dimensions):
        """xi = log(2 cosh q), i.e. lambda = 0, gives the three-category multinomial exactly."""
        x = random_x(n_dimensions)
        z, a, b = model.unpack(x, M, K, n_dimensions)
        q = model.log_odds(z, a, b)
        xi = np.logaddexp(q, -q)
        n_eval = counts[..., 0] + counts[..., 2]
        n = counts.sum(axis=-1)

        total = (
            model.sign_log_likelihood(x, counts, n_dimensions, penalized=False)
            + np.sum(n_eval * xi - n * np.logaddexp(0.0, xi))
        )
        # the three-category multinomial P(c) ∝ exp(q c), without its coefficient
        s = counts[..., 2] - counts[..., 0]
        expected = np.sum(s * q - n * np.log(np.exp(q) + 1 + np.exp(-q)))
        assert total == pytest.approx(expected, rel=1e-12)

    def test_all_neutral_cell_does_not_enter_sign_block(self, counts):
        x = random_x(1)
        changed = counts.copy()
        changed[0, 0] = [0, 50, 0]
        before = counts.copy()
        before[0, 0] = [0, 7, 0]
        assert model.sign_log_likelihood(x, changed) == pytest.approx(
            model.sign_log_likelihood(x, before)
        )

    def test_sign_penalty_is_half_squared_norm(self, counts):
        x = random_x(2)
        diff = model.sign_log_likelihood(x, counts, 2, penalized=False) - model.sign_log_likelihood(
            x, counts, 2
        )
        assert diff == pytest.approx(0.5 * np.sum(x ** 2))

    def test_evaluative_penalty_leaves_xi0_free(self, counts):
        y = random_y()
        diff = model.evaluative_log_likelihood(y, counts, penalized=False) - (
            model.evaluative_log_likelihood(y, counts)
        )
        assert diff == pytest.approx(0.5 * np.sum(y[1:] ** 2))

    def test_total_is_sum_of_blocks(self, counts):
        x, y = random_x(1), random_y()
        assert model.log_likelihood(x, y, counts) == pytest.approx(
            model.sign_log_likelihood(x, counts, penalized=False)
            + model.evaluative_log_likelihood(y, counts, penalized=False)
        )

    def test_negatives_are_negated(self, counts):
        x, y = random_x(1), random_y()
        assert model.negative_sign_log_likelihood(x, counts) == -model.sign_log_likelihood(x, counts)
        assert model.negative_evaluative_log_likelihood(y, counts) == (
            -model.evaluative_log_likelihood(y, counts)
        )


# ---------------------------------------------------------------------------
# Gradients
# ---------------------------------------------------------------------------

class TestGradients:
    @pytest.mark.parametrize("n_dimensions", [1, 2])
    def test_sign_gradient_matches_finite_differences(self, counts, n_dimensions):
        x = random_x(n_dimensions)
        error = check_grad(
            model.negative_sign_log_likelihood,
            model.grad_negative_sign_log_likelihood,
            x, counts, n_dimensions,
        )
        scale = np.linalg.norm(model.grad_negative_sign_log_likelihood(x, counts, n_dimensions))
        assert error / scale < 1e-5

    def test_evaluative_gradient_matches_finite_differences(self, counts):
        y = random_y()
        error = check_grad(
            model.negative_evaluative_log_likelihood,
            model.grad_negative_evaluative_log_likelihood,
            y, counts,
        )
        scale = np.linalg.norm(model.grad_negative_evaluative_log_likelihood(y, counts))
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
        assert model.sign_log_likelihood(moved, counts, 2, penalized=False) == pytest.approx(
            model.sign_log_likelihood(x, counts, 2, penalized=False), rel=1e-12
        )

    def test_sign_penalty_invariant_under_rotation(self, counts):
        x = random_x(2)
        z, a, b = model.unpack(x, M, K, 2)
        angle = 0.9
        R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        rotated = model.pack(z @ R.T, a @ R.T, b)
        assert model.sign_log_likelihood(rotated, counts, 2) == pytest.approx(
            model.sign_log_likelihood(x, counts, 2), rel=1e-12
        )

    def test_canonicalize_leaves_q_unchanged(self, counts):
        x = random_x(2)
        z, a, b = model.unpack(x, M, K, 2)
        z2, a2, b2 = model.canonicalize(z, a, b)
        np.testing.assert_allclose(model.log_odds(z2, a2, b2), model.log_odds(z, a, b))

    def test_evaluative_block_invariant_under_shifts(self, counts):
        xi0, u, t = model.unpack_evaluative(random_y(), M)
        shifted = model.pack_evaluative(xi0 - 0.8 + 0.3, u + 0.8, t - 0.3)
        assert model.evaluative_log_likelihood(shifted, counts, penalized=False) == pytest.approx(
            model.evaluative_log_likelihood(random_y(), counts, penalized=False), rel=1e-12
        )

    def test_canonicalize_evaluative_centres_and_preserves_logits(self):
        xi0, u, t = model.unpack_evaluative(random_y(), M)
        l2, u2, t2 = model.canonicalize_evaluative(xi0, u, t)
        assert u2.sum() == pytest.approx(0.0, abs=1e-12)
        assert t2.sum() == pytest.approx(0.0, abs=1e-12)
        np.testing.assert_allclose(
            model.evaluative_logit(l2, u2, t2), model.evaluative_logit(xi0, u, t)
        )


# ---------------------------------------------------------------------------
# Probabilities
# ---------------------------------------------------------------------------

class TestProbabilities:
    def test_sum_to_one(self):
        rng = np.random.default_rng(3)
        p = model.probabilities(rng.normal(size=(M, K)), rng.normal(size=(M, K)))
        assert p.shape == (M, K, 3)
        np.testing.assert_allclose(p.sum(axis=-1), 1.0)

    def test_neutral_share_is_not_capped_at_one_third(self):
        p = model.probabilities(np.zeros((1, 1)), np.full((1, 1), -2.0))
        assert p[0, 0, 1] > 0.8

    def test_neutral_share_does_not_depend_on_q(self):
        xi = np.full((1, 3), 0.4)
        p = model.probabilities(np.array([[-3.0, 0.0, 3.0]]), xi)
        np.testing.assert_allclose(p[0, :, 1], 1 / (1 + np.exp(0.4)))

    def test_matches_single_multinomial_at_zero_crystal_field(self):
        q = np.array([[-1.2, 0.0, 0.7]])
        p = model.probabilities(q, np.logaddexp(q, -q))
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
        z, a, b, v = model.unpack_sign(x, M, K, 2, outlet_tone=True)
        assert v.shape == (M,)
        np.testing.assert_array_equal(model.pack_sign(z, a, b, v), x)

    def test_unpack_without_tone_gives_zero_v(self):
        z, a, b, v = model.unpack_sign(random_x(1), M, K, 1)
        np.testing.assert_array_equal(v, 0.0)

    def test_tone_shifts_every_subject_of_an_outlet(self):
        x = random_x_tone(1)
        z, a, b, v = model.unpack_sign(x, M, K, 1, outlet_tone=True)
        np.testing.assert_allclose(
            model.log_odds(z, a, b, v) - model.log_odds(z, a, b), np.repeat(v[:, None], K, axis=1)
        )

    def test_zero_tone_matches_model_without_tone(self, counts):
        x = random_x(2)
        with_zero = np.concatenate([x, np.zeros(M)])
        assert model.sign_log_likelihood(with_zero, counts, 2, True) == pytest.approx(
            model.sign_log_likelihood(x, counts, 2)
        )

    @pytest.mark.parametrize("n_dimensions", [1, 2])
    def test_gradient_matches_finite_differences(self, counts, n_dimensions):
        x = random_x_tone(n_dimensions)
        error = check_grad(
            model.negative_sign_log_likelihood,
            model.grad_negative_sign_log_likelihood,
            x, counts, n_dimensions, True,
        )
        scale = np.linalg.norm(model.grad_negative_sign_log_likelihood(x, counts, n_dimensions, True))
        assert error / scale < 1e-5

    def test_likelihood_invariant_under_shift_of_a(self, counts):
        """a -> a + g, v -> v - z.g leaves every q unchanged."""
        x = random_x_tone(2)
        z, a, b, v = model.unpack_sign(x, M, K, 2, outlet_tone=True)
        g = np.array([0.7, -1.3])
        moved = model.pack_sign(z, a + g, b, v - z @ g)
        assert model.sign_log_likelihood(moved, counts, 2, True, penalized=False) == pytest.approx(
            model.sign_log_likelihood(x, counts, 2, True, penalized=False), rel=1e-12
        )

    @pytest.mark.parametrize("n_dimensions", [1, 2])
    def test_canonicalize_tone_preserves_q_and_fixes_gauge(self, n_dimensions):
        z, a, b, v = model.unpack_sign(random_x_tone(n_dimensions), M, K, n_dimensions, outlet_tone=True)
        q = model.log_odds(z, a, b, v)
        z2, a2, b2, v2 = model.canonicalize_tone(z, a, b, v)
        np.testing.assert_allclose(model.log_odds(z2, a2, b2, v2), q)
        np.testing.assert_allclose(z2.sum(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(a2.sum(axis=0), 0.0, atol=1e-12)
        assert v2.sum() == pytest.approx(0.0, abs=1e-12)
        assert np.sum(z2 ** 2) == pytest.approx(1.0)

    def test_canonical_b_and_v_are_averages_of_q(self):
        z, a, b, v = model.unpack_sign(random_x_tone(2), M, K, 2, outlet_tone=True)
        q = model.log_odds(z, a, b, v)
        _, _, b2, v2 = model.canonicalize_tone(z, a, b, v)
        np.testing.assert_allclose(b2, q.mean(axis=0))
        np.testing.assert_allclose(v2, (q - b2).mean(axis=1))


# ---------------------------------------------------------------------------
# Prior scale
# ---------------------------------------------------------------------------

class TestPriorScale:
    @pytest.mark.parametrize("sigma", [0.5, 2.0])
    def test_sign_penalty_scales_as_inverse_variance(self, counts, sigma):
        x = random_x(1)
        diff = model.sign_log_likelihood(x, counts, 1, False, sigma, penalized=False) - model.sign_log_likelihood(
            x, counts, 1, False, sigma
        )
        assert diff == pytest.approx(0.5 * np.sum(x ** 2) / sigma ** 2)

    def test_flat_prior_is_unpenalised(self, counts):
        x, y = random_x(2), random_y()
        assert model.sign_log_likelihood(x, counts, 2, False, None) == pytest.approx(
            model.sign_log_likelihood(x, counts, 2, penalized=False)
        )
        assert model.evaluative_log_likelihood(y, counts, None) == pytest.approx(
            model.evaluative_log_likelihood(y, counts, penalized=False)
        )

    def test_nonpositive_scale_is_rejected(self, counts):
        with pytest.raises(ValueError, match="prior_scale"):
            model.sign_log_likelihood(random_x(1), counts, 1, False, 0.0)

    @pytest.mark.parametrize("sigma", [0.5, 3.0, None])
    def test_gradients_match_finite_differences(self, counts, sigma):
        x, y = random_x_tone(2), random_y()
        error = check_grad(
            model.negative_sign_log_likelihood, model.grad_negative_sign_log_likelihood, x, counts, 2, True, sigma
        )
        assert error / np.linalg.norm(model.grad_negative_sign_log_likelihood(x, counts, 2, True, sigma)) < 1e-5
        error = check_grad(
            model.negative_evaluative_log_likelihood, model.grad_negative_evaluative_log_likelihood, y, counts, sigma
        )
        assert error / np.linalg.norm(model.grad_negative_evaluative_log_likelihood(y, counts, sigma)) < 1e-5
