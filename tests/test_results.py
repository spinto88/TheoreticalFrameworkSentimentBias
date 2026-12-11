"""
Unit tests for sentiment_bias.results.BiasFit.

BiasFit is built by fit(), but it is a plain frozen dataclass, so these tests
construct it directly with known parameters — no optimiser involved.
"""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from sentiment_bias import model
from sentiment_bias.data import from_array
from sentiment_bias.results import BiasFit, dimension_columns

OUTLETS, SUBJECTS = ["A", "B", "C"], ["X", "Y"]
U, T, XI0 = np.array([0.4, -0.1, -0.3]), np.array([0.2, -0.2]), -0.7
V = np.array([0.3, -0.1, -0.2])


def make_fit(n_dimensions: int = 1, *, tone: bool = False, neutral: bool = True) -> BiasFit:
    """Assemble a BiasFit from raw arrays, the way fit() does."""
    rng = np.random.default_rng(0)
    z = rng.normal(size=(3, n_dimensions))
    a = rng.normal(size=(2, n_dimensions))
    b = rng.normal(size=2)
    v = V if tone else None
    counts = rng.integers(0, 20, size=(3, 2, 3))
    columns = dimension_columns(n_dimensions)
    o = pd.Index(OUTLETS, name="outlet")
    s = pd.Index(SUBJECTS, name="subject")
    evaluative = dict(
        xi0=XI0,
        u=pd.Series(U, index=o, name="u"),
        t=pd.Series(T, index=s, name="t"),
        y=model.pack_evaluative(XI0, U, T),
        loss_evaluative=2.0,
        log_likelihood_evaluative=-2.0,
    ) if neutral else {}
    return BiasFit(
        z=pd.DataFrame(z, index=o, columns=columns),
        a=pd.DataFrame(a, index=s, columns=columns),
        b=pd.Series(b, index=s, name="b"),
        loss_sign=1.0,
        log_likelihood_sign=-1.0,
        log_likelihood=-3.0 if neutral else -1.0,
        bic=10.0,
        n_dimensions=n_dimensions,
        n_restarts=1,
        converged=True,
        losses=[1.0],
        data=from_array(counts, outlets=OUTLETS, subjects=SUBJECTS),
        x=model.pack_sign(z, a, b, v),
        v=None if v is None else pd.Series(v, index=o, name="v"),
        **evaluative,
    )


class TestDimensionColumns:
    def test_one_dimension(self):
        assert dimension_columns(1) == ["dim_1"]

    def test_labels_are_one_based(self):
        assert dimension_columns(3) == ["dim_1", "dim_2", "dim_3"]


class TestStructure:
    def test_z_and_a_are_frames_indexed_by_name(self):
        result = make_fit(2)
        assert list(result.z.index) == OUTLETS and result.z.index.name == "outlet"
        assert list(result.a.index) == SUBJECTS and result.a.index.name == "subject"
        assert list(result.z.columns) == ["dim_1", "dim_2"]

    def test_b_is_a_series(self):
        assert isinstance(make_fit().b, pd.Series)

    def test_is_frozen(self):
        with pytest.raises(AttributeError):
            make_fit().bic = 0.0

    def test_flags(self):
        assert make_fit().neutral and not make_fit().outlet_tone
        assert make_fit(tone=True).outlet_tone
        assert not make_fit(neutral=False).neutral


class TestFullModel:
    def test_outlets_joins_z_and_u(self):
        assert list(make_fit().outlets.columns) == ["dim_1", "u"]

    def test_subjects_joins_a_b_t(self):
        assert list(make_fit(2).subjects.columns) == ["dim_1", "dim_2", "b", "t"]

    def test_n_parameters(self):
        assert make_fit(2).n_parameters == (3 + 2) * 2 + 2 + 1 + 3 + 2

    def test_log_odds(self):
        result = make_fit()
        expected = model.log_odds(result.z.to_numpy(), result.a.to_numpy(), result.b.to_numpy())
        np.testing.assert_allclose(result.log_odds().to_numpy(), expected)
        assert list(result.log_odds().index) == OUTLETS
        assert list(result.log_odds().columns) == SUBJECTS

    def test_neutral_fraction(self):
        frame = make_fit().neutral_fraction()
        assert frame.loc["A", "X"] == pytest.approx(1 / (1 + np.exp(XI0 + 0.4 + 0.2)))

    def test_probabilities_sum_to_one_and_match_neutral_fraction(self):
        result = make_fit()
        p = result.probabilities()
        np.testing.assert_allclose(p.sum(axis=-1), 1.0)
        np.testing.assert_allclose(p[..., 1], result.neutral_fraction().to_numpy())

    def test_to_dict_is_json_serialisable(self):
        payload = make_fit(2).to_dict()
        json.dumps(payload)
        assert payload["outlets"][0]["u"] == pytest.approx(0.4)
        assert payload["subjects"][1]["t"] == pytest.approx(-0.2)
        assert payload["xi0"] == pytest.approx(XI0)
        assert len(payload["outlets"][0]["z"]) == 2

    def test_summary_and_repr(self):
        result = make_fit()
        assert result.summary().startswith("BiasFit: D=1")
        assert "xi0=" in result.summary()
        assert repr(result).startswith("<BiasFit D=1")


class TestOutletTone:
    def test_outlets_include_v(self):
        assert list(make_fit(tone=True).outlets.columns) == ["dim_1", "v", "u"]

    def test_n_parameters_counts_tone(self):
        assert make_fit(tone=True).n_parameters == make_fit().n_parameters + 3

    def test_log_odds_adds_v(self):
        diff = make_fit(tone=True).log_odds() - make_fit().log_odds()
        np.testing.assert_allclose(diff.to_numpy(), np.repeat(V[:, None], 2, axis=1))

    def test_to_dict_includes_v(self):
        assert make_fit(tone=True).to_dict()["outlets"][0]["v"] == pytest.approx(0.3)
        assert "v" not in make_fit().to_dict()["outlets"][0]


class TestWithoutNeutral:
    def test_outlets_and_subjects_omit_evaluative_parameters(self):
        result = make_fit(tone=True, neutral=False)
        assert list(result.outlets.columns) == ["dim_1", "v"]
        assert list(result.subjects.columns) == ["dim_1", "b"]

    def test_n_parameters_is_sign_block_only(self):
        assert make_fit(neutral=False).n_parameters == (3 + 2) + 2

    def test_log_odds_still_available(self):
        np.testing.assert_allclose(
            make_fit(neutral=False).log_odds().to_numpy(), make_fit().log_odds().to_numpy()
        )

    @pytest.mark.parametrize("method", ["evaluative_logit", "neutral_fraction", "probabilities"])
    def test_evaluative_quantities_raise(self, method):
        with pytest.raises(ValueError, match="neutral=False"):
            getattr(make_fit(neutral=False), method)()

    def test_to_dict_omits_evaluative_parameters(self):
        payload = make_fit(neutral=False).to_dict()
        json.dumps(payload)
        assert "xi0" not in payload
        assert "u" not in payload["outlets"][0]
        assert "t" not in payload["subjects"][0]

    def test_summary_and_repr_say_so(self):
        result = make_fit(neutral=False)
        assert "neutral mentions ignored" in result.summary()
        assert "xi0" not in result.summary()
        assert "no-neutral" in repr(result)
