# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Tests for the Mixture distribution."""

__author__ = ["VividhDesign"]

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from skpro.distributions import HistogramQPD, Mixture, Normal
from skpro.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(Mixture),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_mixture_scalar_respects_weights():
    """Scalar mixture moments, pdf and cdf must use the mixture weights."""
    w = [0.9, 0.1]
    m = Mixture([Normal(mu=0, sigma=1), Normal(mu=10, sigma=1)], weights=w)

    assert m.ndim == 0
    # mean = sum w_i mu_i; var = sum w_i (sigma_i^2 + mu_i^2) - mean^2
    np.testing.assert_allclose(m.mean(), 1.0)
    np.testing.assert_allclose(m.var(), 0.9 * 1 + 0.1 * 101 - 1.0)

    x = 5.0
    np.testing.assert_allclose(m.cdf(x), w[0] * norm.cdf(x) + w[1] * norm.cdf(x - 10))
    np.testing.assert_allclose(m.pdf(x), w[0] * norm.pdf(x) + w[1] * norm.pdf(x - 10))


@pytest.mark.skipif(
    not run_test_for_class(Mixture),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_mixture_iat_matches_array_entry():
    """A scalar entry from iat must agree with the corresponding array entry."""
    n1 = Normal(mu=[[0.0, 1.0], [2.0, 3.0]], sigma=1)
    n2 = Normal(mu=[[10.0, 11.0], [12.0, 13.0]], sigma=2)
    m = Mixture([n1, n2], weights=[0.7, 0.3])

    x = np.full((2, 2), 4.0)
    s = m.iat[1, 0]
    np.testing.assert_allclose(s.mean(), m.mean().iloc[1, 0])
    np.testing.assert_allclose(s.var(), m.var().iloc[1, 0])
    np.testing.assert_allclose(s.cdf(4.0), m.cdf(x).iloc[1, 0])
    np.testing.assert_allclose(s.pdf(4.0), m.pdf(x).iloc[1, 0])


@pytest.mark.skipif(
    not run_test_for_class(Mixture),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "columns",
    [pd.Index(["z", "a"]), pd.Index(["a", "a"])],
    ids=["unsorted", "duplicate"],
)
def test_mixture_preserves_column_order_and_duplicates(columns):
    """Mixture moments, cdf and pdf must preserve unsorted or duplicate columns."""
    index = pd.Index([30, 10])
    n1 = Normal(mu=[[1.0, 2.0], [3.0, 4.0]], sigma=1.0, index=index, columns=columns)
    n2 = Normal(mu=[[5.0, 6.0], [7.0, 8.0]], sigma=2.0, index=index, columns=columns)
    m = Mixture([n1, n2], weights=[0.5, 0.5])

    x = np.full((2, 2), 4.0)
    for res in (m.mean(), m.var(), m.cdf(x), m.pdf(x)):
        assert res.shape == (2, 2)
        pd.testing.assert_index_equal(res.index, index)
        pd.testing.assert_index_equal(res.columns, columns)

    np.testing.assert_allclose(m.mean().to_numpy(), [[3.0, 4.0], [5.0, 6.0]])
    np.testing.assert_allclose(m.iat[1, 0].mean(), m.mean().iloc[1, 0])
    np.testing.assert_allclose(m.iat[1, 0].var(), m.var().iloc[1, 0])
    np.testing.assert_allclose(m.iat[1, 0].cdf(4.0), m.cdf(x).iloc[1, 0])
    np.testing.assert_allclose(m.iat[1, 0].pdf(4.0), m.pdf(x).iloc[1, 0])


@pytest.mark.skipif(
    not run_test_for_class(HistogramQPD),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_histogram_qpd_mass_tails_preserves_reordered_columns():
    """HistogramQPD with Mixture-backed tails must preserve reordered columns."""
    idx = pd.MultiIndex.from_product(
        [[0.1, 0.5, 0.9], [10, 20, 30]], names=["quantile", "sample"]
    )
    q = pd.DataFrame(
        [[0, 1], [2, 3], [4, 5], [1, 2], [4, 5], [7, 8], [2, 3], [6, 7], [10, 11]],
        index=idx,
        columns=["a", "b"],
    )
    cols = pd.Index(["b", "a"])
    rows = pd.Index([30, 10])
    d = HistogramQPD(q, tails="mass", index=rows, columns=cols)

    mean = d.mean()
    pd.testing.assert_index_equal(mean.index, rows)
    pd.testing.assert_index_equal(mean.columns, cols)
    np.testing.assert_allclose(mean.to_numpy(), [[8.0, 7.0], [2.0, 1.0]])
    np.testing.assert_allclose(d.iloc[[1], [0]].mean().iloc[0, 0], mean.iloc[1, 0])
