"""
Unit tests for DBSCANsegmentClusterer precomputed radius-graph construction,
equivalence with dense DBSCAN, and negative-value diagnostics.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.sparse import issparse
from sklearn.cluster import DBSCAN
from sklearn.exceptions import EfficiencyWarning

from nemere.inference.templates import DBSCANsegmentClusterer


def _make_symmetric_distances(n: int, dtype: np.dtype, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Create 3 tight clusters + background noise
    pts = rng.uniform(0.0, 1.0, size=(n, 3))
    pts[: n // 4] *= 0.1
    pts[n // 4 : n // 2] = 0.5 + pts[n // 4 : n // 2] * 0.1
    diffs = pts[:, None, :] - pts[None, :, :]
    d = np.linalg.norm(diffs, axis=-1)
    d = (d / d.max()).astype(dtype)
    d = np.minimum(d, d.T)
    np.fill_diagonal(d, 0.0)
    # Identical off-diagonal pairs (explicit zero distance)
    if n >= 6:
        d[0, 1] = d[1, 0] = dtype(0.0)
        d[2, 3] = d[3, 2] = dtype(0.0)
        # Isolated noise point
        d[n - 1, :] = d[:, n - 1] = dtype(1.0)
        d[n - 1, n - 1] = dtype(0.0)
    return d


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_sparse_radius_graph_matches_dense_dbscan(dtype) -> None:
    """Chunked sparse CSR radius graph must yield identical DBSCAN labels to dense input."""
    d = _make_symmetric_distances(180, dtype)
    eps = 0.12
    # Place an exact boundary entry
    d[4, 5] = d[5, 4] = dtype(eps)

    expected = DBSCAN(eps=eps, min_samples=5, metric="precomputed").fit_predict(d)

    graph = DBSCANsegmentClusterer._build_dbscan_input(
        d, eps, sparse_min_n=64, chunk_size=37, max_density=0.5
    )
    assert issparse(graph)
    expected_dtype = np.float64 if dtype == np.float64 else np.float32
    assert graph.dtype == expected_dtype

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        actual = DBSCAN(eps=eps, min_samples=5, metric="precomputed").fit_predict(graph)

    assert not any(issubclass(w.category, EfficiencyWarning) for w in caught)
    assert np.array_equal(expected, actual)


def test_high_density_falls_back_to_dense_float32() -> None:
    """When radius-graph density exceeds max_density, fall back to dense float32 (avoiding float64 upcast)."""
    d = _make_symmetric_distances(120, np.float16, seed=7)
    eps = 0.95  # almost all pairs are within eps

    result = DBSCANsegmentClusterer._build_dbscan_input(
        d, eps, sparse_min_n=32, chunk_size=25, max_density=0.2
    )
    assert not issparse(result)
    assert result.dtype == np.float32

    expected = DBSCAN(eps=eps, min_samples=4, metric="precomputed").fit_predict(d)
    actual = DBSCAN(eps=eps, min_samples=4, metric="precomputed").fit_predict(result)
    assert np.array_equal(expected, actual)


@pytest.mark.parametrize("sparse_min_n", [1000, 16])
def test_negative_distance_raises_diagnostic_value_error(sparse_min_n: int) -> None:
    """Both dense and chunked sparse paths report shape, dtype, count, min, and coords on negative entries."""
    d = _make_symmetric_distances(64, np.float16, seed=13)
    d[17, 42] = np.float16(-0.125)
    d[42, 17] = np.float16(-0.25)

    with pytest.raises(ValueError) as exc_info:
        DBSCANsegmentClusterer._build_dbscan_input(
            d, eps=0.2, sparse_min_n=sparse_min_n, chunk_size=19
        )

    msg = str(exc_info.value)
    assert "shape=(64, 64)" in msg
    assert "dtype=float16" in msg
    assert "count_neg=2" in msg
    assert "min=-0.25" in msg
    assert "(42, 17)" in msg
