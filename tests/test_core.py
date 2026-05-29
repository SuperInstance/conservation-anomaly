"""Tests for core spectral computations."""

import numpy as np
import networkx as nx
import pytest

from conservation_anomaly.core import (
    laplacian_matrix,
    conservation_ratio,
    fiedler_vector,
    fiedler_partition,
    alignment_coefficient,
    eigenvalue_spectrum,
)


def _complete_graph(n=5):
    return nx.complete_graph(n)


def _path_graph(n=5):
    return nx.path_graph(n)


def _disconnected_graph():
    G = nx.Graph()
    G.add_nodes_from(range(4))
    G.add_edges_from([(0, 1), (2, 3)])
    return G


class TestLaplacian:
    def test_complete_graph_laplacian(self):
        L = laplacian_matrix(_complete_graph(4))
        expected = np.array([
            [3, -1, -1, -1],
            [-1, 3, -1, -1],
            [-1, -1, 3, -1],
            [-1, -1, -1, 3],
        ], dtype=float)
        np.testing.assert_allclose(L, expected)

    def test_normalized_laplacian(self):
        L = laplacian_matrix(_complete_graph(3), normalized=True)
        # For K3: D = diag(2,2,2), L_sym should have 1 on diag, -0.5 off diag
        expected = np.array([
            [1, -0.5, -0.5],
            [-0.5, 1, -0.5],
            [-0.5, -0.5, 1],
        ])
        np.testing.assert_allclose(L, expected, atol=1e-10)

    def test_adjacency_matrix_input(self):
        A = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)
        L = laplacian_matrix(A)
        expected = np.array([
            [2, -1, -1],
            [-1, 2, -1],
            [-1, -1, 2],
        ], dtype=float)
        np.testing.assert_allclose(L, expected)


class TestConservationRatio:
    def test_complete_graph_high_cr(self):
        cr = conservation_ratio(_complete_graph(5))
        assert cr > 0.9  # Complete graphs have CR ≈ 1

    def test_path_graph_moderate_cr(self):
        cr = conservation_ratio(_path_graph(5))
        assert cr > 0

    def test_disconnected_graph_zero_cr(self):
        cr = conservation_ratio(_disconnected_graph())
        assert cr == 0.0  # λ₂ = 0 for disconnected

    def test_single_node(self):
        G = nx.Graph()
        G.add_node(0)
        assert conservation_ratio(G) == 0.0


class TestFiedler:
    def test_fiedler_vector_length(self):
        fv = fiedler_vector(_path_graph(5))
        assert len(fv) == 5

    def test_fiedler_partition_two_groups(self):
        a, b = fiedler_partition(_path_graph(5))
        assert len(a) + len(b) == 5
        assert len(a) > 0
        assert len(b) > 0

    def test_eigenvalue_spectrum_sorted(self):
        ev, _ = eigenvalue_spectrum(_complete_graph(5))
        assert ev[0] == pytest.approx(0.0, abs=1e-10)
        assert all(ev[i] <= ev[i + 1] for i in range(len(ev) - 1))


class TestAlignmentCoefficient:
    def test_self_alignment(self):
        G = _complete_graph(5)
        assert alignment_coefficient(G, G) == pytest.approx(1.0, abs=1e-6)

    def test_different_graphs(self):
        G1 = _complete_graph(5)
        G2 = _path_graph(5)
        ac = alignment_coefficient(G1, G2)
        assert 0.0 <= ac <= 1.0

    def test_size_mismatch_raises(self):
        with pytest.raises(ValueError):
            alignment_coefficient(_complete_graph(3), _complete_graph(5))
