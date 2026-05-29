"""Tests for AnomalyDetector."""

import numpy as np
import networkx as nx
import pytest

from conservation_anomaly.detector import AnomalyDetector
from conservation_anomaly.core import conservation_ratio


def _star_graph(n=6):
    return nx.star_graph(n - 1)


def _perturbed_complete(n=5, remove_edges=2):
    """Create a complete graph with some edges removed."""
    G = nx.complete_graph(n)
    edges = list(G.edges())
    np.random.seed(42)
    to_remove = np.random.choice(len(edges), size=min(remove_edges, len(edges)), replace=False)
    for idx in to_remove:
        u, v = edges[idx]
        G.remove_edge(u, v)
    return G


class TestAnomalyDetector:
    def test_fit_sets_baseline(self):
        det = AnomalyDetector()
        G = nx.cycle_graph(5)
        det.fit(G)
        assert det.baseline_cr is not None
        assert det.baseline_cr > 0

    def test_detect_no_anomalies(self):
        det = AnomalyDetector(threshold=0.3)
        baseline = nx.complete_graph(5)
        det.fit(baseline)
        # Same structure should not be anomalous
        results = det.detect([nx.complete_graph(5)])
        assert len(results) == 1
        assert not results[0]["is_anomaly"]

    def test_detect_anomalies(self):
        det = AnomalyDetector(threshold=0.3)
        baseline = nx.cycle_graph(8)
        det.fit(baseline)
        # Path graphs have much lower CR than cycle graphs
        results = det.detect([nx.path_graph(8)])
        assert any(r["is_anomaly"] for r in results)

    def test_detect_without_fit_raises(self):
        det = AnomalyDetector()
        with pytest.raises(RuntimeError):
            det.detect([nx.complete_graph(5)])

    def test_explain(self):
        det = AnomalyDetector()
        baseline = nx.complete_graph(5)
        det.fit(baseline)

        # Create a clearly different graph
        G_test = nx.path_graph(5)
        explanation = det.explain(G_test, top_k=3)

        assert "node_contributions" in explanation
        assert "partition_changes" in explanation
        assert "top_edges" in explanation
        assert len(explanation["node_contributions"]) <= 3
        assert "baseline_eigenvalues" in explanation
        assert "test_eigenvalues" in explanation

    def test_explain_without_fit_raises(self):
        det = AnomalyDetector()
        with pytest.raises(RuntimeError):
            det.explain(nx.complete_graph(5))

    def test_explain_size_mismatch_raises(self):
        det = AnomalyDetector()
        det.fit(nx.complete_graph(5))
        with pytest.raises(ValueError):
            det.explain(nx.complete_graph(3))

    def test_multiple_graphs(self):
        det = AnomalyDetector(threshold=0.3)
        det.fit(nx.cycle_graph(6))
        graphs = [nx.cycle_graph(6), nx.path_graph(6), nx.cycle_graph(6)]
        results = det.detect(graphs)
        assert len(results) == 3
        # The path graph should be anomalous vs cycle baseline
        assert any(r["is_anomaly"] for r in results)
