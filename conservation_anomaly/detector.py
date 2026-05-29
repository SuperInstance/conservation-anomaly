"""AnomalyDetector: fit a baseline, detect anomalies, explain causes."""

from __future__ import annotations

import numpy as np
from typing import Union
from .core import (
    GraphLike,
    conservation_ratio,
    fiedler_vector,
    fiedler_partition,
    eigenvalue_spectrum,
    _to_networkx,
)


class AnomalyDetector:
    """Spectral anomaly detector based on graph Laplacian conservation ratio.

    Parameters
    ----------
    threshold : float
        Relative drop in conservation ratio that triggers an anomaly.
        E.g., threshold=0.3 means a 30% drop from baseline flags anomaly.
    """

    def __init__(self, threshold: float = 0.3):
        self.threshold = threshold
        self.baseline_cr: float | None = None
        self.baseline_graph: GraphLike | None = None

    def fit(self, graph: GraphLike) -> "AnomalyDetector":
        """Compute baseline conservation ratio from a reference graph.

        Parameters
        ----------
        graph : GraphLike
            Reference (normal) graph.

        Returns
        -------
        self
        """
        self.baseline_graph = graph
        self.baseline_cr = conservation_ratio(graph)
        return self

    def detect(self, graphs: list[GraphLike]) -> list[dict]:
        """Detect anomalies in a list of graphs.

        Parameters
        ----------
        graphs : list of GraphLike
            Graphs to test against the baseline.

        Returns
        -------
        list[dict]
            Each dict has: index, cr, is_anomaly, drop_ratio.
        """
        if self.baseline_cr is None:
            raise RuntimeError("Call fit() before detect()")
        results = []
        for i, g in enumerate(graphs):
            cr = conservation_ratio(g)
            drop_ratio = (self.baseline_cr - cr) / (abs(self.baseline_cr) + 1e-15)
            is_anomaly = drop_ratio > self.threshold
            results.append({
                "index": i,
                "cr": round(cr, 6),
                "baseline_cr": round(self.baseline_cr, 6),
                "drop_ratio": round(drop_ratio, 4),
                "is_anomaly": bool(is_anomaly),
            })
        return results

    def explain(self, graph: GraphLike, top_k: int = 5) -> dict:
        """Explain which nodes/edges cause deviation from baseline.

        Uses Fiedler vector analysis to identify nodes whose partition
        membership changed relative to the baseline.

        Parameters
        ----------
        graph : GraphLike
            The anomalous graph to explain.
        top_k : int
            Number of top contributors to return.

        Returns
        -------
        dict with keys: node_contributions, partition_change, top_contributors
        """
        if self.baseline_graph is None:
            raise RuntimeError("Call fit() before explain()")

        fv_baseline = fiedler_vector(self.baseline_graph)
        fv_test = fiedler_vector(graph)

        if len(fv_baseline) != len(fv_test):
            raise ValueError("Graphs must have the same number of nodes")

        # Node contribution: magnitude of Fiedler vector difference
        diff = np.abs(fv_baseline - fv_test)
        node_contributions = [
            {"node": int(i), "contribution": round(float(diff[i]), 6),
             "baseline_sign": "A" if fv_baseline[i] >= 0 else "B",
             "test_sign": "A" if fv_test[i] >= 0 else "B"}
            for i in range(len(diff))
        ]
        node_contributions.sort(key=lambda x: x["contribution"], reverse=True)

        # Partition changes
        baseline_groups = fiedler_partition(self.baseline_graph)
        test_groups = fiedler_partition(graph)
        baseline_set_a = set(baseline_groups[0])
        test_set_a = set(test_groups[0])
        changed_nodes = list(baseline_set_a.symmetric_difference(test_set_a))

        # Edge-level explanation
        G_base = _to_networkx(self.baseline_graph)
        G_test = _to_networkx(graph)
        edge_contributions = []
        for u, v in G_base.edges():
            base_w = G_base[u][v].get("weight", 1.0)
            test_w = G_test[u][v].get("weight", 1.0) if G_test.has_edge(u, v) else 0.0
            delta = abs(base_w - test_w)
            if delta > 1e-10:
                edge_contributions.append({
                    "edge": [u, v],
                    "baseline_weight": round(float(base_w), 6),
                    "test_weight": round(float(test_w), 6),
                    "delta": round(float(delta), 6),
                })
        edge_contributions.sort(key=lambda x: x["delta"], reverse=True)

        # Eigenvalue comparison
        ev_base, _ = eigenvalue_spectrum(self.baseline_graph)
        ev_test, _ = eigenvalue_spectrum(graph)

        return {
            "node_contributions": node_contributions[:top_k],
            "partition_changes": [int(n) for n in changed_nodes],
            "top_edges": edge_contributions[:top_k],
            "baseline_eigenvalues": [round(float(e), 6) for e in ev_base],
            "test_eigenvalues": [round(float(e), 6) for e in ev_test],
        }
