"""CLI: conservation-anomaly — spectral anomaly detection on graphs."""

from __future__ import annotations

import json
import sys

import click
import numpy as np

from .core import conservation_ratio, fiedler_vector, fiedler_partition, alignment_coefficient
from .detector import AnomalyDetector
from .loaders import load_auto, save_json


def _output(data: dict, json_output: bool = False):
    """Print result as JSON or human-readable."""
    if json_output:
        click.echo(json.dumps(data, indent=2))
    else:
        for k, v in data.items():
            if isinstance(v, list) and len(v) > 10:
                click.echo(f"{k}: [{len(v)} items]")
            else:
                click.echo(f"{k}: {v}")


@click.group()
@click.version_option()
def main():
    """conservation-anomaly: Spectral anomaly detection via graph Laplacian conservation ratio."""
    pass


@main.command()
@click.argument("graph_file")
@click.option("--json", "json_output", is_flag=True, help="Output as JSON")
def analyze(graph_file: str, json_output: bool):
    """Compute conservation ratio for a graph."""
    G = load_auto(graph_file)
    cr = conservation_ratio(G)

    from .core import eigenvalue_spectrum
    eigenvalues, _ = eigenvalue_spectrum(G)

    result = {
        "graph": graph_file,
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "conservation_ratio": round(cr, 6),
        "fiedler_value": round(float(eigenvalues[1]), 6),
        "max_eigenvalue": round(float(eigenvalues[-1]), 6),
    }
    _output(result, json_output)


@main.command()
@click.argument("baseline_file")
@click.argument("timeseries_file")
@click.option("--threshold", "-t", default=0.3, help="Anomaly threshold (relative CR drop)")
@click.option("--json", "json_output", is_flag=True, help="Output as JSON")
def detect(baseline_file: str, timeseries_file: str, threshold: float, json_output: bool):
    """Detect anomalies in a timeseries of graphs against a baseline."""
    import csv
    from pathlib import Path

    baseline = load_auto(baseline_file)
    det = AnomalyDetector(threshold=threshold)
    det.fit(baseline)

    # Load timeseries: expect CSV where each row is a flattened adjacency matrix
    # or a directory of graph files
    ts_path = Path(timeseries_file)
    graphs = []

    if ts_path.is_dir():
        for f in sorted(ts_path.iterdir()):
            if f.suffix.lower() in (".csv", ".json", ".pkl", ".pickle"):
                graphs.append(load_auto(f))
    else:
        # Try loading as CSV adjacency matrix timeseries
        # Format: blank-line separated adjacency matrices, or a single graph
        try:
            data = np.loadtxt(timeseries_file, delimiter=",")
            if data.ndim == 2:
                n = data.shape[1]
                if data.shape[0] % n == 0 and data.shape[0] > n:
                    # Multiple graphs stacked vertically
                    for i in range(0, data.shape[0], n):
                        graphs.append(_adj_to_graph(data[i:i+n]))
                else:
                    graphs.append(_adj_to_graph(data))
        except Exception:
            graphs.append(load_auto(timeseries_file))

    if not graphs:
        click.echo("No graphs found in timeseries file.", err=True)
        sys.exit(1)

    results = det.detect(graphs)
    anomalies = [r for r in results if r["is_anomaly"]]

    output = {
        "baseline": baseline_file,
        "baseline_cr": round(det.baseline_cr, 6),
        "threshold": threshold,
        "graphs_checked": len(results),
        "anomalies_found": len(anomalies),
        "results": results,
        "anomalies": anomalies,
    }
    _output(output, json_output)


@main.command()
@click.argument("graph1_file")
@click.argument("graph2_file")
@click.option("--json", "json_output", is_flag=True, help="Output as JSON")
def compare(graph1_file: str, graph2_file: str, json_output: bool):
    """Compare two graphs via alignment coefficient."""
    G1 = load_auto(graph1_file)
    G2 = load_auto(graph2_file)

    cr1 = conservation_ratio(G1)
    cr2 = conservation_ratio(G2)
    ac = alignment_coefficient(G1, G2)

    result = {
        "graph1": {"file": graph1_file, "cr": round(cr1, 6)},
        "graph2": {"file": graph2_file, "cr": round(cr2, 6)},
        "alignment_coefficient": round(ac, 6),
    }
    _output(result, json_output)


@main.command()
@click.argument("graph_file")
@click.option("--visualize", "-v", is_flag=True, help="Show matplotlib visualization")
@click.option("--output", "-o", default=None, help="Save visualization to file")
@click.option("--json", "json_output", is_flag=True, help="Output partition as JSON")
def fiedler(graph_file: str, visualize: bool, output: str, json_output: bool):
    """Compute and visualize Fiedler partition of a graph."""
    import networkx as nx
    G = load_auto(graph_file)

    fv = fiedler_vector(G)
    group_a, group_b = fiedler_partition(G)

    result = {
        "graph": graph_file,
        "fiedler_value": round(float(sorted(np.linalg.eigh(
            __import__("conservation_anomaly.core", fromlist=["laplacian_matrix"]).laplacian_matrix(G)
        )[0])[1]), 6),
        "group_a": group_a,
        "group_b": group_b,
        "fiedler_vector": [round(float(v), 6) for v in fv],
    }
    _output(result, json_output)

    if visualize or output:
        import matplotlib
        matplotlib.use("Agg" if output else "TkAgg")
        import matplotlib.pyplot as plt

        from .core import laplacian_matrix
        L = laplacian_matrix(G)
        eigenvalues, eigenvectors = np.linalg.eigh(L)
        idx = np.argsort(eigenvalues)
        eigenvalues = eigenvalues[idx]

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Graph with partition coloring
        pos = nx.spring_layout(G, seed=42)
        colors = ["#e74c3c" if v >= 0 else "#3498db" for v in fv]
        nx.draw(G, pos, node_color=colors, with_labels=True, ax=axes[0],
                node_size=300, edge_color="gray", alpha=0.8)
        axes[0].set_title("Fiedler Partition (red=A, blue=B)")

        # Eigenvalue spectrum
        axes[1].bar(range(len(eigenvalues[:20])), eigenvalues[:20], color="#2ecc71")
        axes[1].set_xlabel("Index")
        axes[1].set_ylabel("Eigenvalue")
        axes[1].set_title("Laplacian Eigenvalue Spectrum")
        axes[1].axhline(y=0, color="k", linestyle="--", alpha=0.3)

        plt.tight_layout()
        if output:
            plt.savefig(output, dpi=150, bbox_inches="tight")
            click.echo(f"Visualization saved to {output}")
        else:
            plt.show()


def _adj_to_graph(matrix: np.ndarray):
    import networkx as nx
    return nx.from_numpy_array(matrix)


if __name__ == "__main__":
    main()
