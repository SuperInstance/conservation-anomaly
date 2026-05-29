"""Graph loaders: CSV adjacency, JSON edge list, NetworkX pickle, adjacency matrix."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Union

import numpy as np
import networkx as nx


def load_csv(path: Union[str, Path]) -> nx.Graph:
    """Load a graph from a CSV adjacency matrix.

    The CSV should have rows/columns corresponding to nodes.
    Values are edge weights (0 = no edge).

    Parameters
    ----------
    path : str or Path
        Path to CSV file.

    Returns
    -------
    nx.Graph
    """
    adj = np.loadtxt(path, delimiter=",")
    return nx.from_numpy_array(adj)


def load_json(path: Union[str, Path]) -> nx.Graph:
    """Load a graph from a JSON edge list.

    JSON format:
    {
      "nodes": ["a", "b", "c"],
      "edges": [
        {"source": "a", "target": "b", "weight": 1.0},
        ...
      ]
    }

    The "nodes" key is optional. If omitted, nodes are inferred from edges.

    Parameters
    ----------
    path : str or Path
        Path to JSON file.

    Returns
    -------
    nx.Graph
    """
    with open(path) as f:
        data = json.load(f)

    G = nx.Graph()

    if "nodes" in data:
        G.add_nodes_from(data["nodes"])

    for edge in data.get("edges", []):
        src = edge["source"]
        tgt = edge["target"]
        weight = edge.get("weight", 1.0)
        G.add_edge(src, tgt, weight=weight)

    return G


def load_pickle(path: Union[str, Path]) -> nx.Graph:
    """Load a NetworkX graph from a pickle file.

    Parameters
    ----------
    path : str or Path
        Path to pickle file.

    Returns
    -------
    nx.Graph
    """
    with open(path, "rb") as f:
        return pickle.load(f)


def load_adjacency(matrix: np.ndarray) -> nx.Graph:
    """Load a graph from a numpy adjacency matrix.

    Parameters
    ----------
    matrix : np.ndarray
        Square adjacency matrix.

    Returns
    -------
    nx.Graph
    """
    return nx.from_numpy_array(matrix)


def load_auto(path: Union[str, Path]) -> nx.Graph:
    """Auto-detect format and load a graph.

    Supported extensions: .csv, .json, .pkl, .pickle

    Parameters
    ----------
    path : str or Path
        Path to graph file.

    Returns
    -------
    nx.Graph

    Raises
    ------
    ValueError
        If the file extension is not recognized.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return load_csv(path)
    elif suffix == ".json":
        return load_json(path)
    elif suffix in (".pkl", ".pickle"):
        return load_pickle(path)
    else:
        raise ValueError(f"Unsupported file format: {suffix}. Use .csv, .json, or .pkl")


def save_json(graph: nx.Graph, path: Union[str, Path]) -> None:
    """Save a graph as JSON edge list.

    Parameters
    ----------
    graph : nx.Graph
    path : str or Path
    """
    data = {
        "nodes": list(graph.nodes()),
        "edges": [
            {"source": u, "target": v, "weight": d.get("weight", 1.0)}
            for u, v, d in graph.edges(data=True)
        ],
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
