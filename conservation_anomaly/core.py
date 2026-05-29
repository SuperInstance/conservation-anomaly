"""Core spectral graph computations: Laplacian, conservation ratio, Fiedler analysis."""

from __future__ import annotations

import numpy as np
import scipy.linalg
import scipy.sparse
import networkx as nx
from typing import Union

GraphLike = Union[nx.Graph, np.ndarray]


def _to_networkx(graph: GraphLike) -> nx.Graph:
    """Normalize input to a NetworkX Graph."""
    if isinstance(graph, nx.Graph):
        return graph
    if isinstance(graph, np.ndarray):
        return nx.from_numpy_array(graph)
    raise TypeError(f"Unsupported graph type: {type(graph)}")


def _adjacency_matrix(graph: GraphLike) -> np.ndarray:
    """Return dense adjacency matrix from graph-like input."""
    G = _to_networkx(graph)
    return nx.to_numpy_array(G)


def laplacian_matrix(graph: GraphLike, normalized: bool = False) -> np.ndarray:
    """Compute the graph Laplacian.

    Parameters
    ----------
    graph : GraphLike
        NetworkX Graph or numpy adjacency matrix.
    normalized : bool
        If True, return the symmetric normalized Laplacian L_sym = D^{-1/2} L D^{-1/2}.

    Returns
    -------
    np.ndarray
        The Laplacian matrix.
    """
    A = _adjacency_matrix(graph)
    D = np.diag(A.sum(axis=1))
    L = D - A
    if normalized:
        D_inv_sqrt = np.diag(np.where(D.diagonal() > 0, 1.0 / np.sqrt(D.diagonal()), 0.0))
        L = D_inv_sqrt @ L @ D_inv_sqrt
    return L


def eigenvalue_spectrum(graph: GraphLike, normalized: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Compute eigenvalues and eigenvectors of the graph Laplacian.

    Returns
    -------
    eigenvalues : np.ndarray  (sorted ascending)
    eigenvectors : np.ndarray  (columns correspond to eigenvalues)
    """
    L = laplacian_matrix(graph, normalized=normalized)
    eigenvalues, eigenvectors = np.linalg.eigh(L)
    idx = np.argsort(eigenvalues)
    return eigenvalues[idx], eigenvectors[:, idx]


def conservation_ratio(graph: GraphLike) -> float:
    """Compute the conservation ratio of a graph.

    The conservation ratio CR = λ₂ / λ_n, where λ₂ is the algebraic
    connectivity (Fiedler value) and λ_n is the largest eigenvalue of the
    Laplacian. CR ∈ [0, 1] with higher values indicating stronger
    structural conservation. Complete graphs have CR = 1.

    Returns
    -------
    float
        The conservation ratio. Returns 0.0 for disconnected or trivial graphs.
    """
    eigenvalues, _ = eigenvalue_spectrum(graph)
    n = len(eigenvalues)
    if n < 2:
        return 0.0
    lambda_2 = eigenvalues[1]
    lambda_n = eigenvalues[-1]
    if lambda_n < 1e-12:
        return 0.0
    return lambda_2 / lambda_n


def fiedler_vector(graph: GraphLike) -> np.ndarray:
    """Compute the Fiedler vector (eigenvector for λ₂).

    The sign pattern of the Fiedler vector gives the optimal bipartition
    of the graph.

    Returns
    -------
    np.ndarray
        The Fiedler vector.
    """
    eigenvalues, eigenvectors = eigenvalue_spectrum(graph)
    return eigenvectors[:, 1]


def fiedler_partition(graph: GraphLike) -> tuple[list[int], list[int]]:
    """Partition nodes using the Fiedler vector sign.

    Returns
    -------
    group_a, group_b : list[int]
        Two groups of node indices.
    """
    fv = fiedler_vector(graph)
    group_a = [i for i in range(len(fv)) if fv[i] >= 0]
    group_b = [i for i in range(len(fv)) if fv[i] < 0]
    return group_a, group_b


def alignment_coefficient(graph1: GraphLike, graph2: GraphLike) -> float:
    """Compute alignment coefficient between two graphs' Fiedler vectors.

    Measures how similarly two graphs partition their nodes. Uses absolute
    cosine similarity of Fiedler vectors (ignoring sign ambiguity).

    Returns
    -------
    float
        Alignment in [0, 1]. 1 = identical partition structure.
    """
    fv1 = fiedler_vector(graph1)
    fv2 = fiedler_vector(graph2)
    if len(fv1) != len(fv2):
        raise ValueError("Graphs must have the same number of nodes")
    cos_sim = abs(np.dot(fv1, fv2) / (np.linalg.norm(fv1) * np.linalg.norm(fv2) + 1e-15))
    return float(min(cos_sim, 1.0))
