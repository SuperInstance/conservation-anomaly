"""conservation-anomaly: Spectral anomaly detection via graph Laplacian conservation ratio."""

__version__ = "0.1.0"

from .detector import AnomalyDetector
from .core import laplacian_matrix, conservation_ratio, fiedler_vector

__all__ = ["AnomalyDetector", "laplacian_matrix", "conservation_ratio", "fiedler_vector"]
