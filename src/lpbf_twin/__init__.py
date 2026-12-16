"""LPBF porosity process-window screening on measured AlNiCo 8 data.

All models here are deliberately small and runnable without proprietary data.
Units are part of the public API: see each function docstring.
"""

__version__ = "0.2.0"

from . import classifier, data, metrics, physics, pipeline

__all__ = ["classifier", "data", "metrics", "physics", "pipeline", "__version__"]
