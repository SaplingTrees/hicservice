"""Joint Hi-C normalization (cyclic loess, fastlo, library scaling).

This package is a Python port of the normalization routines from the R
package ``multiHiCcompare``.  The algorithms operate on a group of replicate
datasets that share the same bin grid (chromosomes, chromosome lengths and
resolution).
"""

from .grid import Grid

__all__ = ["Grid"]
