"""DOEpt: black-box optimization that starts from an experimental design.

Quick start::

    from doept import minimize

    space = {"lr": (1e-4, 0.5, "log"), "layers": (1, 4), "act": ["relu", "tanh"]}
    result = minimize(objective, space, budget=40, seed=0)
    result.x, result.fun

See :func:`minimize`, :class:`Optimizer` (ask and tell), :class:`Space` and the design
generators in :mod:`doept.designs`.
"""

from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _version

from . import designs
from .designs import DESIGNS, coded_design, design_table
from .optimizer import STRATEGIES, Optimizer, OptimizeResult, maximize, minimize
from .space import Categorical, Integer, Real, Space

try:
    __version__ = _version("doept")  # single source: pyproject.toml
except _PackageNotFoundError:  # run from the source tree without installing it
    __version__ = "0+unknown"

__all__ = [
    "DESIGNS",
    "STRATEGIES",
    "Categorical",
    "Integer",
    "OptimizeResult",
    "Optimizer",
    "Real",
    "Space",
    "__version__",
    "coded_design",
    "design_table",
    "designs",
    "maximize",
    "minimize",
]
