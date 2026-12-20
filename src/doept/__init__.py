"""DOEpt: design-of-experiments hyperparameter optimization for neural networks.

Importing ``doept`` gives the design generators. The training and optimization code is in
``doept.experiment`` and needs the ``train`` extra: ``pip install "doept[train]"``.
"""

from .designs import (
    generate_definitive_screening_design,
    generate_fractional_factorial_design,
    generate_full_factorial_design,
    generate_plackett_burman_design,
    generate_random_design,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "generate_definitive_screening_design",
    "generate_fractional_factorial_design",
    "generate_full_factorial_design",
    "generate_plackett_burman_design",
    "generate_random_design",
]
