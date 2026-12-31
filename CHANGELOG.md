# Changelog

## 0.1.0

First release on PyPI.

- `minimize`, `maximize` and the ask-and-tell `Optimizer`: an initial design followed by
  Bayesian optimization (`"bo"`), shrinking sequential designs (`"zoom"`) or nothing
  (`"none"`).
- Bayesian optimization with a Gaussian process on power-transformed values and the logarithm
  of expected improvement, maximized with gradients (LogEI). `n_models` optionally averages
  over Gaussian processes drawn from the posterior of the kernel parameters.
- Search spaces with real, integer, log-scale and categorical parameters (`Space`, `Real`,
  `Integer`, `Categorical`), or a dictionary shorthand. Choices can be any objects.
- Designs built in the package: definitive screening (conference matrices), Plackett-Burman
  (Hadamard matrices), regular fractional factorials of a given resolution, full factorials,
  Latin hypercube, Sobol' and random designs; `design_table` for running a design by hand.
- Failed evaluations (`None`, `nan`, `inf` or caught exceptions).
- Depends on numpy and scipy only; pandas is optional.

The code of the ARCH paper that was in this repository before (`generate_*_design` and the
neural-network meta-experiment) was not released on PyPI. The design functions are replaced by
`design_table` and `doept.designs`, and the meta-experiment is in `benchmarks/arch/`.
