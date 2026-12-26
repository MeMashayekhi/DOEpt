# Changelog

## Unreleased

### Changed

- The `"bo"` strategy: expected improvement is averaged over Gaussian processes drawn from
  the posterior of the kernel parameters (`n_models`, default 16; 0 uses the best fit only),
  its logarithm is maximized with gradients (LogEI), and values are modelled after a power
  transform instead of as ranks.
- scikit-learn is no longer a dependency.

### Removed

- The `shrink` argument, `DEFAULT_SHRINK` and `designs.shrink_coded`. Structured designs now
  run at the full range of each parameter; they were shrunk to 0.6 by default in 0.2.0, so
  `minimize` with default settings starts from different points than before.

## 0.2.0

A rewrite: DOEpt is now a general black-box optimizer. The 0.1 functions
(`generate_*_design`) are gone; use `design_table` or `doept.designs`.

### Added

- `minimize`, `maximize` and the ask-and-tell `Optimizer`: an initial design followed by
  Bayesian optimization (`"bo"`), shrinking sequential designs (`"zoom"`) or nothing
  (`"none"`).
- Search spaces with real, integer, log-scale and categorical parameters (`Space`, `Real`,
  `Integer`, `Categorical`), with the old dictionary shorthand still accepted.
- `shrink`: pulls the numeric levels of a design toward the centre of the space.
- Designs built in the package: definitive screening (conference matrices), Plackett-Burman
  (Hadamard matrices), regular fractional factorials of a given resolution, full factorials,
  Latin hypercube, Sobol' and random designs; `design_table` for running a design by hand.
- Failed evaluations (`None`, `nan`, `inf` or caught exceptions).

### Fixed

- Design levels collapsed for some ranges, e.g. a DSD over `[-10, 10]` never used -10 and
  one over the integers `[0, 10]` never used 0.
- The "resolution V" fractional factorial was not resolution V (main effects were partly
  aliased with two-factor interactions); it is now a regular 2^(k-p) design checked to be
  resolution V.
- Generating a design sorted the caller's lists in place.

### Moved

- The neural-network meta-experiment of the ARCH paper moved to `benchmarks/arch/` and its
  dependencies (TensorFlow, statsmodels, matplotlib) are no longer installed with the
  package. It also gained fixes: a new model for every cross-validation fold, the scaler
  fitted on training data only, linear outputs for regression, and a regression-based
  optimizer that maximizes accuracy within the design's levels.
- Dependencies are now numpy, scipy and scikit-learn; pandas is optional.

## 0.1.0

First release: design generators and the meta-experiment of the ARCH paper.
