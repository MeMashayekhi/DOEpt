# DOEpt

Black-box optimization that starts from an experimental design.

DOEpt evaluates a classical design first: a definitive screening design (DSD) by default,
or a Plackett-Burman, resolution V fractional factorial, full factorial, Latin hypercube,
Sobol' or random design. It then continues with Bayesian optimization (a Gaussian process
with expected improvement), with a sequence of shrinking designs ("zoom"), or stops and
returns the best run. Every design can be pulled toward the centre of the space, which
the accompanying paper finds matters more than which design is used.

It works on mixed spaces (continuous, integer, log-scale and categorical parameters),
handles failed evaluations, and offers both a one-call `minimize` and an ask-and-tell
interface for running evaluations yourself, for example in parallel.

## Install

```bash
pip install doept            # numpy, scipy, scikit-learn
pip install "doept[pandas]"  # adds DataFrame output
```

## Quick start

```python
from doept import minimize

space = {
    "learning_rate": (1e-4, 0.5, "log"),   # real, log scale
    "layers": (1, 4),                      # integer
    "dropout": (0.0, 0.5),                 # real
    "activation": ["relu", "tanh"],        # categorical
}

def objective(config):
    ...  # train and validate a model, return the error
    return error

result = minimize(objective, space, budget=40, seed=0)
result.x, result.fun
```

`(low, high)` with two integers is an integer range, with a float it is a real range, and a
third element `"log"` puts it on a log scale. Any other list is a set of categorical
choices. You can also build the space from `Real`, `Integer` and `Categorical` objects.

### Choosing the design and strategy

```python
minimize(f, space, budget=40)                                  # DSD shrunk to 0.6, then BO
minimize(f, space, budget=40, design="lhs", strategy="bo")    # Latin hypercube, then BO
minimize(f, space, budget=40, strategy="zoom")                 # DSD, then shrinking DSDs
minimize(f, space, design="dsd", strategy="none")              # the design only (ARCH)
minimize(f, space, budget=40, shrink=1.0)                      # design levels at the bounds
```

`shrink` (0 to 1) scales the numeric levels of the design toward the centre of each range;
`DEFAULT_SHRINK` is 0.6 for structured designs and 1 for space-filling ones.

### Ask and tell

```python
from doept import Optimizer

opt = Optimizer(space, budget=40, seed=0)
while not opt.done:
    batch = opt.ask(4)                      # four configurations to evaluate in parallel
    opt.tell(batch, [objective(c) for c in batch])
print(opt.result().x)
```

A value of `None`, `nan` or `inf` marks a failed evaluation. `minimize(..., catch=(SomeError,))`
turns those exceptions into failures instead of stopping.

### Designs on their own

```python
from doept import design_table
from doept.designs import definitive_screening, plackett_burman, fractional_factorial

design_table(space, "dsd")       # the runs of a DSD as configurations (a DataFrame with pandas)
definitive_screening(8)          # coded levels -1, 0, +1: 17 runs
plackett_burman(8)               # 12 runs
fractional_factorial(8)          # resolution V: 64 runs
```

## Benchmarks and the paper

The `benchmarks/` folder holds the studies of the paper (one-shot designs, sequential
optimization on synthetic problems and MLP tuning). They write their results to `output/`;
see [benchmarks/README.md](benchmarks/README.md).

```bash
uv sync --group bench
bash benchmarks/run_all.sh --quick   # smoke test
bash benchmarks/run_all.sh           # full studies
```

The neural-network meta-experiment of the earlier ARCH paper (Mashayekhi and Allen, 2025)
is in `benchmarks/arch/`.

## Development

```bash
uv sync
uv run pytest
uv run ruff check src tests benchmarks
```

Releases: raise `version` in `pyproject.toml` (and `__version__` in `src/doept/__init__.py`),
add an entry to `CHANGELOG.md`, then publish a GitHub release tagged `v<version>`. The
`Publish to PyPI` workflow builds the package and uploads it with trusted publishing.

## Citing

See [CITATION.cff](CITATION.cff).

## License

MIT. See [LICENSE](LICENSE).
