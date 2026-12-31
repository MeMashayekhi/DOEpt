# DOEpt

Black-box optimization that starts from an experimental design.

DOEpt evaluates a classical design first: a definitive screening design (DSD) by default,
or a Plackett-Burman, resolution V fractional factorial, full factorial, Latin hypercube,
Sobol' or random design. It then continues with Bayesian optimization (a Gaussian process
with log expected improvement), with a sequence of shrinking designs ("zoom"), or stops and
returns the best run.

It works on mixed spaces (continuous, integer, log-scale and categorical parameters),
handles failed evaluations, and offers both a one-call `minimize` and an ask-and-tell
interface for running evaluations yourself, for example in parallel.

## Install

```bash
pip install doept            # numpy, scipy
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
choices, which can be any objects, such as `[(64, 64), (128, 64)]`. Two numbers are always a
range: for a choice between 16 and 32 use `Categorical("batch_size", [16, 32])`. You can also
build the space from `Real`, `Integer` and `Categorical` objects.

### Choosing the design and strategy

```python
minimize(f, space, budget=40)                                  # DSD, then BO
minimize(f, space, budget=40, design="lhs", strategy="bo")    # Latin hypercube, then BO
minimize(f, space, budget=40, strategy="zoom")                 # DSD, then shrinking DSDs
minimize(f, space, design="dsd", strategy="none")              # the design only (ARCH)
```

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

The `benchmarks/` folder holds the study of the paper: tuning the LoRA settings of language
models with 30 training runs, compared with random search, TPE and BoTorch. See
[benchmarks/README.md](https://github.com/MeMashayekhi/DOEpt/blob/main/benchmarks/README.md).

```bash
uv run --group bench --with botorch python benchmarks/run_llm.py   # about three minutes
uv run --group bench python benchmarks/analyze_llm.py
```

The neural-network meta-experiment of the earlier ARCH paper (Mashayekhi and Allen, 2025)
is in `benchmarks/arch/`.

## Development

```bash
uv sync
uv run pytest
uv run ruff check src tests benchmarks
```

Releases: the version is set in `pyproject.toml` only. Add an entry to `CHANGELOG.md`, commit,
then run `make release` to publish the current version or `make publish [PART=minor]` to raise
it first. Both check the repository, ask for confirmation and create a GitHub release tagged
`v<version>`; the `Publish to PyPI` workflow then builds the package and uploads it with
trusted publishing.

## Citing

See [CITATION.cff](https://github.com/MeMashayekhi/DOEpt/blob/main/CITATION.cff).

## License

MIT. See [LICENSE](https://github.com/MeMashayekhi/DOEpt/blob/main/LICENSE).
