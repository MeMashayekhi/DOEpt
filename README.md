# DOEpt

Design-of-experiments hyperparameter optimization for neural networks.

Each experimental design (Plackett-Burman, definitive screening, fractional factorial
resolution V, random and full factorial) picks a set of hyperparameter configurations.
These are cross-validated, and the best configuration is taken either directly from the
design or from a linear regression fitted to its results. A meta-experiment compares the
designs across datasets and sampling strategies.

## Install

```bash
pip install doept             # core: design generators
pip install "doept[train]"    # + TensorFlow and the tools to run experiments
```

## Quick start

```python
from doept import generate_plackett_burman_design

space = {
    "hidden_layers": [2, 10], "batch_size": [32, 256],
    "learning_rate": [0.0001, 0.6], "dropout_rate": [0, 0.5],
    "neurons": [50, 200], "activation_first": ["relu", "tanh"],
    "activation": ["relu", "tanh"], "optimizer": ["Adam", "SGD"],
}
design = generate_plackett_burman_design(space)  # also saved in ./designs
```

## Reproducing the paper experiments

See [benchmarks/README.md](https://github.com/MeMashayekhi/DOEpt/blob/main/benchmarks/README.md). Benchmark datasets are downloaded at run time
and are not distributed with this package.

## Development

```bash
uv sync --extra train
uv run pytest
uv run ruff check src tests
```

## Citing

See [CITATION.cff](https://github.com/MeMashayekhi/DOEpt/blob/main/CITATION.cff).

## License

MIT. See [LICENSE](https://github.com/MeMashayekhi/DOEpt/blob/main/LICENSE).
