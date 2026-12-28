"""Fit the emulators of the training runs made by ``collect_lora.py``.

    python benchmarks/fit_emulators.py

The logarithm of the validation loss is modelled by the mean of ten small neural networks,
chosen by cross-validation among networks of several sizes and extremely randomized trees.
Prints the accuracy on held-out runs and the noise measured from the repeated runs, and writes
output/llm/emulators/<model>.npz, which ``llm_tasks.py`` reads.
"""

from __future__ import annotations

import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runner import single_threaded  # noqa: E402

single_threaded()

import numpy as np  # noqa: E402
from finetune import MODELS, make_space  # noqa: E402

FOLDER = Path(__file__).resolve().parents[1] / "output" / "llm"
WIDTH, PENALTY, NETWORKS = 32, 1.0, 10
WORST = 20.0  # loss of a run that diverged


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def log_loss(row) -> float:
    return float(np.log(min(row["val_nll"] or WORST, WORST)))


def fit(X, y):
    """Weights of the networks, as arrays with the network as first axis."""
    from sklearn.neural_network import MLPRegressor

    mean, sd, layers = y.mean(), y.std(), []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(NETWORKS):
            net = MLPRegressor(hidden_layer_sizes=(WIDTH, WIDTH), alpha=PENALTY, solver="lbfgs", max_iter=3000, random_state=i)
            net.fit(2.0 * X - 1.0, (y - mean) / sd)
            layers.append([*net.coefs_, *net.intercepts_])
    names = ("w0", "w1", "w2", "b0", "b1", "b2")
    return {n: np.stack([v[j] for v in layers]) for j, n in enumerate(names)} | {"mean": mean, "sd": sd}


def predict(w, X):
    h = np.broadcast_to(2.0 * np.atleast_2d(X) - 1.0, (len(w["w0"]), len(np.atleast_2d(X)), w["w0"].shape[1]))
    for i in (0, 1):
        h = np.maximum(h @ w[f"w{i}"] + w[f"b{i}"][:, None], 0.0)
    return (h @ w["w2"] + w["b2"][:, None])[..., 0].mean(axis=0) * w["sd"] + w["mean"]


def build(model):
    from scipy.stats import spearmanr
    from sklearn.model_selection import KFold

    space, rows = make_space(model), read(FOLDER / f"{model}.jsonl")
    X, y = space.encode([r["config"] for r in rows]), np.array([log_loss(r) for r in rows])
    p = np.empty(len(y))
    for a, b in KFold(10, shuffle=True, random_state=0).split(X):
        p[b] = predict(fit(X[a], y[a]), X[b])
    repeats = {}
    for r in read(FOLDER / f"{model}_repeats.jsonl"):
        repeats.setdefault(r["run"], [log_loss(rows[r["run"]])]).append(log_loss(r))
    variances = [np.var(v, ddof=1) for v in repeats.values()]
    noise, typical = float(np.sqrt(np.mean(variances))), float(np.sqrt(np.median(variances)))
    weights = fit(X, y)
    (FOLDER / "emulators").mkdir(exist_ok=True)
    r2, rho = 1.0 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2), spearmanr(p, y)[0]
    np.savez(FOLDER / "emulators" / f"{model}.npz", noise=noise, typical_noise=typical, r2=r2, rho=rho, **weights)
    return f"{model}: {len(y)} runs, held-out R2 {r2:.2f}, rank correlation {rho:.2f}; noise of the log loss {noise:.3f} (median {typical:.3f})"


if __name__ == "__main__":
    with ProcessPoolExecutor(len(MODELS)) as pool:
        print(*pool.map(build, MODELS), sep="\n")
