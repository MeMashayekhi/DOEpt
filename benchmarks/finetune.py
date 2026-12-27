"""One evaluation of a LoRA fine-tuning configuration: train a small language model on a text
classification task with MLX and return its validation and test scores.

Every configuration sees the same number of training examples, so a run costs about the same
whatever its batch size. The model writes the label as text; a prediction is correct if the
greedy output is exactly the label. Needs Apple silicon and the .venv-vllm environment.
"""

from __future__ import annotations

import math
import time
from functools import lru_cache, partial

import numpy as np

from doept import Integer, Real, Space

#: name -> (Hugging Face model, revision, number of layers); all have an Apache 2.0 licence
MODELS = {
    "qwen3-0.6b": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", 28),
    "smollm2-360m": ("HuggingFaceTB/SmolLM2-360M", "f8027fd0eaeea54caa13c31d31b9fdc459c38b49", 32),
    "olmo2-1b": ("allenai/OLMo-2-0425-1B", "a1847dff35000b4271fa70afc5db10fd29fedbdf", 16),
}
MODEL = "qwen3-0.6b"
MAX_TOKENS = 256
N_TRAIN, PASSES, N_VAL, N_TEST = 1000, 2, 500, 1000


def make_space(model: str = MODEL) -> Space:
    return Space(
        [
            Real("learning_rate", 1e-6, 1e-2, log=True),
            Integer("rank", 2, 64, log=True),
            Real("scale", 0.25, 16.0, log=True),  # alpha / rank
            Real("dropout", 0.0, 0.3),
            Integer("batch_size", 2, 32, log=True),
            Real("weight_decay", 1e-4, 0.3, log=True),
            Integer("num_layers", 4, MODELS[model][2]),  # the last layers that get adapters
            Real("warmup", 0.0, 0.3),  # share of the steps
        ]
    )


SPACE = make_space()

#: name -> (Hugging Face dataset, revision, label column)
TASKS = {
    "banking77": ("PolyAI/banking77", "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6", "label"),
    "ag_news": ("fancyzhx/ag_news", "eb185aade064a813bc0b7f42de02595523103ca4", "label"),
    "emotion": ("dair-ai/emotion", "cab853a1dbdf4c42c2b3ef2173804746df8825fe", "label"),
}


@lru_cache(maxsize=1)
def _model_path(model: str = MODEL):
    from huggingface_hub import snapshot_download

    name, revision, _ = MODELS[model]
    return snapshot_download(name, revision=revision, allow_patterns=["*.json", "*.txt", "*.safetensors"])


@lru_cache(maxsize=1)
def _tokenizer(model: str = MODEL):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(_model_path(model))


@lru_cache(maxsize=2)
def load_task(task: str, instance: int, n_train: int = N_TRAIN, n_val: int = N_VAL, n_test: int = N_TEST,
              model: str = MODEL):
    """Tokenized (train, validation, test) sets; ``instance`` draws the examples.

    Training and validation examples are disjoint draws from the training split, and test
    examples come from the test split. Each example is (token ids, length of the prompt).
    """
    from datasets import load_dataset

    name, revision, column = TASKS[task]
    data = load_dataset(name, revision=revision)
    labels = [s.replace("_", " ").lower() for s in data["train"].features[column].names]
    tok = _tokenizer(model)
    rng = np.random.default_rng([20, list(TASKS).index(task), instance])
    pick = rng.permutation(len(data["train"]))[: n_train + n_val]
    test = rng.permutation(len(data["test"]))[:n_test]

    def encode(split, rows):
        out = []
        for r in split.select(rows.tolist()):
            text = tok.encode(r["text"].strip())[: MAX_TOKENS - 40]
            prompt = tok.encode("Text: ") + text + tok.encode("\nLabel:")
            out.append((prompt + tok.encode(" " + labels[r[column]]) + [tok.eos_token_id], len(prompt)))
        return out

    train = encode(data["train"], pick)
    counts = np.bincount([data["test"][int(i)][column] for i in test])
    chance = 1.0 - counts.max() / counts.sum()  # error of always giving the most frequent label
    return train[:n_train], train[n_train:], encode(data["test"], test), float(chance)


def _batch(rows):
    import mlx.core as mx

    width = 16 * math.ceil(max(len(ids) for ids, _ in rows) / 16) + 1  # few shapes, few compilations
    x = np.zeros((len(rows), width), np.int32)
    mask = np.zeros((len(rows), width - 1), np.float32)
    for i, (ids, start) in enumerate(rows):
        x[i, : len(ids)] = ids
        mask[i, start - 1 : len(ids) - 1] = 1.0  # only the label and the end token are scored
    return mx.array(x), mx.array(mask)


def _score(model, rows, size=50):
    """Mean negative log-likelihood of the label per example, and exact-match error."""
    import mlx.core as mx
    import mlx.nn as nn

    model.eval()
    nll, wrong = [], []
    rows = sorted(rows, key=lambda r: len(r[0]))
    for i in range(0, len(rows), size):
        x, mask = _batch(rows[i : i + size])
        logits = model(x[:, :-1]).astype(mx.float32)
        ce = nn.losses.cross_entropy(logits, x[:, 1:])
        miss = (mx.argmax(logits, axis=-1) != x[:, 1:]) * mask
        a, b = (ce * mask).sum(axis=1), miss.sum(axis=1) > 0
        mx.eval(a, b)
        nll += a.tolist()
        wrong += b.tolist()
    return float(np.mean(nll)), float(np.mean(wrong))


def evaluate(config: dict, task: str, instance: int, sizes: tuple = (N_TRAIN, N_VAL, N_TEST),
             model_name: str = MODEL, seed: int | None = None) -> dict:
    """Train with ``config``; ``val_nll`` is the validation loss (``nan`` if training diverged).

    ``instance`` draws the examples and ``seed`` (default: the same) the order and the dropout."""
    from pathlib import Path

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from mlx_lm.utils import load_model

    t0 = time.time()
    mx.clear_cache()  # memory of the previous training run
    mx.reset_peak_memory()
    train, val, test, chance = load_task(task, instance, *sizes, model_name)
    n_train = len(train)
    seed = instance if seed is None else seed
    mx.random.seed(seed)
    model, _ = load_model(Path(_model_path(model_name)))
    model.set_dtype(mx.bfloat16)  # some models are stored in float32
    model.freeze()
    linear_to_lora_layers(model, int(config["num_layers"]),
                          dict(rank=int(config["rank"]), scale=float(config["scale"]), dropout=float(config["dropout"])))
    size = int(config["batch_size"])
    steps = n_train * PASSES // size
    warm = int(round(config["warmup"] * steps))
    lr = float(config["learning_rate"])
    decay = optim.linear_schedule(lr, 0.0, max(steps - warm, 1))
    schedule = optim.join_schedules([optim.linear_schedule(0.0, lr, warm), decay], [warm]) if warm else decay
    opt = optim.AdamW(learning_rate=schedule, weight_decay=float(config["weight_decay"]))

    def loss(m, x, mask):
        ce = nn.losses.cross_entropy(m(x[:, :-1]).astype(mx.float32), x[:, 1:])
        return (ce * mask).sum() / mask.sum()

    grad = nn.value_and_grad(model, loss)
    state = [model.state, opt.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(x, mask):
        value, g = grad(model, x, mask)
        opt.update(model, g)
        return value

    rng = np.random.default_rng([21, seed])
    order = np.concatenate([rng.permutation(n_train) for _ in range(PASSES)])
    model.train()
    diverged = False
    for s in range(steps):
        value = step(*_batch([train[j] for j in order[s * size : (s + 1) * size]]))
        mx.eval(state, value)
        if s % 20 == 0 and not math.isfinite(value.item()):
            diverged = True
            break
    out = dict(val_nll=float("nan"), val_error=1.0, test_nll=float("nan"), test_error=1.0)
    if not diverged:
        (vn, ve), (tn, te) = _score(model, val), _score(model, test)
        if math.isfinite(vn):
            out = dict(val_nll=vn, val_error=ve, test_nll=tn, test_error=te)
    out |= dict(chance_error=chance, seconds=time.time() - t0, peak_gb=mx.get_peak_memory() / 1e9)
    return out
