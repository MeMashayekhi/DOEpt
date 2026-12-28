"""LLM fine-tuning tasks that can be evaluated in milliseconds.

``qwen3-8b`` and ``qwen3-4b`` are the published emulators of the BoLT benchmark (LoRA on maths
questions; the score is accuracy, https://github.com/chewwt/bolt, MIT licence). The others are
emulators of our own LoRA training runs (``collect_lora.py``, ``fit_emulators.py``; the score is
the logarithm of the validation loss on emotion classification).
Every task returns a value to minimize, without noise; ``noise`` is the standard deviation
between repeated training runs.
"""

from __future__ import annotations

import hashlib
import json
import struct
import urllib.request
from pathlib import Path

import numpy as np
from finetune import MODELS, make_space
from fit_emulators import FOLDER, predict

from doept import Categorical, Integer, Real, Space

DATA = Path(__file__).resolve().parents[1] / "output"

#: name -> (repository, SHA-256 of the weights)
BOLT = {
    "qwen3-8b": ("chewwt/hpo_qwen8b_emulator", "abafc83f8220a7a36768e36f2451ba2ae231808d4cdf1a2a0b329c2e9ec49a4e"),
    "qwen3-4b": ("chewwt/hpo_qwen4b_emulator", "e7d290cbbf8f1a9f74d10707314d4b6b2709363c598f35ae71cbf227c46bbc2e"),
}
BOLT_NOISE = 0.029  # measured by the authors of BoLT on the 8B model


class Bolt:
    """Three blocks of (linear, layer normalization, ReLU) and a linear output."""

    space = Space(
        [
            Real("learning_rate", 0.0, 1.0),  # normalized by the authors of BoLT
            Integer("batch_size", 2, 4),
            Integer("rank", 2, 5),
            Integer("alpha", 2, 5),
            Real("dropout", 0.0, 1.0),  # normalized
            Integer("num_layers", 1, 30),
            Categorical("target_modules", (0, 1, 2, 3)),
        ]
    )
    noise = BOLT_NOISE

    def __init__(self, name: str):
        folder = DATA / "bolt" / name.split("-")[1]
        repo, sha = BOLT[name]
        folder.mkdir(parents=True, exist_ok=True)
        for file in ("model.safetensors", "model_standardize.csv"):
            if not (folder / file).exists():
                urllib.request.urlretrieve(f"https://huggingface.co/{repo}/resolve/v0.2.0/{file}", folder / file)
        raw = (folder / "model.safetensors").read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"unexpected weights in {folder}")
        n = struct.unpack("<Q", raw[:8])[0]
        self.w = {}
        for key, v in json.loads(raw[8 : 8 + n]).items():
            if key != "__metadata__":
                a, b = v["data_offsets"]
                self.w[key] = np.frombuffer(raw[8 + n + a : 8 + n + b], "<f4").reshape(v["shape"]).astype(float)
        self.mean, self.sd = map(float, (folder / "model_standardize.csv").read_text().split()[1].split(","))

    def __call__(self, config: dict) -> float:
        u = np.array([p.to_unit(config[p.name]) for p in self.space.params[:6]], float)
        h = np.concatenate([u, np.eye(4)[config["target_modules"]], [1.0]])  # 1: the full training length
        for i in (0, 3, 6):
            h = self.w[f"mlp.{i}.weight"] @ h + self.w[f"mlp.{i}.bias"]
            h = (h - h.mean()) / np.sqrt(h.var() + 1e-5)
            h = np.maximum(h * self.w[f"mlp.{i + 1}.weight"] + self.w[f"mlp.{i + 1}.bias"], 0.0)
        return -float((self.w["mlp.9.weight"] @ h + self.w["mlp.9.bias"])[0] * self.sd + self.mean)


class Trained:
    """Emulator of our training runs, written by ``fit_emulators.py``."""

    def __init__(self, name: str, typical_noise: bool = False):
        self.space = make_space(name)
        with np.load(FOLDER / "emulators" / f"{name}.npz") as f:
            self.weights = dict(f)
        self.noise = float(self.weights["typical_noise" if typical_noise else "noise"])

    def __call__(self, config: dict) -> float:
        return float(predict(self.weights, self.space.encode(config))[0])


TASKS = (*BOLT, *MODELS)


def get_task(name: str, typical_noise: bool = False):
    """``typical_noise``: the median over configurations instead of the root mean square, which a few
    unstable configurations dominate (our own emulators only)."""
    return Bolt(name) if name in BOLT else Trained(name, typical_noise)
