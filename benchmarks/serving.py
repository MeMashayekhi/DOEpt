"""One evaluation of a vLLM serving configuration: start ``vllm serve``, replay a fixed
workload against it, stop it and return latency and throughput.

The workload is an open-loop trace: request arrival times, prompts and output lengths depend
only on the workload seed, never on the configuration. Half of the requests share one of a
few long system prompts, so prefix caching has something to reuse. Prompts are random token
ids and every request generates exactly its scheduled number of tokens.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from doept import Categorical, Integer, Real, Space

MODEL = "Qwen/Qwen3-0.6B"
MAX_MODEL_LEN = 4096

SPACE = Space(
    [
        Integer("max_num_seqs", 4, 128, log=True),
        Integer("max_num_batched_tokens", 256, 8192, log=True),
        Real("kv_cache_gib", 0.5, 4.0, log=True),
        Integer("long_prefill_token_threshold", 64, 4096, log=True),
        Integer("stream_interval", 1, 16, log=True),
        Real("client_dummy", 0.0, 1.0),  # never passed to vLLM: a known inert factor
        Categorical("prefix_caching", ("off", "on")),
        Categorical("async_scheduling", ("off", "on")),
    ]
)


@dataclass(frozen=True)
class Workload:
    n_requests: int = 96
    rate: float = 16.0  # requests per second, Poisson
    prompt_median: int = 400
    prompt_sigma: float = 0.8
    prompt_max: int = 3000
    output_median: int = 64
    output_sigma: float = 0.6
    output_max: int = 256
    shared_fraction: float = 0.5
    n_prefixes: int = 4
    prefix_len: int = 768
    seed: int = 0

    def requests(self):
        rng = np.random.default_rng([91, self.seed])
        arrivals = np.cumsum(rng.exponential(1.0 / self.rate, self.n_requests))
        prefixes = rng.integers(1000, 100_000, (self.n_prefixes, self.prefix_len))
        out = []
        for t in arrivals:
            n = int(np.clip(rng.lognormal(np.log(self.prompt_median), self.prompt_sigma), 16, self.prompt_max))
            m = int(np.clip(rng.lognormal(np.log(self.output_median), self.output_sigma), 8, self.output_max))
            ids = rng.integers(1000, 100_000, n)
            if rng.random() < self.shared_fraction:
                ids = np.concatenate([prefixes[rng.integers(self.n_prefixes)], ids])
            out.append((float(t), ids.tolist(), m))
        return out


def server_command(vllm: str, config: dict, port: int) -> list:
    onoff = {"on": True, "off": False}
    cmd = [
        vllm, "serve", MODEL, "--host", "127.0.0.1", "--port", str(port),
        "--max-model-len", str(MAX_MODEL_LEN), "--generation-config", "vllm",
        "--max-num-seqs", str(int(config["max_num_seqs"])),
        "--max-num-batched-tokens", str(int(config["max_num_batched_tokens"])),
        "--kv-cache-memory-bytes", str(int(config["kv_cache_gib"] * 2**30)),
        "--long-prefill-token-threshold", str(int(config["long_prefill_token_threshold"])),
        "--stream-interval", str(int(config["stream_interval"])),
        "--enable-prefix-caching" if onoff[config["prefix_caching"]] else "--no-enable-prefix-caching",
        "--async-scheduling" if onoff[config["async_scheduling"]] else "--no-async-scheduling",
    ]
    return cmd


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def _replay(port: int, requests: list, timeout: float) -> list:
    import aiohttp

    url = f"http://127.0.0.1:{port}/v1/completions"
    loop = asyncio.get_running_loop()
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=timeout)) as session:

        async def one(start, delay, ids, m):
            await asyncio.sleep(max(0.0, start + delay - loop.time()))
            body = {
                "model": MODEL, "prompt": ids, "max_tokens": m, "ignore_eos": True, "temperature": 0,
                "stream": True, "stream_options": {"include_usage": True},
            }
            due, first, tokens = start + delay, None, 0
            async with session.post(url, json=body) as r:
                r.raise_for_status()
                async for line in r.content:
                    if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                        continue
                    msg = json.loads(line[6:])
                    if msg.get("choices") and first is None:
                        first = loop.time()
                    if msg.get("usage"):
                        tokens = msg["usage"]["completion_tokens"]
            end = loop.time()
            if first is None or tokens != m:
                raise RuntimeError(f"expected {m} tokens, got {tokens}")
            return dict(due=due - start, ttft=first - due, e2e=end - due, tokens=tokens, prompt=len(ids))

        start = loop.time() + 0.05
        return await asyncio.gather(*(one(start, *r) for r in requests))


def _metrics(rows: list) -> dict:
    ttft, e2e, n = (np.array([r[k] for r in rows], float) for k in ("ttft", "e2e", "tokens"))
    due = np.array([r["due"] for r in rows])
    makespan = float(np.max(due + e2e) - due.min())
    return dict(
        e2e_mean=float(e2e.mean()), e2e_p95=float(np.quantile(e2e, 0.95)),
        ttft_mean=float(ttft.mean()), ttft_p95=float(np.quantile(ttft, 0.95)),
        tpot_mean=float(np.mean((e2e - ttft) / (n - 1))),
        throughput=float(n.sum() / makespan), makespan=makespan,
    )


def _stop(proc: subprocess.Popen) -> None:
    """Stop the server and its engine process (they share a process group of their own)."""
    for sig, wait in ((signal.SIGINT, 10), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            break
        try:
            proc.wait(wait)
            break
        except subprocess.TimeoutExpired:
            continue
    try:
        os.killpg(proc.pid, signal.SIGKILL)  # engine processes that outlived the server
    except (ProcessLookupError, PermissionError):
        pass


def evaluate(config: dict, workload: Workload, vllm: str, log: Path, repeats: int = 1,
             start_timeout: float = 120.0, run_timeout: float = 180.0) -> dict:
    """Metrics of ``config`` for each repeat, or an ``error`` entry if the server failed."""
    import urllib.request

    port = _free_port()
    t0 = time.time()
    out = dict(config=config, workload=asdict(workload), runs=[], error=None)
    log.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ | {"VLLM_NO_USAGE_STATS": "1", "HF_HUB_OFFLINE": "1"}
    with open(log, "w") as f:
        proc = subprocess.Popen(server_command(vllm, config, port), stdout=f, stderr=subprocess.STDOUT,
                                start_new_session=True, env=env)
        try:
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited with code {proc.returncode} during start-up")
                if time.time() - t0 > start_timeout:
                    raise TimeoutError("server did not start")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1):
                        break
                except OSError:
                    time.sleep(0.1)
            out["startup_s"] = time.time() - t0
            # warm up with other prompts so that kernels are compiled and nothing is cached
            warm = Workload(n_requests=12, rate=50.0, seed=10_000 + workload.seed)
            asyncio.run(_replay(port, warm.requests(), run_timeout))
            for r in range(repeats):
                w = Workload(**(asdict(workload) | {"seed": workload.seed + 1000 * r}))
                out["runs"].append(_metrics(asyncio.run(_replay(port, w.requests(), run_timeout))))
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as resp:
                for line in resp.read().decode().splitlines():
                    if line.startswith("vllm:num_preemptions_total"):
                        out["preemptions"] = float(line.split()[-1])
        except Exception as e:  # noqa: BLE001 - a failed configuration is a result
            out["error"] = f"{type(e).__name__}: {e}"[:300]
        finally:
            _stop(proc)
    out["seconds"] = time.time() - t0
    return out
