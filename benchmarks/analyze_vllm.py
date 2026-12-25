"""Tables, figures and numbers of study 4 (screening, vLLM). Called by analyze.py."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from emulator import RESPONSES, Emulator, K, cv_r2, sobol_indices  # noqa: E402
from run_vllm_emulated import CAT, N0, encode, measurements  # noqa: E402
from runner import load_rows  # noqa: E402
from screening import RANKERS, main_effects, top_k  # noqa: E402
from serving import SPACE  # noqa: E402

DESIGN_LABELS = {"dsd": "DSD", "dsd-s": "DSD(0.6)", "lhs": "LHS", "lhs-s": "LHS(0.6)", "random": "Random"}
RANK_LABELS = {"main": "main effects", "fanova": "fANOVA", "ped": "PED-ANOVA"}
DESIGN_KEYS = {"dsd": "Dsd", "dsd-s": "DsdS", "lhs": "Lhs", "lhs-s": "LhsS", "random": "Random"}
RANK_KEYS = {"main": "Main", "fanova": "Fanova", "ped": "Ped"}
RESPONSE_KEYS = {"e2e_mean": "Lat", "ttft_mean": "Ttft", "tpot_mean": "Tpot"}
TUNER_LABELS = {"random": "Random", "tpe": "TPE", "lhs-s+bo": "LHS(0.6)+BO", "dsd-s+bo": "DSD(0.6)+BO",
                "screen+bo": "Screen, then BO", "guess+bo": "Random 3, then BO"}
TUNER_KEYS = {"random": "Random", "tpe": "Tpe", "lhs-s+bo": "LhsSBo", "dsd-s+bo": "DsdSBo", "screen+bo": "Screen",
              "guess+bo": "Guess"}
SETTING_LABELS = {
    "max_num_seqs": "max-num-seqs", "max_num_batched_tokens": "max-num-batched-tokens",
    "kv_cache_gib": "KV cache size", "long_prefill_token_threshold": "long-prefill-token-threshold",
    "stream_interval": "stream-interval", "client_dummy": "dummy (inert)", "prefix_caching": "prefix caching",
    "async_scheduling": "async scheduling",
}


def grid(df: pd.DataFrame, columns: list, value: str) -> pd.DataFrame:
    """Mean of ``value`` in percent, designs x rankings in rows and ``columns`` across."""
    t = 100 * df.pivot_table(index=["design", "ranking"], columns=columns, values=value)
    t = t.loc[[(d, r) for d in DESIGN_LABELS for r in RANK_LABELS]]
    t.index = pd.Index([f"{DESIGN_LABELS[d]}, {RANK_LABELS[r]}" for d, r in t.index], name="Design, ranking")
    return t


def analyze_screening(path: Path, out: Path, num, latex_table):
    df = load_rows(path)
    n = df.instance.nunique()
    num.add("Instances", int(n))
    num.add("Runs", int(df.n.iloc[0]))
    num.add("Guess", 100 * 3 / 8, "{:.0f}")
    t = grid(df, ["kind", "noise"], "found")[["monotone", "interior"]]
    t.to_csv(out / "screening.csv")
    noises = sorted(df.noise.unique())
    latex_table(
        t, out / "tab_screening.tex",
        caption=(f"Simulated screening: share (\\%) of the 3 parameters that matter, out of 8, found from {df.n.iloc[0]} "
                 f"runs, over {n} problems per column (guessing finds 37.5\\%). Columns give the noise "
                 "relative to the signal. The highest value of each column is in bold."),
        tag="screening", fmt="{:.0f}", bold_max=True,
        groups=[("monotone effects", len(noises)), ("optimum inside the range", len(noises))],
        headers=[f"{x:g}" for x in noises] * 2,
    )
    for kind, kk in (("monotone", "Mono"), ("interior", "Int")):
        for s, sk in zip(noises, ("Low", "High")):
            for d in DESIGN_LABELS:
                for r in RANK_LABELS:
                    v = df[(df.kind == kind) & (df.noise == s) & (df.design == d) & (df.ranking == r)].found.mean()
                    num.add(kk + sk + DESIGN_KEYS[d] + RANK_KEYS[r], 100 * v, "{:.0f}")


def analyze_vllm(path: Path, out: Path, num, latex_table, save, rel_p):
    df, ok = measurements(path)
    ref, dsd, centre = (ok[ok.kind == k] for k in ("reference", "dsd", "centre"))
    num.add("Configs", len(df))
    num.add("Failed", int(df.error.notna().sum()))
    num.add("Reference", len(ref))
    num.add("Centre", len(centre))
    num.add("DsdRuns", N0)
    num.add("SecondsMedian", float(df.seconds.median()), "{:.0f}")
    num.add("Hours", float(df.seconds.sum() / 3600), "{:.1f}")
    lat = np.exp(ref.e2e_mean)
    num.add("LatMin", float(lat.min()))
    num.add("LatMax", float(lat.max()))
    num.add("LatRatio", float(lat.max() / lat.min()), "{:.0f}")
    num.add("LatCentre", float(np.exp(centre.e2e_mean.mean())))
    num.add("NoisePct", 100 * float(centre.e2e_mean.std(ddof=1)), "{:.1f}")
    drift = stats.spearmanr(np.arange(len(centre)), centre.e2e_mean)
    num.add("DriftRho", float(drift.statistic))
    num.add("DriftP", rel_p(drift.pvalue))

    U = encode(ref.config)
    rows, truth = {}, {}
    for r, name in RESPONSES.items():
        key, y = RESPONSE_KEYS[r], ref[r].to_numpy()
        num.add("RsqGp" + key, cv_r2(SPACE, U, y, "gp"))
        num.add("RsqTrees" + key, cv_r2(SPACE, U, y, "trees"))
        _, total = sobol_indices(Emulator(SPACE, U, y, "gp"), SPACE.dim)
        _, tt = sobol_indices(Emulator(SPACE, U, y, "trees"), SPACE.dim)
        truth[r] = top_k(total, K, np.random.default_rng(0))
        num.add("AgreeTrees" + key, len(truth[r] & top_k(tt, K, np.random.default_rng(0))))
        num.add("Top" + key, ", ".join(SETTING_LABELS[SPACE.params[j].name] for j in np.argsort(-total)[:K]))
        num.add("TopShare" + key, 100 * float(np.sort(total)[-K:].sum() / total.sum()), "{:.0f}")
        num.add("Dummy" + key, float(total[[p.name for p in SPACE.params].index("client_dummy")]), "{:.3f}")
        rows[(name, "index")] = total
        # each real DSD on its own measurements; a failed run is left out
        found, top1, votes = [], [], np.zeros(SPACE.dim)
        for _, g in dsd.groupby("rep"):
            e = main_effects(encode(g.config), g[r].to_numpy(), CAT)
            picked = top_k(e, K, np.random.default_rng(1))
            votes[list(picked)] += 1
            found.append(len(picked & truth[r]) / K)
            top1.append(int(np.argmax(e) == np.argmax(total)))
        rows[(name, "DSDs")] = votes
        if found:
            num.add("RealDsd" + key, 100 * float(np.mean(found)), "{:.0f}")
            num.add("RealDsdTopOne" + key, int(sum(top1)))
            num.add("RealDsdN", len(found))
        # as many real runs drawn at random from the reference points
        rng = np.random.default_rng(2)
        draws = [rng.choice(len(ref), N0, replace=False) for _ in range(200)]
        for rank, fn in RANKERS.items():
            hit = [len(top_k(fn(U[i], y[i], CAT), K, rng) & truth[r]) / K for i in draws]
            num.add("RealRandom" + RANK_KEYS[rank] + key, 100 * float(np.mean(hit)), "{:.0f}")
    t = pd.DataFrame(rows, index=pd.Index([SETTING_LABELS[p.name] for p in SPACE.params], name="Setting"))
    t = t.sort_values(("latency", "index"), ascending=False)
    t.to_csv(out / "vllm_importance.csv")
    shown = t.copy()
    for c in shown.columns:
        shown[c] = [f"{v:.0f}" if c[1] == "DSDs" else f"{v:.2f}" for v in t[c]]
    latex_table(
        shown, out / "tab_vllm_importance.tex",
        caption=(f"vLLM settings: total Sobol' index from an emulator fitted to {len(ref)} measured configurations, "
                 f"and the number of the {dsd.rep.nunique()} measured {N0}-run DSDs that placed the setting among "
                 f"their {K} largest main effects. The dummy is never passed to the server."),
        tag="vllm-importance", groups=[(n, 2) for n in RESPONSES.values()], headers=["index", "DSDs"] * len(RESPONSES),
    )


def analyze_vllm_emulated(path: Path, out: Path, num, latex_table, save, rel_p, holm):
    df = load_rows(path)
    s = df[df.part == "screen"].rename(columns={"method": "design"})
    num.add("Screens", int(s.instance.nunique()))
    t = grid(s[s.emulator == "gp"], ["response"], "found")[list(RESPONSES)]
    grid(s, ["emulator", "response"], "found").to_csv(out / "vllm_screening.csv")
    latex_table(
        t, out / "tab_vllm_screening.tex",
        caption=(f"Screening vLLM on the emulator: share (\\%) of the {K} most important of the eight settings found from "
                 f"{N0} noisy runs, over {s.instance.nunique()} repeats. The highest value of each column is in bold."),
        tag="vllm-screening", fmt="{:.0f}", bold_max=True, headers=list(RESPONSES.values()),
    )
    for (em, r, d, rk), v in s.groupby(["emulator", "response", "design", "ranking"]).found.mean().items():
        num.add("Emu" + {"gp": "", "trees": "Trees"}[em] + RESPONSE_KEYS[r] + DESIGN_KEYS[d] + RANK_KEYS[rk], 100 * v, "{:.0f}")

    u = df[df.part == "tune"].copy()
    u["final"] = [100 * (np.exp(x[-1]) - 1) for x in u.regret]
    budget = len(u.regret.iloc[0])
    num.add("Tunes", int(u.instance.nunique()))
    num.add("Budget", budget)
    tab = u.pivot_table(index="method", columns=["emulator", "response"], values="final", aggfunc="median")
    tab = tab[[(e, r) for e in ("gp", "trees") for r in RESPONSES]].loc[list(TUNER_LABELS)]
    tab.index = pd.Index([TUNER_LABELS[m] for m in tab.index], name="Method")
    tab.to_csv(out / "vllm_tuning.csv")
    latex_table(
        tab, out / "tab_vllm_tuning.tex",
        caption=(f"Tuning vLLM on emulators with {budget} evaluations: median excess (\\%) of the selected configuration "
                 f"over the best response known, over {u.instance.nunique()} repeats. ``Screen, then BO'' spends "
                 f"{N0} runs on an unshrunk DSD and tunes the {K} settings with the largest main effects; ``Random 3'' "
                 "tunes three settings drawn at random after the same DSD."),
        tag="vllm-tuning", fmt="{:.1f}", bold_min_cols=list(tab.columns),
        groups=[("Gaussian process", 3), ("extra trees", 3)], headers=list(RESPONSES.values()) * 2,
    )
    for (em, r), g in u.groupby(["emulator", "response"]):
        ek = {"gp": "", "trees": "Trees"}[em] + RESPONSE_KEYS[r]
        w = g.pivot_table(index="instance", columns="method", values="final")
        p = holm({m: stats.wilcoxon(w["screen+bo"], w[m], zero_method="zsplit").pvalue for m in w if m != "screen+bo"})
        for m in w:
            num.add("Tune" + ek + TUNER_KEYS[m], float(w[m].median()), "{:.1f}")
            if m != "screen+bo":
                win = (w["screen+bo"] < w[m]).mean() + 0.5 * (w["screen+bo"] == w[m]).mean()
                num.add("TuneWin" + ek + TUNER_KEYS[m], 100 * float(win), "{:.0f}")
                num.add("TuneP" + ek + TUNER_KEYS[m], rel_p(p[m]))

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0))
    colors = {"random": "#7f7f7f", "tpe": "#3a9d5d", "lhs-s+bo": "#8c3d10", "dsd-s+bo": "#1b6ca8", "screen+bo": "#c44e52",
              "guess+bo": "#c44e52"}
    for ax, (r, name) in zip(axes, RESPONSES.items()):
        for m in TUNER_LABELS:
            g = u[(u.emulator == "gp") & (u.response == r) & (u.method == m)]
            y = 100 * (np.exp(np.median(np.array(g.regret.tolist()), axis=0)) - 1)
            ax.plot(np.arange(1, budget + 1), np.maximum(y, 0.1), color=colors[m], lw=1.6,
                    ls=":" if m == "guess+bo" else "-", label=TUNER_LABELS[m])
        ax.axvline(N0, color="k", ls=":", lw=0.8)
        ax.set_yscale("log")
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("evaluations")
    axes[0].set_ylabel("excess over best known (%)")
    axes[-1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, out, "fig_vllm_tuning")
