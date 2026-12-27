"""Tables, tests and figure of the LLM tuning study.

    python benchmarks/analyze_llm.py [--manuscript DIR]

The score of a method is the noise-free value of the run with the best observed value, the one
a user would keep. Methods are compared within seeds.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_tasks import get_task  # noqa: E402
from runner import load_rows  # noqa: E402

PROPOSED = "dsd+bo"
LABEL = {
    "dsd+bo": "DSD+BO (proposed)", "lhs+bo": "LHS+BO, 18 first runs", "sobol+bo": "Sobol'+BO, 18 first runs",
    "random+bo": "Random+BO, 18 first runs", "lhs10+bo": "LHS+BO, 10 first runs", "lhs6+bo": "LHS+BO, 6 first runs",
    "shuffled+bo": "Shuffled DSD+BO", "botorch": "BoTorch", "tpe": "TPE", "random": "Random search",
}
GROUPS = [("Proposed", ["dsd+bo"]), ("Baselines", ["random", "tpe", "botorch"]),
          ("Same optimizer, other first runs", ["lhs+bo", "sobol+bo", "random+bo", "lhs10+bo", "lhs6+bo", "shuffled+bo"])]
ORDER = [m for _, ms in GROUPS for m in ms]
MODEL = {"qwen3-8b": "Qwen3-8B", "qwen3-4b": "Qwen3-4B"}


def holm(p):
    p = np.asarray(p, float)
    out, run = np.empty(len(p)), 0.0
    for i, j in enumerate(np.argsort(p)):
        run = max(run, min(1.0, p[j] * (len(p) - i)))
        out[j] = run
    return out


def curves(row):
    """Noise-free value of the best observed run after each run."""
    seen, true = np.array(row["seen"]), np.array(row["true"])
    return np.array([true[np.argmin(seen[: i + 1])] for i in range(len(seen))])


def top_layers(task, n=20000):
    """Share of the best 0.5% of random configurations with the number of layers in the top fifth."""
    U = task.space.snap(np.random.default_rng(0).random((n, task.space.dim)))
    y = np.array([task(c) for c in task.space.decode(U)])
    return np.mean(U[np.argsort(y)[: n // 200], task.space.names.index("num_layers")] > 0.8)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("output/llm/results.jsonl"))
    p.add_argument("--manuscript", type=Path, help="also write the generated files of the paper there")
    a = p.parse_args()
    rows = load_rows(a.results)
    tasks = [t for t in MODEL if t in set(rows.task)]
    data = {}
    for t in tasks:
        part = rows[rows.task == t]
        seeds = sorted(set.intersection(*(set(part[part.method == m].seed) for m in ORDER)))
        data[t] = np.array([[curves(r) for r in part[part.method == m].set_index("seed").loc[seeds].to_dict("records")]
                            for m in ORDER]) * -100.0  # method, seed, run; accuracy in %
    last = {t: v[:, :, -1] for t, v in data.items()}
    ranks = {t: rankdata(-v, axis=0) for t, v in last.items()}
    blocks = np.concatenate([ranks[t] for t in tasks], axis=1)
    k = ORDER.index(PROPOSED)
    others = [i for i in range(len(ORDER)) if i != k]
    pairs = [(t, i) for t in tasks for i in others]
    raw = [wilcoxon(last[t][k], last[t][i]).pvalue for t, i in pairs]
    adjusted = dict(zip(pairs, holm(raw)))
    n = {t: last[t].shape[1] for t in tasks}
    print("seeds:", n, " Friedman p over all blocks: %.2g" % friedmanchisquare(*blocks).pvalue)
    for i, m in enumerate(ORDER):
        text = f"{m:12} rank {blocks[i].mean():.2f}"
        for t in tasks:
            d = last[t][k] - last[t][i]
            text += f" | {t} {last[t][i].mean():.2f} (se {last[t][i].std(ddof=1) / n[t] ** 0.5:.2f})"
            if i != k:
                text += f" diff {d.mean():+.2f} +/- {1.96 * d.std(ddof=1) / n[t] ** 0.5:.2f} p={adjusted[t, i]:.4f}"
        print(text)
    if not a.manuscript:
        return
    out = a.manuscript / "generated"
    out.mkdir(exist_ok=True)

    def cell(t, i):
        star = r"$^{*}$" if i != k and adjusted[t, i] < 0.05 else ""
        text = f"{last[t][i].mean():.2f}"
        return (rf"\textbf{{{text}}}" if last[t][i].mean() == last[t].mean(axis=1).max() else text) + star

    lines = [r"\begin{tabular}{l" + "r" * (len(tasks) + 1) + "}", r"\toprule",
             "Method & " + " & ".join(MODEL[t] for t in tasks) + r" & Mean rank \\"]
    for title, ms in GROUPS:
        lines += [r"\midrule", rf"\multicolumn{{{len(tasks) + 2}}}{{l}}{{\emph{{{title}}}}} \\"]
        lines += [f"{LABEL[m]} & " + " & ".join(cell(t, ORDER.index(m)) for t in tasks)
                  + rf" & {blocks[ORDER.index(m)].mean():.2f} \\" for m in ms]
    (out / "tab_llm.tex").write_text("\n".join([*lines, r"\bottomrule", r"\end{tabular}"]) + "\n")

    # numbers used in the text: \LlmAcc<Method><Task>, \LlmDiff..., \LlmCi..., \LlmP..., \LlmRank<Method>
    name = {"dsd+bo": "Dsd", "random": "Random", "tpe": "Tpe", "botorch": "Botorch", "lhs+bo": "Lhs", "sobol+bo": "Sobol",
            "random+bo": "RandomBo", "lhs10+bo": "LhsTen", "lhs6+bo": "LhsSix", "shuffled+bo": "Shuffled"}
    short = {"qwen3-8b": "Eight", "qwen3-4b": "Four"}
    macro = [rf"\newcommand{{\LlmSeeds}}{{{min(n.values())}}}",
             rf"\newcommand{{\LlmBudget}}{{{data[tasks[0]].shape[2]}}}", r"\newcommand{\LlmInit}{18}"]
    for m in ("dsd+bo", "botorch"):
        macro.append(rf"\newcommand{{\LlmCpu{name[m]}}}{{{rows[rows.method == m].cpu_seconds.mean():.1f}}}")
    for t in tasks:
        macro.append(rf"\newcommand{{\LlmGainTpe{short[t]}}}{{{(last[t][k] - last[t][ORDER.index('tpe')]).mean():.1f}}}")
        macro.append(rf"\newcommand{{\LlmTopLayers{short[t]}}}{{{100 * top_layers(get_task(t)):.0f}}}")
    for i, m in enumerate(ORDER):
        macro.append(rf"\newcommand{{\LlmRank{name[m]}}}{{{blocks[i].mean():.2f}}}")
        for t in tasks:
            macro.append(rf"\newcommand{{\LlmAcc{name[m]}{short[t]}}}{{{last[t][i].mean():.1f}}}")
            if i != k:
                d, q = last[t][k] - last[t][i], adjusted[t, i]
                half = 1.96 * d.std(ddof=1) / n[t] ** 0.5
                macro.append(rf"\newcommand{{\LlmDiff{name[m]}{short[t]}}}{{{d.mean():+.2f}}}")
                macro.append(rf"\newcommand{{\LlmCi{name[m]}{short[t]}}}{{[{d.mean() - half:.2f}, {d.mean() + half:.2f}]}}")
                macro.append(rf"\newcommand{{\LlmP{name[m]}{short[t]}}}{{{'p < 0.001' if q < 0.001 else f'p = {q:.3f}'}}}")
    (out / "numbers_llm.tex").write_text("\n".join(macro) + "\n")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = [("dsd+bo", "#1f5fa8", "-"), ("lhs+bo", "#d1722c", "-"), ("lhs6+bo", "#d1722c", "--"),
             ("botorch", "#3a8f5c", "-"), ("tpe", "#7a5ba6", "-"), ("random", "#888888", "-")]
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.4 * len(tasks), 2.9), squeeze=False)
    for ax, t in zip(axes[0], tasks):
        for m, colour, style in shown:
            y = data[t][ORDER.index(m)].mean(axis=0)[5:]  # all methods start alike
            ax.plot(np.arange(6, len(y) + 6), y, style, color=colour, lw=1.6, label=LABEL[m].replace("'", "′"))
        ax.axvline(18, color="0.7", lw=0.8, ls=":")
        ax.set(title=MODEL[t], xlabel="training runs", xlim=(6, 30))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("accuracy of the kept run (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(out / "fig_llm_anytime.pdf")
    print("wrote", out)


if __name__ == "__main__":
    main()
