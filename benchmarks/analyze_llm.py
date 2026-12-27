"""Table, tests, figure and numbers of the LLM tuning study.

    python benchmarks/analyze_llm.py [--manuscript DIR]

The score of a method is the noise-free value of the run with the best observed value, the one
a user would keep: accuracy in % for the two BoLT tasks (higher is better) and the logarithm of
the validation loss for the others (lower is better; tables show the loss itself, as a geometric
mean). Methods are compared within seeds.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_tasks import BOLT, get_task  # noqa: E402
from runner import load_rows  # noqa: E402

PROPOSED = "dsd+bo"
LABEL = {
    "dsd+bo": "DSD+BO (proposed)", "lhs+bo": "LHS+BO, same number", "sobol+bo": "Sobol'+BO, same number",
    "random+bo": "Random+BO, same number", "lhs10+bo": "LHS+BO, 10 first runs", "lhs6+bo": "LHS+BO, 6 first runs",
    "shuffled+bo": "Shuffled DSD+BO", "botorch": "BoTorch", "tpe": "TPE", "random": "Random search",
}
GROUPS = [("Proposed", ["dsd+bo"]), ("Baselines", ["random", "tpe", "botorch"]),
          ("Same optimizer, other first runs", ["lhs+bo", "sobol+bo", "random+bo", "lhs10+bo", "lhs6+bo", "shuffled+bo"])]
ORDER = [m for _, ms in GROUPS for m in ms]
MODEL = {"qwen3-8b": "Qwen3-8B", "qwen3-4b": "Qwen3-4B", "olmo2-1b": "OLMo-2-1B", "qwen3-0.6b": "Qwen3-0.6B",
         "smollm2-360m": "SmolLM2-360M"}
SHORT = {"qwen3-8b": "Eight", "qwen3-4b": "Four", "olmo2-1b": "Olmo", "qwen3-0.6b": "Small", "smollm2-360m": "Smol"}
NAME = {"dsd+bo": "Dsd", "random": "Random", "tpe": "Tpe", "botorch": "Botorch", "lhs+bo": "Lhs", "sobol+bo": "Sobol",
        "random+bo": "RandomBo", "lhs10+bo": "LhsTen", "lhs6+bo": "LhsSix", "shuffled+bo": "Shuffled"}


def holm(p):
    p = np.asarray(p, float)
    out, run = np.empty(len(p)), 0.0
    for i, j in enumerate(np.argsort(p)):
        run = max(run, min(1.0, p[j] * (len(p) - i)))
        out[j] = run
    return out


def curve(row):
    """Noise-free value of the best observed run after each run."""
    seen, true = np.array(row["seen"]), np.array(row["true"])
    return np.array([true[np.argmin(seen[: i + 1])] for i in range(len(seen))])


def best_region(task, n=20000):
    """Mean position (0 to 1) of the best 0.5% of random configurations, per parameter, and the
    share of them with every numeric parameter between 0.2 and 0.8."""
    U = task.space.snap(np.random.default_rng(0).random((n, task.space.dim)))
    top = U[np.argsort([task(c) for c in task.space.decode(U)])[: n // 200]]
    return dict(zip(task.space.names, top.mean(axis=0))), top[:, task.space.names.index("num_layers")]


def shown(task, value):
    """A mean score as printed in the table."""
    return f"{-100.0 * value:.2f}" if task in BOLT else f"{np.exp(value):.3f}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("output/llm/results.jsonl"))
    p.add_argument("--manuscript", type=Path, help="also write the generated files of the paper there")
    a = p.parse_args()
    rows = load_rows(a.results)
    tasks = [t for t in MODEL if t in set(rows.task)]
    data = {}  # task -> method, seed, run; smaller is better
    for t in tasks:
        part = rows[rows.task == t]
        seeds = sorted(set.intersection(*(set(part[part.method == m].seed) for m in ORDER)))
        data[t] = np.array([[curve(r) for r in part[part.method == m].set_index("seed").loc[seeds].to_dict("records")]
                            for m in ORDER])
    last = {t: v[:, :, -1] for t, v in data.items()}
    ranks = {t: rankdata(v, axis=0) for t, v in last.items()}
    overall = np.mean([ranks[t].mean(axis=1) for t in tasks], axis=0)
    k = ORDER.index(PROPOSED)
    others = [i for i in range(len(ORDER)) if i != k]
    pairs = [(t, i) for t in tasks for i in others]
    adjusted = dict(zip(pairs, holm([wilcoxon(last[t][k], last[t][i]).pvalue for t, i in pairs])))
    # positive: the proposed method is better, in points of accuracy or % of the loss
    gain = {(t, i): (last[t][i] - last[t][k]) * 100.0 for t, i in pairs}
    interval = {q: 1.96 * d.std(ddof=1) / len(d) ** 0.5 for q, d in gain.items()}
    n = {t: last[t].shape[1] for t in tasks}
    print("seeds:", n, "| Friedman p: %.2g" % friedmanchisquare(*np.concatenate([ranks[t] for t in tasks], axis=1)).pvalue)
    for i, m in enumerate(ORDER):
        print(f"{m:12} mean rank {overall[i]:.2f} | " + " | ".join(
            f"{t} {shown(t, last[t][i].mean())} r{ranks[t][i].mean():.2f}" + (
                f" {gain[t, i].mean():+.2f}+/-{interval[t, i]:.2f} p={adjusted[t, i]:.3f}" if i != k else "") for t in tasks))
    if not a.manuscript:
        return
    out = a.manuscript / "generated"
    out.mkdir(exist_ok=True)

    def cell(t, i):
        text = shown(t, last[t][i].mean())
        if i == np.argmin(last[t].mean(axis=1)):
            text = rf"\textbf{{{text}}}"
        if i != k and adjusted[t, i] < 0.05:
            text += r"$^{*}$" if gain[t, i].mean() > 0 else r"$^{\dagger}$"
        return text

    lines = [r"\begin{tabular}{l" + "r" * (len(tasks) + 1) + "}", r"\toprule",
             "& " + rf"\multicolumn{{{sum(t in BOLT for t in tasks)}}}{{c}}{{Accuracy (\%)}} & "
             + rf"\multicolumn{{{sum(t not in BOLT for t in tasks)}}}{{c}}{{Validation loss}} & \\",
             "Method & " + " & ".join(MODEL[t] for t in tasks) + r" & Mean rank \\"]
    best = overall.min()
    for title, ms in GROUPS:
        lines += [r"\midrule", rf"\multicolumn{{{len(tasks) + 2}}}{{l}}{{\emph{{{title}}}}} \\"]
        for m in ms:
            i = ORDER.index(m)
            r = rf"\textbf{{{overall[i]:.2f}}}" if overall[i] == best else f"{overall[i]:.2f}"
            lines.append(f"{LABEL[m]} & " + " & ".join(cell(t, i) for t in tasks) + rf" & {r} \\")
    (out / "tab_llm.tex").write_text("\n".join([*lines, r"\bottomrule", r"\end{tabular}"]) + "\n")

    macro = {"Seeds": str(min(n.values())), "Budget": str(data[tasks[0]].shape[2]), "Tests": str(len(pairs)), "Models": str(len(tasks))}
    for m in ("dsd+bo", "botorch"):
        macro["Cpu" + NAME[m]] = f"{rows[rows.method == m].cpu_seconds.mean():.1f}"
    for i, m in enumerate(ORDER):
        macro["Rank" + NAME[m]] = f"{overall[i]:.2f}"
        if i != k:
            macro["Better" + NAME[m]] = str(sum(adjusted[t, i] < 0.05 and gain[t, i].mean() > 0 for t in tasks))
            macro["Worse" + NAME[m]] = str(sum(adjusted[t, i] < 0.05 and gain[t, i].mean() < 0 for t in tasks))
        for t in tasks:
            macro["Rank" + NAME[m] + SHORT[t]] = f"{ranks[t][i].mean():.2f}"
            macro["Score" + NAME[m] + SHORT[t]] = shown(t, last[t][i].mean())
            if i != k:
                d, h, q = gain[t, i].mean(), interval[t, i], adjusted[t, i]
                macro["Diff" + NAME[m] + SHORT[t]] = f"{d:+.2f}".replace("-", "$-$") if t in BOLT else f"{d:+.1f}".replace("-", "$-$")
                macro["Ci" + NAME[m] + SHORT[t]] = (f"[{d - h:.2f}, {d + h:.2f}]" if t in BOLT else f"[{d - h:.1f}, {d + h:.1f}]").replace("-", "$-$")
                macro["P" + NAME[m] + SHORT[t]] = "p < 0.001" if q < 0.001 else f"p = {q:.3f}"
    for t in tasks:
        task = get_task(t)
        where, layers = best_region(task)
        macro["TopLayers" + SHORT[t]] = f"{100 * np.mean(layers > 0.8):.0f}"
        macro["TopRate" + SHORT[t]] = f"{where['learning_rate']:.2f}"
        macro["Noise" + SHORT[t]] = f"{100 * task.noise:.1f}"
        if t not in BOLT:
            macro["Rsq" + SHORT[t]], macro["Rho" + SHORT[t]] = f"{task.weights['r2']:.2f}", f"{task.weights['rho']:.2f}"
        print(t, {name: round(float(v), 2) for name, v in where.items()}, "layers in the top fifth:", macro["TopLayers" + SHORT[t]])
    (out / "numbers_llm.tex").write_text("".join(rf"\newcommand{{\Llm{a}}}{{{b}}}" + "\n" for a, b in macro.items()))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lines = [("dsd+bo", "#1f5fa8", "-"), ("lhs+bo", "#d1722c", "-"), ("lhs6+bo", "#d1722c", "--"),
             ("botorch", "#3a8f5c", "-"), ("tpe", "#7a5ba6", "-"), ("random", "#888888", "-")]
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 5.0))
    for ax, t in zip(axes.flat, tasks):
        for m, colour, style in lines:
            y = data[t][ORDER.index(m)].mean(axis=0)[5:]  # all methods start alike
            y = -100.0 * y if t in BOLT else np.exp(y)
            ax.plot(np.arange(6, len(y) + 6), y, style, color=colour, lw=1.6, label=LABEL[m])
        ax.axvline(18 if t in BOLT else 17, color="0.7", lw=0.8, ls=":")
        ax.set(title=MODEL[t], xlim=(6, 30), ylabel="accuracy (%)" if t in BOLT else "validation loss")
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[1, :2]:
        ax.set_xlabel("training runs")
    axes[0, 2].set_xlabel("training runs")
    for ax in list(axes.flat)[len(tasks):]:
        ax.axis("off")
    axes.flat[len(tasks) - 1].figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="center", bbox_to_anchor=(0.84, 0.27),
                                            frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_llm_anytime.pdf")
    print("wrote", out)


if __name__ == "__main__":
    main()
