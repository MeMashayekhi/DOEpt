"""Tables, figures and numbers for the paper from the benchmark results.

    uv run --group bench python benchmarks/analyze.py [--out output] [--suffix _quick]
                                                      [--manuscript manuscript]

Reads output/<study><suffix>/results.jsonl for the studies that have results and writes
output/<study><suffix>/analysis/: CSV tables, LaTeX tables (``*.tex``), figures (PDF and
PNG) and ``numbers.tex``, LaTeX macros with the numbers quoted in the text. With
``--manuscript DIR`` the LaTeX tables, figures and macros are also copied to DIR/generated.
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_vllm import analyze_screening, analyze_vllm, analyze_vllm_emulated  # noqa: E402
from runner import load_rows  # noqa: E402

LABELS = {
    "random": "Random",
    "sobol": "Sobol'",
    "tpe": "TPE",
    "dsd+bo": "DSD+BO",
    "lhs+bo": "LHS+BO",
    "lhs+bo16": "LHS+BO, 16 averaged",
    "sobol+bo": "Sobol'+BO",
    "random+bo": "Random+BO",
    "dsd+zoom": "DSD+zoom",
    "lhs+zoom": "LHS+zoom",
    "dsd": "DSD",
    "pb": "PB",
    "ff5": "FF(V)",
    "lhs": "LHS",
}
PROBLEM_LABELS = {"breast_cancer": "breast cancer"}
#: method -> line style in the anytime figures (the same in every study)
STYLES = {
    "random": dict(color="#7f7f7f", ls="-"), "sobol": dict(color="#c44e52", ls=":"),
    "tpe": dict(color="#3a9d5d", ls="-"), "lhs+bo": dict(color="#e07b39", ls="-"),
    "lhs+bo16": dict(color="#8c3d10", ls="-."),
    "sobol+bo": dict(color="#c44e52", ls="-"), "random+bo": dict(color="#7f7f7f", ls="--"),
    "dsd+bo": dict(color="#1b6ca8", ls="-"), "dsd+zoom": dict(color="#9b59b6", ls="-"),
    "lhs+zoom": dict(color="#e07b39", ls="--"),
}
EPS = 1e-12
#: method -> letters-only key for LaTeX macro names
KEYS = {
    "random": "Random", "sobol": "Sobol", "tpe": "Tpe", "dsd+bo": "DsdBo", "lhs+bo": "LhsBo", "lhs+bo16": "LhsBoAvg",
    "sobol+bo": "SobolBo", "random+bo": "RandomBo", "dsd+zoom": "DsdZoom", "lhs+zoom": "LhsZoom",
}


# ------------------------------------------------------------------ small helpers


def label(name: str) -> str:
    return LABELS.get(name, name)


def tex_escape(s) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def latex_table(frame: pd.DataFrame, path: Path, caption: str, tag: str, fmt="{:.2f}", bold_min_cols=(), note="",
                groups=None, headers=None, bold_row_min=False, bold_max=False, size="small"):
    """A booktabs table; the minimum of each column in ``bold_min_cols`` is set in bold.

    ``groups`` is a list of (label, number of columns) for a header row above the column names
    (an empty label leaves the columns ungrouped); ``headers`` replaces the column names shown.
    With ``bold_row_min`` the minimum of each row is set in bold instead, with ``bold_max`` the
    maximum of each column.
    """
    cols = list(frame.columns)
    lines = [
        r"\begin{table}[tbp]",
        r"\centering",
        "\\" + size,
        rf"\caption{{{caption}}}",
        rf"\label{{tab:{tag}}}",
        r"\begin{tabular}{l" + "r" * len(cols) + "}",
        r"\toprule",
    ]
    if groups:
        cells, rules, start = [""], [], 2
        for name, n in groups:
            cells.append(rf"\multicolumn{{{n}}}{{c}}{{{tex_escape(name)}}}" if name and n > 1 else tex_escape(name))
            if name:
                rules.append(rf"\cmidrule(lr){{{start}-{start + n - 1}}}")
            cells += [""] * (n - 1) if not (name and n > 1) else []
            start += n
        lines += [" & ".join(cells) + r" \\", " ".join(rules)]
    names = headers if headers is not None else [tex_escape(c) for c in cols]
    lines += [
        " & ".join([tex_escape(frame.index.name or "")] + list(names)) + r" \\",
        r"\midrule",
    ]
    mins = {c: frame[c].max() for c in cols} if bold_max else {c: frame[c].min() for c in bold_min_cols if c in frame}
    for idx, row in frame.iterrows():
        cells = [tex_escape(idx)]
        if bold_row_min:
            mins = {c: pd.to_numeric(row, errors="coerce").min() for c in cols}
        for c in cols:
            v = row[c]
            if isinstance(v, str):
                cells.append(tex_escape(v))
            elif v is None or (isinstance(v, float) and math.isnan(v)):
                cells.append("--")
            else:
                s = fmt.format(v).replace("-", "$-$")
                cells.append(rf"\textbf{{{s}}}" if c in mins and np.isclose(v, mins[c]) else s)
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines.append(rf"\par\smallskip\footnotesize {note}")
    lines.append(r"\end{table}")
    path.write_text("\n".join(lines) + "\n")


class Numbers:
    """Collects ``\\newcommand`` macros for numbers quoted in the paper."""

    def __init__(self, prefix: str):
        self.prefix, self.items = prefix, {}

    def add(self, name: str, value, fmt="{:.2f}"):
        if isinstance(value, (int, np.integer)):
            text = f"{int(value):,}".replace(",", "{,}")
        elif isinstance(value, (float, np.floating)):
            text = fmt.format(value)
        else:
            text = tex_escape(value)
        self.items[self.prefix + name] = text

    def write(self, path: Path):
        lines = ["% generated by benchmarks/analyze.py; do not edit"]
        lines += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in self.items.items()]
        path.write_text("\n".join(lines) + "\n")


def save(fig, out: Path, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


def rel_p(p: float) -> str:
    """``p`` with its relation for the text, used as ``$p \\Macro$``."""
    return "< 0.001" if p < 0.001 else f"= {fmt_p(p)}"


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def best_so_far(values, budget):
    v = np.array([np.nan if x is None else x for x in values], dtype=float)[:budget]
    v = np.where(np.isfinite(v), v, np.inf)
    return np.minimum.accumulate(v)


def rank_blocks(frame: pd.DataFrame, block: list, item: str, value: str) -> pd.DataFrame:
    """Average ranks (1 = best, smallest value) of ``item`` within each block."""
    out = frame.copy()
    out["rank"] = out.groupby(block)[value].rank(method="average")
    return out


def wilcoxon_vs(frame, block, item, value, reference):
    """Holm-adjusted Wilcoxon signed-rank p-values of every item against ``reference``."""
    wide = frame.pivot_table(index=block, columns=item, values=value)
    pvals = {}
    for c in wide.columns:
        if c == reference:
            continue
        d = (wide[c] - wide[reference]).dropna()
        if (d != 0).sum() < 5:
            pvals[c] = 1.0
            continue
        pvals[c] = stats.wilcoxon(d[d != 0]).pvalue
    return holm(pvals)


# ------------------------------------------------------------------ study 1


def analyze_oneshot(path: Path, out: Path, num: Numbers):
    df = load_rows(path).drop_duplicates(["task_id", "group", "design"])
    key = ["problem", "dim", "location", "instance", "group"]
    base = df[df.design == "random"].set_index(key)["best"].rename("base")
    df = df.join(base, on=key)
    df["lr"] = np.log10((df.best + EPS) / (df.base + EPS))
    df["win"] = (df.best < df.base).astype(float) + 0.5 * (df.best == df.base)
    num.add("Instances", int(df.instance.nunique()))
    num.add("Problems", int(df.problem.nunique()))
    num.add("Rows", len(df))

    # median log10 ratio by design and location (structured designs in their own group;
    # space-filling designs at the DSD size)
    own = df[df.group == df.design.where(df.design.isin(["pb", "ff5"]), "dsd")]
    summary = own.groupby(["location", "design"]).agg(median=("lr", "median"), win=("win", "mean")).reset_index()
    summary.to_csv(out / "oneshot_summary.csv", index=False)
    t = summary[summary.design != "random"].pivot(index="design", columns="location", values="median")
    t = t.loc[[d for d in ("dsd", "pb", "ff5", "lhs", "sobol") if d in t.index]]
    t.index = pd.Index([label(i) for i in t.index], name="Design")
    latex_table(
        t, out / "tab_oneshot.tex",
        caption=(r"One-shot designs: median over problems, dimensions and instances of $\log_{10}$ of the best value "
                 "relative to a uniform random design of the same size (negative is better), with the optimum in the "
                 "central half of each range (interior) or anywhere in the box. LHS and Sobol' designs have as many "
                 "runs as the DSD."),
        tag="oneshot", bold_min_cols=list(t.columns),
    )

    d = df[(df.group == "dsd") & (df.design != "random")]
    per = d.pivot_table(index=["location", "problem"], columns="design", values="lr", aggfunc="median")
    per = per[["dsd", "lhs", "sobol"]].rename(columns=label)
    per.to_csv(out / "oneshot_by_problem.csv")
    for loc, t in per.groupby(level="location"):
        t = t.droplevel("location")
        t.index = pd.Index([str(i).capitalize() for i in t.index], name="Problem")
        latex_table(
            t, out / f"tab_oneshot_problem_{loc}.tex",
            caption=(f"One-shot designs by problem, optimum {loc}: median $\\log_{{10}}$ ratio of the best value to that "
                     "of a random design of the same size (negative is better), at the DSD's run count; the best "
                     "design for each problem is in bold."),
            tag=f"oneshot-problem-{loc}", bold_row_min=True,
        )

    # numbers for the text
    names = {"dsd": "Dsd", "pb": "Pb", "ff5": "Ff", "lhs": "Lhs", "sobol": "Sobol"}
    for r in summary[summary.design != "random"].itertuples():
        num.add(names[r.design] + {"interior": "Int", "anywhere": "Any"}[r.location], r.median)
    for loc, g in d.groupby("location"):
        w = g.pivot_table(index=key, columns="design", values="best")
        num.add("DsdVsLhsWin" + {"interior": "Int", "anywhere": "Any"}[loc],
                100 * ((w.dsd < w.lhs).mean() + 0.5 * (w.dsd == w.lhs).mean()), "{:.0f}")
    return summary


# ------------------------------------------------------------------ study 2


def _final(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["final"] = [best_so_far(v, b)[-1] for v, b in zip(frame["values"], frame["budget"])]
    frame["at_init"] = [best_so_far(v, b)[n - 1] for v, b, n in zip(frame["values"], frame["budget"], frame["n_init"])]
    return frame


def _rank_curve(frame, block, fracs):
    rows = []
    traj = {i: best_so_far(v, b) for i, (v, b) in enumerate(zip(frame["values"], frame["budget"]))}
    frame = frame.reset_index(drop=True)
    for f in fracs:
        tmp = frame[block + ["method"]].copy()
        tmp["v"] = [traj[i][max(0, int(math.ceil(f * frame.budget[i])) - 1)] for i in range(len(frame))]
        tmp["rank"] = tmp.groupby(block)["v"].rank(method="average")
        r = tmp.groupby("method")["rank"].mean()
        rows += [dict(frac=f, method=m, rank=v) for m, v in r.items()]
    return pd.DataFrame(rows)


def analyze_sequential(path: Path, out: Path, num: Numbers):
    df = _final(load_rows(path).drop_duplicates("task_id"))
    block = ["problem", "dim", "location", "instance"]
    complete = df.groupby(block)["method"].transform("nunique") == df.method.nunique()
    df = df[complete]
    df = rank_blocks(df, block, "method", "final")
    num.add("Runs", len(df))
    num.add("Blocks", int(df.groupby(block).ngroups))
    num.add("Methods", int(df.method.nunique()))

    cols = {"all": df}
    for dim in sorted(df.dim.unique()):
        cols[f"$d={dim}$"] = df[df.dim == dim]
    for loc in ("interior", "anywhere"):
        cols[loc] = df[df.location == loc]
    table = pd.DataFrame({k: v.groupby("method")["rank"].mean() for k, v in cols.items()})
    table = table.sort_values("all")
    best = table.index[0]
    p_adj = wilcoxon_vs(df, block, "method", "final", best)
    table["Holm $p$"] = ["--" if m == best else fmt_p(p_adj[m]) for m in table.index]
    table.to_csv(out / "sequential_ranks.csv")
    t = table.copy()
    t.index = [label(i) for i in t.index]
    t.index.name = "Method"
    wide = df.pivot_table(index=block, columns="method", values="final")
    fr = stats.friedmanchisquare(*[wide[c].values for c in wide.columns])
    latex_table(
        t, out / "tab_sequential.tex",
        caption=(
            f"Synthetic problems, equal budgets ($n_0 + 4d$ evaluations): mean rank of the best value found "
            f"(1 is best; {df.method.nunique()} methods; ties share ranks) over "
            f"{df.groupby(block).ngroups} problem instances. The last column tests each method against the "
            f"best-ranked one (Wilcoxon signed-rank, Holm-adjusted). Friedman test: "
            f"$\\chi^2={fr.statistic:.1f}$, $p {rel_p(fr.pvalue)}$."
        ),
        tag="sequential", bold_min_cols=[c for c in t.columns if c != "Holm $p$"],
    )
    num.add("Best", label(best))
    num.add("BestRank", table.loc[best, "all"])
    for m in table.index:
        num.add("Rank" + KEYS[m], table.loc[m, "all"])
        for col in table.columns[1:-1]:
            tag = col.replace("$d=", "D").replace("$", "").replace("interior", "Int").replace("anywhere", "Any")
            tag = "".join(ch for ch in tag.replace("4", "Four").replace("8", "Eight").replace("12", "Twelve") if ch.isalpha())
            num.add("Rank" + KEYS[m] + tag, table.loc[m, col])
    num.add("FriedmanChi", fr.statistic, "{:.1f}")

    # paired comparisons of interest
    def win(a, b, frame=df):
        w = frame.pivot_table(index=block, columns="method", values="final")
        if a not in w or b not in w:
            return np.nan
        return 100 * ((w[a] < w[b]).mean() + 0.5 * (w[a] == w[b]).mean())

    for a, b, name in [
        ("dsd+bo", "lhs+bo", "DsdVsLhsBO"),
        ("dsd+bo", "tpe", "DsdBOVsTpe"),
        ("dsd+bo", "random", "DsdBOVsRandom"),
        ("dsd+zoom", "random", "DsdZoomVsRandom"),
        ("lhs+bo", "random+bo", "LhsVsRandomBO"),
        ("lhs+bo16", "lhs+bo", "AveragedVsOneFit"),
    ]:
        num.add("Win" + name, win(a, b), "{:.0f}")

    # anytime mean ranks
    fracs = np.linspace(0.1, 1.0, 19)
    show = [m for m in ("random", "tpe", "lhs+bo", "lhs+bo16", "dsd+bo", "dsd+zoom") if m in df.method.unique()]
    fig, axes = plt.subplots(1, df.dim.nunique(), figsize=(3.2 * df.dim.nunique(), 3.1), sharey=True, squeeze=False)
    for ax, dim in zip(axes[0], sorted(df.dim.unique())):
        sub = df[(df.dim == dim) & df.method.isin(show)]
        curve = _rank_curve(sub, block, fracs)
        for m in show:
            c = curve[curve.method == m]
            ax.plot(c.frac, c["rank"], label=label(m), lw=1.6, **STYLES.get(m, {}))
        n0b = (sub.n_init / sub.budget).iloc[0]
        ax.axvline(n0b, color="k", ls=":", lw=0.8)
        ax.set_title(f"$d={dim}$")
        ax.set_xlabel("fraction of budget")
    axes[0][0].set_ylabel("mean rank (1 = best)")
    axes[0][-1].legend(frameon=False, fontsize=7)
    save(fig, out, "fig_sequential_anytime")

    # one-shot check inside the sequential runs: best after the initial design
    init = rank_blocks(df[df.method.isin(["dsd+bo", "lhs+bo", "sobol+bo", "random+bo"])], block, "method", "at_init")
    num.add("InitRankLhs", init[init.method == "lhs+bo"]["rank"].mean())
    num.add("InitRankDsd", init[init.method == "dsd+bo"]["rank"].mean())

    # by problem
    byp = df.groupby(["problem", "method"])["rank"].mean().unstack()
    keep = [m for m in ("random", "tpe", "lhs+bo", "dsd+bo", "dsd+zoom") if m in byp]
    t = byp[keep].copy()
    t.columns = [label(c) for c in t.columns]
    t.index = [str(i).capitalize() for i in t.index]
    t.index.name = "Problem"
    latex_table(t, out / "tab_sequential_problem.tex",
                caption=(f"Synthetic problems: mean rank by problem over dimensions, regimes and instances (all "
                         f"{df.method.nunique()} methods ranked, a subset shown; 1 is best). The best method shown for "
                         "each problem is in bold."),
                tag="sequential-problem", bold_row_min=True, size="footnotesize")
    secs = df.groupby("method")["seconds"].mean()
    secs.to_csv(out / "sequential_seconds.csv")
    num.add("SecondsBO", secs.get("dsd+bo", np.nan), "{:.1f}")
    num.add("SecondsTPE", secs.get("tpe", np.nan), "{:.2f}")
    per_eval = (df.seconds / df.budget).groupby(df.method).mean()
    bo = [m for m in per_eval.index if m.endswith("+bo")]
    num.add("MsPerEvalBO", 1000 * per_eval[bo].mean(), "{:.0f}")
    num.add("MsPerEvalBOMax", 1000 * (df[df.method.isin(bo)].seconds / df[df.method.isin(bo)].budget).groupby(
        df.dim).mean().max(), "{:.0f}")
    num.add("MsPerEvalTPE", 1000 * per_eval.get("tpe", np.nan), "{:.1f}")
    return table


# ------------------------------------------------------------------ study 3


def analyze_hpo(path: Path, out: Path, num: Numbers):
    df = load_rows(path).drop_duplicates("task_id")
    df["budget"] = df["budget"].astype(int)
    df = _final(df)
    block = ["dataset", "instance"]
    complete = df.groupby(block)["method"].transform("nunique") == df.method.nunique()
    df = df[complete]
    df = rank_blocks(df, block, "method", "best_cv")
    num.add("HpoRuns", len(df))
    num.add("HpoBudget", int(df.budget.iloc[0]))
    num.add("HpoInit", int(df.n_init.iloc[0]))
    num.add("HpoInstances", int(df.instance.nunique()))

    order = df.groupby("method")["rank"].mean().sort_values().index
    rows = {}
    for m in order:
        g = df[df.method == m]
        r = {"mean rank": g["rank"].mean()}
        for ds in sorted(df.dataset.unique()):
            gg = g[g.dataset == ds]
            r[f"{PROBLEM_LABELS.get(ds, ds)} CV"] = 100 * gg.best_cv.mean()
            r[f"{PROBLEM_LABELS.get(ds, ds)} test"] = 100 * gg.test_error.mean()
        rows[label(m)] = r
    t = pd.DataFrame(rows).T
    t.index.name = "Method"
    wide = df.pivot_table(index=block, columns="method", values="best_cv")
    fr = stats.friedmanchisquare(*[wide[c].values for c in wide.columns])
    best = order[0]
    p_adj = wilcoxon_vs(df, block, "method", "best_cv", best)
    t.insert(1, "Holm p", ["--" if m == best else fmt_p(p_adj[m]) for m in order])
    t.to_csv(out / "hpo_table.csv")
    datasets = sorted(df.dataset.unique())
    latex_table(
        t, out / "tab_hpo.tex",
        caption=(
            f"MLP tuning ({df.budget.iloc[0]} evaluations, {df.instance.nunique()} splits per dataset): mean rank of the "
            "best cross-validated error over all datasets and splits (1 is best), Holm-adjusted $p$-value of a "
            "Wilcoxon signed-rank test against the best-ranked method, and per dataset the mean cross-validated (CV) "
            "and held-out test error in percent of the configuration each method selects. Friedman test on CV error: "
            f"$\\chi^2={fr.statistic:.1f}$, $p={fr.pvalue:.2g}$."
        ),
        tag="hpo", fmt="{:.2f}", bold_min_cols=[c for c in t.columns if c != "Holm p"],
        groups=[("", 2)] + [(PROBLEM_LABELS.get(ds, ds), 2) for ds in datasets],
        headers=["rank", "Holm $p$"] + ["CV", "test"] * len(datasets),
    )
    num.add("HpoBest", label(best))
    num.add("HpoFriedmanP", fr.pvalue, "{:.2g}")
    for m in order:
        key = KEYS[m]
        num.add("HpoRank" + key, df[df.method == m]["rank"].mean())
        if m != best:
            num.add("HpoP" + key, fmt_p(p_adj[m]))
            num.add("HpoPRel" + key, rel_p(p_adj[m]))

    # one-shot (ARCH) versus continuing
    init_rows = []
    for m, name in [("dsd+bo", "DSD"), ("lhs+bo", "LHS")]:
        g = df[df.method == m]
        if g.empty:
            continue
        init_rows.append(
            {"Initial design": name, "CV after design": 100 * g.best_cv_init.mean(),
             "CV at end": 100 * g.best_cv.mean(), "test after design": 100 * g.test_error_init.mean(),
             "test at end": 100 * g.test_error.mean()}
        )
    ti = pd.DataFrame(init_rows).set_index("Initial design")
    # after the initial design only: paired win rate of the DSD
    w = df.pivot_table(index=block, columns="method", values="best_cv_init")
    if "dsd+bo" in w and "lhs+bo" in w:
        a, b = w["dsd+bo"], w["lhs+bo"]
        num.add("HpoInitWinDsdVsLhs", 100 * ((a < b).mean() + 0.5 * (a == b).mean()), "{:.0f}")
        num.add("HpoInitPDsdVsLhs", rel_p(stats.wilcoxon(a, b, zero_method="zsplit").pvalue))
    # share of initial-design runs that failed or did not learn (CV error above 50%)
    for m, key in (("dsd+bo", "Dsd"), ("lhs+bo", "Lhs")):
        g = df[df.method == m]
        if len(g):
            v = np.concatenate([np.asarray(x[:n], float) for x, n in zip(g["values"], g["n_init"])])
            num.add("HpoInitBad" + key, 100 * np.mean(np.isnan(v) | (v > 0.5)), "{:.0f}")
            num.add("HpoInitMedian" + key, 100 * np.nanmedian(v), "{:.1f}")
            num.add("HpoInitFailed" + key, int(np.isnan(v).sum()))
    w = df.pivot_table(index=block, columns="method", values="best_cv")
    if "dsd+bo" in w and "tpe" in w:
        a, b = w["dsd+bo"], w["tpe"]
        num.add("HpoWinDsdBoVsTpe", 100 * ((a < b).mean() + 0.5 * (a == b).mean()), "{:.0f}")
    if "lhs+bo" in w and "tpe" in w:
        a, b = w["lhs+bo"], w["tpe"]
        num.add("HpoWinLhsBoVsTpe", 100 * ((a < b).mean() + 0.5 * (a == b).mean()), "{:.0f}")
    ti.to_csv(out / "hpo_oneshot.csv")
    latex_table(
        ti, out / "tab_hpo_oneshot.tex",
        caption=(f"MLP tuning: error (\\%) of the best configuration after the {df.n_init.iloc[0]}-run initial design "
                 f"(the one-shot ARCH procedure) and after all {df.budget.iloc[0]} evaluations with BO, averaged over "
                 "datasets and splits."),
        tag="hpo-oneshot", bold_min_cols=list(ti.columns),
    )
    for name, key in [("DSD", "Dsd"), ("LHS", "Lhs")]:
        if name in ti.index:
            num.add("HpoOneShotCv" + key, ti.loc[name, "CV after design"])
            num.add("HpoEndCv" + key, ti.loc[name, "CV at end"])
            num.add("HpoOneShotTest" + key, ti.loc[name, "test after design"])
            num.add("HpoEndTest" + key, ti.loc[name, "test at end"])

    # anytime mean rank, pooled over datasets and splits (per dataset, ten blocks are too few)
    budget = int(df.budget.iloc[0])
    fracs = np.arange(2, budget + 1, 2) / budget
    curve = _rank_curve(df, block, fracs)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for m in order:
        c = curve[curve.method == m]
        ax.plot(c.frac * budget, c["rank"], label=label(m), lw=1.6, **STYLES.get(m, {}))
    ax.axvline(df.n_init.iloc[0], color="k", ls=":", lw=0.8)
    ax.set_xlabel("evaluations")
    ax.set_ylabel("mean rank (1 = best)")
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, out, "fig_hpo_anytime")
    secs = df.groupby("method")["seconds"].mean()
    secs.to_csv(out / "hpo_seconds.csv")
    num.add("HpoSecondsRandom", secs.get("random", np.nan), "{:.0f}")
    num.add("HpoSecondsMin", secs.min(), "{:.0f}")
    num.add("HpoSecondsMax", secs.max(), "{:.0f}")
    return t


# ------------------------------------------------------------------ main


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("output"))
    p.add_argument("--suffix", default="")
    p.add_argument("--manuscript", type=Path, default=None, help="also copy tables and figures to DIR/generated")
    p.add_argument("--studies", nargs="+", default=None, help="only these studies (default: all with results)")
    a = p.parse_args()
    studies = {
        "oneshot": (analyze_oneshot, "One"), "sequential": (analyze_sequential, "Seq"), "hpo": (analyze_hpo, ""),
        "screening": (partial(analyze_screening, latex_table=latex_table), "Scr"),
        "vllm": (partial(analyze_vllm, latex_table=latex_table, save=save, rel_p=rel_p), "Vllm"),
        "vllm_emulated": (
            partial(analyze_vllm_emulated, latex_table=latex_table, save=save, rel_p=rel_p, holm=holm), "Vllm"),
    }
    if unknown := set(a.studies or ()) - set(studies):
        p.error(f"unknown studies {sorted(unknown)}; choose from {list(studies)}")
    all_numbers = []
    for study, (fn, prefix) in studies.items():
        if a.studies and study not in a.studies:
            continue
        res = a.out / f"{study}{a.suffix}" / "results.jsonl"
        if not res.exists():
            print(f"skip {study}: no {res}")
            continue
        out = res.parent / "analysis"
        out.mkdir(exist_ok=True)
        num = Numbers(prefix)
        fn(res, out, num)
        num.write(out / "numbers.tex")
        all_numbers.append(out / "numbers.tex")
        print(f"{study}: wrote {out}")
        if a.manuscript:
            dest = a.manuscript / "generated"
            dest.mkdir(parents=True, exist_ok=True)
            for f in out.iterdir():
                if f.suffix in (".tex", ".pdf"):
                    shutil.copy(f, dest / (f.name if f.name != "numbers.tex" else f"numbers_{study}.tex"))
    if a.manuscript and all_numbers:
        print(f"copied to {a.manuscript / 'generated'}")


if __name__ == "__main__":
    main()
