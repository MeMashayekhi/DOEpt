"""Tables and figure of the LoRA study: output/lora/analysis/.

* ``progress.csv``: mean rank and median excess of the best validation loss after 5, 10, 20
  and 30 training runs;
* ``final.csv``: test error of the selected configuration, failed first runs and GPU hours;
* ``contrasts.csv``: the planned paired comparisons (Wilcoxon, Holm-corrected per budget).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runner import load_rows  # noqa: E402

LABELS = {"random": "Random", "tpe": "TPE", "lhs+bo": "LHS+BO", "lhs-s+bo": "LHS(0.6)+BO", "tpe+def": "default, TPE",
          "lhs+def+bo": "default, LHS+BO", "lhs-d+bo": "default, LHS(0.6 to default)+BO"}
#: chosen before the study was run: (what is tested, method, compared with)
CONTRASTS = [("shrink to the middle", "lhs-s+bo", "lhs+bo"), ("shrink to the default", "lhs-d+bo", "lhs+def+bo"),
             ("against TPE", "lhs-s+bo", "tpe"), ("against TPE with the default", "lhs-d+bo", "tpe+def")]


def holm(p):
    order, out, top = np.argsort(p), np.empty(len(p)), 0.0
    for i, j in enumerate(order):
        top = max(top, min(1.0, (len(p) - i) * p[j]))
        out[j] = top
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("output/lora"))
    a = ap.parse_args()
    df = load_rows(a.out / "results.jsonl").drop_duplicates("task_id")
    methods = [m for m in LABELS if m in set(df.method)]
    n = df.groupby(["task", "instance"]).method.nunique()
    df = df.set_index(["task", "instance"]).loc[n[n == len(methods)].index].reset_index()  # complete blocks only
    if df.empty:
        sys.exit("no task and instance has results for every method yet")
    out = a.out / "analysis"
    out.mkdir(exist_ok=True)
    budget, n0 = int(df.budget.max()), int(df.n_init.max())
    nll = np.array([[np.inf if v is None else v for v in r] for r in df.val_nll], float)
    curve = pd.DataFrame(np.minimum.accumulate(nll, axis=1), columns=range(1, budget + 1))
    curve[["task", "instance", "method"]] = df[["task", "instance", "method"]].to_numpy()
    wide = {t: curve.pivot(index=["task", "instance"], columns="method", values=t)[methods] for t in range(1, budget + 1)}
    best = wide[budget].min(axis=1)
    ranks = pd.DataFrame({t: w.rank(axis=1).mean() for t, w in wide.items()})
    marks = [t for t in (5, 10, 20, 30) if t <= budget] or [budget]
    if budget not in marks:
        marks.append(budget)

    progress = pd.DataFrame({(s, t): v for t in marks for s, v in (
        ("mean rank", ranks[t]), ("median excess loss", wide[t].sub(best, axis=0).median()))})
    progress.sort_index(axis=1, level=0, sort_remaining=True).rename(index=LABELS).round(3).to_csv(out / "progress.csv")

    pick = np.argmin(nll, axis=1)
    df["test"] = [100 * r[i] for r, i in zip(df.test_error, pick)]
    df["bad"] = [100 * np.mean([v is None or e >= c for v, e in zip(vs[:n0], es[:n0])])
                 for vs, es, c in zip(df.val_nll, df.val_error, df.chance_error)]
    df["hours"] = [sum(s) / 3600 for s in df.seconds]
    final = df.groupby("method")[["test", "bad", "hours"]].mean().loc[methods]
    final.columns = ["test error of the choice (%)", f"useless among first {n0} runs (%)", "GPU hours per tuning run"]
    final.rename(index=LABELS).round(2).to_csv(out / "final.csv")

    rows = []
    for t in marks:
        part = []
        for what, m, ref in CONTRASTS:
            if m not in methods or ref not in methods:
                continue
            x, y = wide[t][m].to_numpy(), wide[t][ref].to_numpy()
            d = np.where(x == y, 0.0, x - y)
            p = stats.wilcoxon(d, zero_method="zsplit").pvalue if len(d) > 1 else np.nan
            part.append(dict(runs=t, question=what, method=LABELS[m], reference=LABELS[ref], blocks=len(d),
                             wins_pct=100 * float(np.mean(d < 0) + 0.5 * np.mean(d == 0)), p=p))
        if part and np.isfinite(part[0]["p"]):
            for r, q in zip(part, holm(np.array([r["p"] for r in part]))):
                r["p_holm"] = q
        rows += part
    pd.DataFrame(rows).round(4).to_csv(out / "contrasts.csv", index=False)

    colors = {"random": "#7f7f7f", "tpe": "#3a9d5d", "lhs+bo": "#1b6ca8", "lhs-s+bo": "#c44e52",
              "tpe+def": "#3a9d5d", "lhs+def+bo": "#1b6ca8", "lhs-d+bo": "#c44e52"}
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for m in methods:
        ax.plot(ranks.columns, ranks.loc[m], color=colors[m], lw=1.6, label=LABELS[m],
                ls="--" if m in ("tpe+def", "lhs+def+bo", "lhs-d+bo") else "-")
    ax.axvline(n0, color="k", ls=":", lw=0.8)
    ax.set(xlabel="training runs", ylabel="mean rank (1 is best)")
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_lora_ranks.{ext}", bbox_inches="tight", dpi=200)
    print(f"{len(wide[budget])} complete blocks; wrote {out}")
    print((out / "final.csv").read_text())


if __name__ == "__main__":
    main()
