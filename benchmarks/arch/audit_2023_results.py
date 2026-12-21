"""Checks whether the learning rate had any effect in the 2023 meta-experiment results.

The code of that time built optimizers with ``Adam(lr=...)`` and ``SGD(lr=...)``. Keras
2.11 and later drop the ``lr`` argument with a warning and train with the default rate,
while earlier versions (and the legacy optimizers some Macs fall back to) respect it. If
the validation runs ignored the rate, their accuracy is flat in the learning rate, and the
same configuration scores very differently in the arms that respected it.

Get the results out of git first, for example::

    mkdir -p /tmp/arch2023 && git archive 57e40ba results | tar -x -C /tmp/arch2023
    uv run --group bench python benchmarks/arch/audit_2023_results.py /tmp/arch2023/results/trial_3_20_epochs
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HYP = ["optimizer", "activation_first", "activation", "dropout_rate", "learning_rate", "hidden_layers",
       "batch_size", "neurons"]
BINS = [0, 0.001, 0.1, 0.4, 0.7]
BIN_LABELS = ["1e-4", "(0.001, 0.1]", "(0.1, 0.4]", "0.6"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("trial", type=Path, help="a trial folder with designs/, validation/ and hyp_opt/")
    a = p.parse_args()
    meta = pd.read_csv(a.trial / "designs" / "meta_experiment.csv").set_index("run")

    val, arms = [], []
    for run in meta.index:
        f = a.trial / "validation" / f"metarun_{run}.csv"
        if not f.exists():
            continue
        v = pd.read_csv(f)
        if "accuracy" not in v:
            continue  # regression dataset
        v["case_study"] = meta.loc[run, "case_study"]
        v["meta_run"] = run
        val.append(v)
        for arm_dir in sorted((a.trial / "hyp_opt").iterdir()):
            g = arm_dir / f"metarun_{run}.csv"
            if g.exists():
                d = pd.read_csv(g).iloc[:1].copy()
                d["arm"], d["meta_run"] = arm_dir.name, run
                arms.append(d)
    val, arms = pd.concat(val), pd.concat(arms)
    for frame in (val, arms):
        frame["lr"] = pd.cut(frame.learning_rate.astype(float), BINS, labels=BIN_LABELS)

    print("1. Validation accuracy by optimizer and learning rate (flat rows mean the rate was ignored)")
    print(val.pivot_table(index="lr", columns="optimizer", values="accuracy", aggfunc=["mean", "count"],
                          observed=True).round(3).to_string(), "\n")
    print("2. Holdout accuracy of each arm's chosen configuration, by optimizer and learning rate")
    print(arms.pivot_table(index=["arm", "lr"], columns="optimizer", values="opt_accuracy", aggfunc=["mean", "count"],
                           observed=True).round(3).to_string(), "\n")

    print("3. Identical configurations: validation accuracy against each arm's holdout accuracy")
    rows = []
    for _, d in arms.iterrows():
        q = val[val.meta_run == d.meta_run]
        for h in HYP:
            if h in ("optimizer", "activation_first", "activation"):
                q = q[q[h] == d[h]]
            else:
                q = q[np.isclose(q[h].astype(float), float(d[h]))]
        if len(q):
            rows.append(dict(arm=d.arm, optimizer=d.optimizer, high_lr=float(d.learning_rate) > 0.1,
                             validation=q.accuracy.iloc[0], holdout=d.opt_accuracy))
    same = pd.DataFrame(rows)
    print(same.groupby(["arm", "optimizer", "high_lr"])[["validation", "holdout"]].agg(["mean", "count"])
          .round(3).to_string())


if __name__ == "__main__":
    main()
