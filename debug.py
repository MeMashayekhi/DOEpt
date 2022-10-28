#combining meta_run results
import os
import pandas as pd
runs = os.listdir("./results/opt_metrics")

all_csv_runs = []

for run in (runs):
    all_csv_runs.append(pd.read_csv(os.path.join("./results/opt_metrics", run)))

csv_merged = pd.concat(all_csv_runs, ignore_index=True)
df = csv_merged[["meta_run","meta_factors", "opt_model_loss", "opt_model_metric"]]

df[['case_study','experimental_design', "sampling_method"]] = df['meta_factors'].str.split(', ', expand=True)
df.to_csv("./results/meta_runs" + 'meta_run_full.csv', index=False)

