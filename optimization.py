#%%
import numpy as np
import pandas as pd
import os
from numpy import mean
import time
from numpy import std
from numpy import arange


#%%
# paths to load the experimental designs
ffv_design_path = "designs/fractional_factorial_design.csv" # Fractional factorial resolution V design
ff_design_path = "designs/full_factorial_design.csv"        # Full factorial design
pb_design_path = "designs/plackett_burman_design.csv"       # Placett-Burman design
random_design_path = "designs/random_design.csv"            # Random design
meta_experiment_path = "designs/meta_experiment_design.csv" # The meta-experiment which is a full factorial design



#%%
experimental_runs = pd.read_csv(ffv_design_path)
var_names = list(experimental_runs.columns.values)
experimental_runs.head()

#%%
for categorical in ["activation_first", "activation", "optimizer"]:
    i=0
    str_to_int = {}
    for name, group in experimental_runs.groupby(categorical):
        str_to_int[name] = i
        i +=1
    experimental_runs[categorical[0]].replace(str_to_int, inplace=True)

experimental_runs
#%%
path = 'results/meta_runs/meta_run_1_plackett_burman_balance_scale_constant.csv'
problem_df = pd.read_csv(path, index_col = [0])
problem_df.head()