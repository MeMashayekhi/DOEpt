#%%
import numpy as np
import pandas as pd
import os
from numpy import mean
import time
from numpy import std
from numpy import arange
from sklearn import linear_model


#%%
# paths to load the experimental designs
ffv_design_path = "designs/fractional_factorial_design.csv" # Fractional factorial resolution V design
ff_design_path = "designs/full_factorial_design.csv"        # Full factorial design
pb_design_path = "designs/plackett_burman_design.csv"       # Placett-Burman design
random_design_path = "designs/random_design.csv"            # Random design
meta_experiment_path = "designs/meta_experiment_design.csv" # The meta-experiment which is a full factorial design



#%%
hyperparameters = pd.read_csv(ffv_design_path)
hyp_names = list(hyperparameters.columns.values)
hyperparameters.head(12)



#%%
for categorical in ["activation_first", "activation", "optimizer"]:
    i=0
    str_to_int = {}
    for name, group in hyperparameters.groupby(categorical):
        str_to_int[name] = i
        i +=1
    hyperparameters[categorical].replace(str_to_int, inplace=True)

hyperparameters.head(12)

#%%
hyperparameters = (hyperparameters - hyperparameters.min())/(hyperparameters.max()- hyperparameters.min())
hyperparameters.head(12)

#%%
path = 'results/meta_runs/meta_run_1_plackett_burman_balance_scale_constant.csv'
problem_df = pd.read_csv(path, index_col = [0])
response = problem_df["mean_loss"]
response

# %%
reg = LinearRegression().fit(hyperparameters, response)

#%%