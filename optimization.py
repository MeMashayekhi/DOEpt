#%%
import numpy as np
import pandas as pd
import os
from numpy import mean
import time
from numpy import std
from numpy import arange
from sklearn import linear_model
import statsmodels.api as sm
from scipy.optimize import minimize
from scipy.optimize import minimize_scalar

#%%
# paths to load the experimental designs
ffv_design_path = "designs/fractional_factorial_design.csv" # Fractional factorial resolution V design
ff_design_path = "designs/full_factorial_design.csv"        # Full factorial design
pb_design_path = "designs/plackett_burman_design.csv"       # Placett-Burman design
random_design_path = "designs/random_design.csv"            # Random design
meta_experiment_path = "designs/meta_experiment_design.csv" # The meta-experiment which is a full factorial design



#%%
hyperparameters = pd.read_csv(pb_design_path)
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
# Building Scikit-Learn model

# regr = linear_model.LinearRegression()
# regr.fit(hyperparameters, response)

# print("print intercept", regr.intercept_)

# print("coefficinets",regr.coef_)


#%%
def estimate_regression(hyperparameters, response):
    """ Estimates the regression coefficients 

    Args:
        hyperparameters (dataframe): independent varaibales' values
        response (dataframe): dependent variable values

    Returns:
        stasmodels object: It can be uesd to get statistics of the estimated model
    """
    #add constant to predictor variables
    hyperparameters = sm.add_constant(hyperparameters)

    #fit linear regression model
    regr = sm.OLS(response, hyperparameters).fit()

    #view model summary
    print(regr.summary())

    return regr

#add constant to predictor variables
hyperparameters = sm.add_constant(hyperparameters)

#fit linear regression model
regr = sm.OLS(response, hyperparameters).fit()

#view model summary
print(regr.summary())


# %%
for j in range(len(regr.params.keys())):
    # globals()[regr.params.keys()[j]] = regr.params[j]
    globals()[regr.params.keys()[j]] = 0


# print(const)

# %%
def predict_regression_response(regr, hidden_layers, batch_size, learning_rate, dropout_rate,
                            neurons, activation_first, activation, optimizer):
    """ Reurn the 

    Args:
        regr (stasmodels.OLS object): It can be uesd to get statistics of the estimated model
        activation_first (str): activation function on the first layer.
        neurons (int): Neurons on the hidden layers
        activation (str): activation function on the hidden layers
        hidden_layers (int32): The number of hidden layers
        dropout_rate (float32): A fraction usually between zero and 0.5
        learning_rate (float64): Initial learning rate
        optimizer (str): solver [Adam, SGD]
        batch_size (int32): The number of samples fed to the model before weights get 
                          updated.

    Returns:
        _type_: _description_
    """s
    return np.sum([regr.params["const"], regr.params["hidden_layers"]*hidden_layers,
                  regr.params["batch_size"]*batch_size, regr.params["learning_rate"]*learning_rate,
                  regr.params["dropout_rate"]*dropout_rate, regr.params["neurons"]*neurons,
                  regr.params["activation_first"]*activation_first,
                  regr.params["activation"]*activation, regr.params["optimizer"]*optimizer])        

predict_regression_response(regr, 0, 0, 0, 0, 0, 0, 0, 0)
# %%
result = minimize_scalar(predict_regression_response(regr, hidden_layers, batch_size, learning_rate, dropout_rate,
                            neurons, activation_first, activation, optimizer))

#%%