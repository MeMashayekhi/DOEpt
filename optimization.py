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


hyperparamters_dic = {"hidden_layers":[1,11], "batch_size":[32,257],
                      "learning_rate":[0.0001, 0.6],"dropout_rate":[0, 0.5],
                      "neurons":[50,201], "activation_first":['relu', 'tanh'],
                       "activation":['relu', 'tanh'], "optimizer":["Adam", 'SGD']}


#%%
hyp_runs = pd.read_csv(pb_design_path)
hyp_names = list(hyp_runs.columns.values)
hyp_runs.head(12)



#%%
# This part converts categorical values of 
# hyperparameters to integers, so they can be used in 
# the regression model.
# {relu, tanh} --> {0, 1} 
# {Adam, SGD} --> {0, 1}

for categorical in ["activation_first", "activation", "optimizer"]:
    i=0
    str_to_int = {}
    for name, group in hyp_runs.groupby(categorical):
        str_to_int[name] = i
        i +=1
    hyp_runs[categorical].replace(str_to_int, inplace=True)

hyp_runs.head(12)


#%%
# Normalizing the independent variables.
coded_hyp = (hyp_runs - hyp_runs.min())/(hyp_runs.max()- hyp_runs.min())
coded_hyp.head(12)


#%%
# Gathering observed values for the response.
path = 'results/meta_runs/meta_run_1_plackett_burman_balance_scale_constant.csv'
problem_df = pd.read_csv(path, index_col = [0])
response = problem_df["mean_loss"]
response



# %%
def optimize_hyperparameters(hyp_runs, response, hyperparamters_dic):
    """ Estimates the regression coefficients 

    Args:
        hyperparameters (dataframe): independent varaibales' values
        response (dataframe): dependent variable values
        hyperparamters_dic (dic): A dictionary of hyperparameters
                                  with their upper and lower bounds.
    Returns:
        stasmodels object: It can be uesd to get statistics of the estimated model
    """
    #add constant to predictor variables
    hyp_runs = sm.add_constant(hyp_runs)

    #fit linear regression model
    regr = sm.OLS(response, hyp_runs).fit()
    
    const = regr.params["const"] 
    hidden_layers = regr.params["hidden_layers"] 
    batch_size = regr.params["batch_size"] 
    learning_rate = regr.params["learning_rate"] 
    dropout_rate = regr.params["dropout_rate"]
    neurons = regr.params["neurons"] 
    activation_first = regr.params["activation_first"] 
    activation = regr.params["activation"]  
    optimizer = regr.params["optimizer"]

    def predict_regression_response(hyperparameters):
        """ Reurn the 

        Args:
            hyperparameters (tuple): solver [Adam, SGD]


        Returns:
        _type_: _description_
        """
        # hyperparameters = hidden_layers, batch_size, learning_rate, dropout_rate, \
        #               neurons, activation_first, activation, optimizer

        return np.sum([const, hidden_layers*hyperparameters[0],
                  batch_size*hyperparameters[1], learning_rate*hyperparameters[2],
                  dropout_rate*hyperparameters[3], neurons*hyperparameters[4],
                  activation_first*hyperparameters[5], activation*hyperparameters[6], 
                  optimizer*hyperparameters[7]]) 
    
    hyperparameters_0 = (0,0,0,0,0,0,0,0)

    bounds =((0,1), (0,1), (0,1), (0,1), (0,1), (0,1), (0,1), (0,1))

    results = minimize(predict_regression_response, hyperparameters_0, bounds=bounds)
    
    # print(results)
    
    if results.x[0]==0:
        opt_hidden_layers = hyperparamters_dic["hidden_layers"][0]
    else:
        opt_hidden_layers = int((hyperparamters_dic["hidden_layers"][1]-1)*results.x[0])

    if results.x[1]==0:
        opt_batch_size = hyperparamters_dic["batch_size"][0]
    else:
        opt_batch_size = int((hyperparamters_dic["batch_size"][1]-1)*results.x[1])

    opt_learning_rate = hyperparamters_dic["learning_rate"][1]*results.x[2]

    opt_dropout_rate = hyperparamters_dic["dropout_rate"][1]*results.x[3]

    if results.x[4]==0:
        opt_neurons = hyperparamters_dic["neurons"][0]
    else:
        opt_neurons = int((hyperparamters_dic["neurons"][1]-1)*results.x[4])

    if results.x[5] < 0.5:
        opt_activation_first = hyperparamters_dic["activation_first"][0]
    else:
        opt_activation_first = hyperparamters_dic["activation_first"][1]

    if results.x[6] < 0.5:
        opt_activation = hyperparamters_dic["activation"][0]
    else:
        opt_activation = hyperparamters_dic["activation"][1]

    if results.x[7] < 0.5:
        opt_optimizer = hyperparamters_dic["optimizer"][0]
    else:
        opt_optimizer = hyperparamters_dic["optimizer"][1]

    return opt_hidden_layers, opt_batch_size, opt_learning_rate, \
           opt_dropout_rate, opt_neurons, opt_activation_first, \
           opt_activation, opt_optimizer

#%%
results = optimize_hyperparameters(hyp_runs, response, hyperparamters_dic)


#%%
results.x[0]

#%%
hyperparamters_dic["hidden_layers"]

# %%
# Building Scikit-Learn model

# regr = linear_model.LinearRegression()
# regr.fit(hyperparameters, response)

# print("print intercept", regr.intercept_)

# print("coefficinets",regr.coef_)


#%%
# # Estimate the regression coefficients.
# def estimate_regression(hyp_runs, response):
#     """ Estimates the regression coefficients 

#     Args:
#         hyperparameters (dataframe): independent varaibales' values
#         response (dataframe): dependent variable values

#     Returns:
#         stasmodels object: It can be uesd to get statistics of the estimated model
#     """
#     #add constant to predictor variables
#     hyp_runs = sm.add_constant(hyp_runs)

#     #fit linear regression model
#     regr = sm.OLS(response, hyp_runs).fit()

#     #view model summary
#     print(regr.summary())

#     return regr

# #add constant to predictor variables
# hyp_runs = sm.add_constant(hyp_runs)

# #fit linear regression model
# regr = sm.OLS(response, hyp_runs).fit()

# #view model summary
# print(regr.summary())
# print(regr.params.keys())


# for j in range(len(regr.params.keys())):
#     # globals()[regr.params.keys()[j]] = regr.params[j]
#     globals()[regr.params.keys()[j]] = 0


# hyperparameters = hidden_layers, batch_size, learning_rate, dropout_rate, \
#                   neurons, activation_first, activation, optimizer
# print(hyperparameters)




# def predict_regression_response(hyperparameters):
#     """ Reurn the 

#     Args:
#         regr (stasmodels.OLS object): It can be uesd to get statistics of the estimated model
#         activation_first (str): activation function on the first layer.
#         neurons (int): Neurons on the hidden layers
#         activation (str): activation function on the hidden layers
#         hidden_layers (int32): The number of hidden layers
#         dropout_rate (float32): A fraction usually between zero and 0.5
#         learning_rate (float64): Initial learning rate
#         optimizer (str): solver [Adam, SGD]
#         batch_size (int32): The number of samples fed to the model before weights get 
#                           updated.

#     Returns:
#         _type_: _description_
#     """
#     hyperparameters = hidden_layers, batch_size, learning_rate, dropout_rate, \
#                       neurons, activation_first, activation, optimizer

#     return np.sum([regr.params["const"], regr.params["hidden_layers"]*hidden_layers,
#                   regr.params["batch_size"]*batch_size, regr.params["learning_rate"]*learning_rate,
#                   regr.params["dropout_rate"]*dropout_rate, regr.params["neurons"]*neurons,
#                   regr.params["activation_first"]*activation_first,
#                   regr.params["activation"]*activation, regr.params["optimizer"]*optimizer])        

# print(predict_regression_response(regr, 0, 0, 0, 0, 0, 0, 0, 0))
