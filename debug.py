#%%
# Importing Necessary packages
import numpy as np
import pandas as pd
import os
from numpy import mean
import time
from numpy import std
from numpy import arange
from sklearn.model_selection import train_test_split



#%%
# Import functions
from utilities import get_dataset_info
from utilities import prepare_dataset
from utilities import get_constant_training_sample
from utilities import get_constant_training_sample
from utilities import define_DL_model
from utilities import crossvalidatioçn_for_DL_model
from utilities import optimize_hyperparameters

#%%
# datasets


hyperparamters_dic = {"hidden_layers":[1,11], "batch_size":[32,257],
                      "learning_rate":[0.0001, 0.6],"dropout_rate":[0, 0.5],
                      "neurons":[50,201], "activation_first":['relu', 'tanh'],
                       "activation":['relu', 'tanh'], "optimizer":["Adam", 'SGD']}

random_state = 7
random_state_test_split = 3
n_folds = 3
test_size = 0.3
n_features = 100
epochs = 10

# List of hyperparameters
n_features = 100
activation_first = 'relu'
neurons = 50
hidden_layers = 1
activation = 'relu'
dropout_rate=0
optimizer = 'Adam'
learning_rate=0.0447
batch_size=64
epochs=10

case_study = "balance_scale"

#%%
dataset_file_path, dataset_column_names, datset_header, \
            dataset_index_col, skiprows, decimal, sep, target_column_name, \
            input_dimension, output_dimension, drop_column, redundant_columns, \
            do_onehot_encoding, is_regression = get_dataset_info(case_study)
    



#%%
df = pd.read_csv(dataset_file_path,
                       header = datset_header, names=dataset_column_names,
                       index_col=dataset_index_col, decimal = decimal,
                       skiprows=skiprows, sep=sep)
  
df.head()

#%%
# Drop redundant columns
if drop_column:
    for i in redundant_columns:
      df.drop(i, inplace=True, axis=1)
df.head()

#%%
# Covert categorical classes t integer values
# print(is_regression)
# print(target_column_name)

# if not is_regression:
#     print("if working")
#     i = 0
#     class_to_int = {}
#     for name, group in df.groupby(target_column_name):
#         class_to_int[name] = i
#         i +=1
#     print(class_to_int)
#     df[target_column_name].replace(class_to_int, inplace=True)

i = 0
class_to_int = {}
for name, group in df.groupby(target_column_name):
    class_to_int[name] = i
    i +=1
print(class_to_int)
print(df[target_column_name])

#%%
df.replace({target_column_name[0]:class_to_int}, inplace=True)


df.head()

#%%
  predictors = list(set(list(df.columns))-set(target_column_name))
  df[predictors]=(df[predictors] - df[predictors].min())/(df[predictors].max()- df[predictors].min())
  X = df[predictors].values
  y = df[target_column_name].values

  # Perform onehot encoding for better classification
  if do_onehot_encoding:
    print(y)
    y = to_categorical(y)







#%%
# Clarify the features and the response for the dataset problem
X, y = prepare_dataset(dataset_file_path, dataset_column_names, datset_header,
            dataset_index_col, skiprows, decimal, sep, target_column_name,
            drop_column, is_regression, redundant_columns,
            do_onehot_encoding)
# %%
