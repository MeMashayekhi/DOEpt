#%%
import pandas as pd
from pyDOE2 import pbdesign, fullfact, gsd
import definitive_screening_design as dsd
from pathlib import Path
import os
import random
import numpy as np

REPO_PATH = Path(os.path.abspath('..'))
DESIGN_DIR = REPO_PATH / Path("designs")
SHUFFLE = True
RANDOM_DESIGN_LENGTH = 64

# Name of hyperparameters on the design table

HYPERPARAMETER_DIC = {"hidden_layers":[1,10], "batch_size":[32,256],
                      "learning_rate":[0.0001, 0.6],"dropout_rate":[0, 0.5],
                      "neurons":[50,200], "activation_first":['relu', 'tanh'],
                       "activation":['relu', 'tanh'], "optimizer":["Adam", 'SGD']
}

# HYPERPARAMETER_DIC = {"hidden_layers":[1,10], "batch_size":[32,256],
#                       "activation":['relu', 'tanh'], "optimizer":["Adam", 'SGD'],
#                       "learning_rate":[0.0001, 0.6],"dropout_rate":[0, 0.5],
#                       "neurons":[50,200], "activation_first":['relu', 'tanh']            
# }
META_FACTOR_DIC = {"case_study":['balance_scale','banknote_authentication', 'blood_transformation',
                                 'climate', 'contraceptive_method_choice', 'electricity_grid_stability',
                                 'letter_recognition', 'magic_gamma_telescope', 'parkinsons_telemonitoring',
                                 'red_wine_quality', 'seeds', 'spambase', 'wall_following_robot',
                                 'white_wine_quality', 'wholesale_customers'
                   ], 
                   "experimental_design":["plackett_burman", "definitive_screening",
                                          "fractional_factorial_v",
                                          "random", "full_factorial"
                   ],
                   "sampling_method":["constant", "refreshing"]
}

def sort_dic(dic: dict):
    """Sorts the dictionary and puts the keys with string values
       at the beginning of the dictionary.

    Args:
        dic (dict): _description_
    """
    def sort_key(key):
        value = dic[key]
        if isinstance(value, str):
            return (1, value)
        else:
            return (0, str(value))

    sorted_keys = sorted(dic.keys(), key=sort_key)

    sorted_dict = {key: dic[key] for key in sorted_keys}
    # Sort the int and float variables in an ascending order
    for key in sorted_dict :
        if isinstance(sorted_dict[key][1], (float, int)):
            sorted_dict[key].sort()

    return sorted_dict

def get_levels(search_space: dict)-> list:
    """Get the number of levels each hyperparameter has

    Args:
        search_space (dict): _description_

    Returns:
        list: _description_
    """
    levels = list()
    for key in search_space.keys():
        levels.append(len(list(search_space[key])))
    return levels

def assign_hyp_to_design(design:pd.DataFrame, hyp: dict):
    # replae design points with hyperparameter levels
    for col in design.columns:
            # get unique values of the column
            unique_values = design[col].unique()
            
            # replace unique values with different values
            for i in range(len(unique_values)):
                design[col] = design[col].replace({unique_values[i]: hyp[col][i]})
    return design

def save_design_as_csv(design_df:pd.DataFrame, path: str, rewrite: bool=False):
    """Save the design dataframe in the path.
       If the file already exists, gives the option to skip
       If the pathe is invalid, raises the error

    Args:
        design_df (pd.DataFrame): _description_
        path (str): Where the CSV file is saved
        rewrite (bool, optional): _description_. Defaults to False.

    Raises:
        Exception: The provided path is invalid.
    """
    if os.path.exists(path):
        if rewrite:
            design_df.to_csv(path, index=False)
        else:
            print('CSV file already exists, if you want a new version set rewrite=True')
    else:
        try:
            design_df.to_csv(path, index=False)
        except:
            print(f"The following path is invalid: {path}")
sorted_hyp = sort_dic(HYPERPARAMETER_DIC)

csv_name = 'ffv_design.csv'
rewrite = False



#%%
# This function generates -1 and 1 which need to be converted to the 
# levels of hyperparamters
# We generate a full factorial design, then reduce it by 4 since resolution V
# requires 2 folds

# CSV fil name and path
ffv_design_path = DESIGN_DIR / Path(csv_name)

levels = get_levels(sorted_hyp)
ffv_design = gsd(levels = levels, reduction = 4) 
ffv_design_df = pd.DataFrame(ffv_design, columns=sorted_hyp.keys())



#%%
# replae design points with hyperparameter levels
ffv_design_df = assign_hyp_to_design(ffv_design_df, sorted_hyp)

# Shuffle the design 
if SHUFFLE:
    ffv_design_df = ffv_design_df.sample(frac=1)

# CSV fil name and path
ffv_design_path = DESIGN_DIR / Path(csv_name)

# Convert to CSV and save
save_design_as_csv(ffv_design_df, ffv_design_path)


#%%
#### Fractional Factorial Resolution V ####
# This function generates -1 and 1 which need to be converted to the 
# levels of hyperparamters
# We generate a full factorial design, then reduce it by 4 since resolution V
# requires 2 folds
ffv_design = gsd(levels = [2, 2, 2, 2, 2, 2, 2, 2], reduction = 4)  

# Convert the design to a list object
fractional_factorial_design = ffv_design.tolist()

# Convert -1 and 1 to hyperparameter levels
for i in range(len(fractional_factorial_design)):
    for j in range(len(HYPERPARAMETER_DIC.keys())):
        if fractional_factorial_design[i][j]==0:
            fractional_factorial_design[i][j]= HYPERPARAMETER_DIC[list(HYPERPARAMETER_DIC.keys())[j]][0]
        elif fractional_factorial_design[i][j]==1:
            if list(HYPERPARAMETER_DIC.keys())[j] =="hidden_layers" or \
                list(HYPERPARAMETER_DIC.keys())[j] =="batch_size" or \
                    list(HYPERPARAMETER_DIC.keys())[j] =="neurons" :
                fractional_factorial_design[i][j]= HYPERPARAMETER_DIC[list(HYPERPARAMETER_DIC.keys())[j]][1]-1
            else:
                fractional_factorial_design[i][j]= HYPERPARAMETER_DIC[list(HYPERPARAMETER_DIC.keys())[j]][1]

# converting the design from a list to a dataframe object 
#(dataframes are easily converted to csv)
fractional_factorial_design_df = pd.DataFrame(fractional_factorial_design)

# Shuffle the design 
if SHUFFLE:
    ractional_factorial_design_df = fractional_factorial_design_df.sample(frac=1)

# CSV fil name and path
fractional_factorial_design_path = DESIGN_DIR / Path(r'ffv_design.csv')

# Convert to CSV and save
if not os.path.exists(fractional_factorial_design_path):
    fractional_factorial_design_df.to_csv(fractional_factorial_design_path, header=list(HYPERPARAMETER_DIC.keys()), index=False)


#%%

