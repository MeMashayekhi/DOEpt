#%%
# This script generated the designs and saves them in CSV format
# 
import pandas as pd
from pyDOE2 import pbdesign, fullfact, gsd
import definitive_screening_design as dsd
from pathlib import Path
import os
import random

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


def assign_hyp_to_design(design:pd.DataFrame, hyp: dict):
    # replae design points with hyperparameter levels
    for col in design.columns:
            # get unique values of the column
            unique_values = design[col].unique()
            
            # replace unique values with different values
            for i in range(len(unique_values)):
                design[col] = design[col].replace({unique_values[i]: hyp[col][i]})
    return design



def random_value_generator(search_space: dict):
    """Generates one random value for each hyperparameter

    Args:
        search_space (dict): A dictionary with hyperparameter names as the keys.
                             If the hyperparamter is a float or integer, the key values should be [lower bound, upper bound].
                             If the hyperparameter is a string then the values should be [str1, str2, str3, ...]

    Returns:
        (list): generated random values for each hyperparameter
    """
    design_list = list()
    for _, key in enumerate(search_space):
        if isinstance(search_space[key][-1], int):
                design_list.append(int(random.randrange(search_space[key][0],search_space[key][-1])))
        elif isinstance(search_space[key][-1], float):
                design_list.append(float(random.uniform(search_space[key][0],search_space[key][-1])))
        elif isinstance(search_space[key][-1], str):
                design_list.append(str(random.choice(search_space[key])))
    return design_list


def generate_pb_design(search_space: dict, shuffle: bool= True):
    """Generates Plackett-Burman design
       Each hyperparameter must have exactly two levels.

    Args:
        search_space (dict): A dictionary with hyperparameter names as the keys.
                             If the hyperparamter is a float or integer, the key values should be [lower bound, upper bound].
                             If the hyperparameter is a string then the values should be [str1, str2, str3, ...]
        shuffle (bool, optional): Shuffles the design. Defaults to True.
    """
    pb_design = pbdesign(len(search_space.keys()))
    pb_design_df = pd.DataFrame(pb_design, columns=search_space.keys())

    # replae design points with hyperparameter levels
    pb_design_df = assign_hyp_to_design(pb_design_df, search_space)

    # Shuffle the design
    if shuffle: 
        pb_design_df = pb_design_df.sample(frac=1)

    # CSV fil name and path
    plackett_burman_design_path = DESIGN_DIR / Path(r'pb_design.csv')

    # Convert to CSV and save
    if not os.path.exists(plackett_burman_design_path):
        pb_design_df.to_csv(plackett_burman_design_path, header=list(search_space.keys()), index=False)

    
def generate_ds_design(search_space: dict, shuffle: bool= True):
    """Generates definitve screening design

    Args:
        search_space (dict): A dictionary with hyperparameter names as the keys.
                             If the hyperparamter is a float or integer, the key values should be [lower bound, upper bound].
                             If the hyperparameter is a string then the values should be [str1, str2, str3, ...]
        shuffle (bool, optional): Shuffles the design. Defaults to True.
    """   
    
    sorted_hyp = sort_dic(search_space)

    n_numerical = 0
    n_categorical = 0

    for _, key in enumerate(sorted_hyp):
        if isinstance(sorted_hyp[key][-1], str):
            n_categorical += 1
        else:
            n_numerical += 1

    # Generate the definitive screening design
    dsd_design = dsd.generate(n_numerical, n_categorical)

    # select columns with only string values
    string_cols = dsd_design.select_dtypes(include=['object'])

    # move string columns to beginning of dataframe
    dsd_design = pd.concat([string_cols, dsd_design.drop(string_cols.columns, axis=1)], axis=1)        

    # Rename the columns
    new_columns = {col: list(sorted_hyp.keys())[i] for i, col in enumerate(dsd_design.columns)}
    dsd_design .rename(columns=new_columns, inplace=True)

    # Add center points to the hyperparameter dictionary
    for key in sorted_hyp:
        if isinstance(sorted_hyp[key][1], (float)):
            sorted_hyp[key].append(sum(sorted_hyp[key])/len(sorted_hyp[key]))
            sorted_hyp[key].sort()
        if isinstance(sorted_hyp[key][1], (int)):
            sorted_hyp[key].append(int(sum(sorted_hyp[key])/len(sorted_hyp[key])))
            sorted_hyp[key].sort()

    # Replace the design points with indices
    dsd_design = dsd_design.replace([-1, 0, 1], [0, 1, 2])

    # Replace the design categorical points with indices
    cat_cols = dsd_design.select_dtypes(include=['object']).columns.tolist()
    for col in cat_cols:
        dsd_design[col], _ = pd.factorize(dsd_design[col])

    # replae design points with hyperparameter levels
    dsd_design = assign_hyp_to_design(dsd_design, sorted_hyp)

    # Shuffle the design 
    if shuffle:
        dsd_design = dsd_design.sample(frac=1)

    # CSV fil name and path
    dsd_path = DESIGN_DIR / Path(r'ds_design.csv')

    # Convert to CSV and save
    if not os.path.exists(dsd_path):
        dsd_design.to_csv(dsd_path, header=list(search_space.keys()), index=False)



#%%
# if __name__ == "__main__":
REPO_PATH = Path(os.path.abspath('.'))
DESIGN_DIR = REPO_PATH / Path("designs")
SHUFFLE = True
RANDOM_DESIGN_LENGTH = 64

# Name of hyperparameters on the design table

HYPERPARAMETER_DIC = {"hidden_layers":[1,10], "batch_size":[32,256],
                      "learning_rate":[0.0001, 0.6],"dropout_rate":[0, 0.5],
                      "neurons":[50,200], "activation_first":['relu', 'tanh'],
                       "activation":['relu', 'tanh'], "optimizer":["Adam", 'SGD']
}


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

sorted_hyp = sort_dic(HYPERPARAMETER_DIC)
  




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


                                                        #### Random Design ####

# The number of runs in the random design
random_design_length = RANDOM_DESIGN_LENGTH 

# Generate an empty list for the design
random_design = []  

# Generate the design
for i in range(random_design_length):
    random_design.append(random_design_generator(HYPERPARAMETER_DIC["hidden_layers"], HYPERPARAMETER_DIC["batch_size"],
                                                HYPERPARAMETER_DIC["learning_rate"], HYPERPARAMETER_DIC["dropout_rate"], 
                                                HYPERPARAMETER_DIC["neurons"], HYPERPARAMETER_DIC["activation_first"],
                                                HYPERPARAMETER_DIC["activation"], HYPERPARAMETER_DIC["optimizer"]))

# converting the design from a list to a dataframe object 
#(dataframes are easily converted to csv)
random_design_df = pd.DataFrame(random_design)

# Shuffle the design 
if SHUFFLE:
    random_design_df = random_design_df.sample(frac=1)

# CSV fil name and path
random_design_path = DESIGN_DIR / Path(r'random_design.csv')

# Convert to CSV and save
if not os.path.exists(random_design_path):
    random_design_df.to_csv(random_design_path, header=list(HYPERPARAMETER_DIC.keys()), index=False)


                                                #### Full Factorial Design #### 
# This function generates -1 and 1 which need to be converted to the 
# levels of hyperparamters
ff_design = fullfact([2, 2, 2, 2, 2, 2, 2, 2])

# Convert the design to a list object
full_factorial_design = ff_design.tolist()

# Convert -1 and 1 to hyperparameter levels
for i in range(len(full_factorial_design)):
    for j in range(len(HYPERPARAMETER_DIC.keys())):
        if full_factorial_design[i][j]==0:
            full_factorial_design[i][j]= HYPERPARAMETER_DIC[list(HYPERPARAMETER_DIC.keys())[j]][0]
        elif full_factorial_design[i][j]==1:
            if list(HYPERPARAMETER_DIC.keys())[j] =="hidden_layers" or \
                list(HYPERPARAMETER_DIC.keys())[j] =="batch_size" or \
                    list(HYPERPARAMETER_DIC.keys())[j] =="neurons" :
                full_factorial_design[i][j]= HYPERPARAMETER_DIC[list(HYPERPARAMETER_DIC.keys())[j]][1]-1
            else:
                full_factorial_design[i][j]= HYPERPARAMETER_DIC[list(HYPERPARAMETER_DIC.keys())[j]][1]

# converting the design from a list to a dataframe object 
#(dataframes are easily converted to csv)
full_factorial_design_df = pd.DataFrame(full_factorial_design)  

# Shuffle the design
if SHUFFLE: 
    full_factorial_design_df = full_factorial_design_df.sample(frac=1)

# CSV fil name and path
full_factorial_design_path = DESIGN_DIR / Path(r'ff_design.csv')

# Convert to CSV and save
if not os.path.exists(full_factorial_design_path):
    full_factorial_design_df.to_csv(full_factorial_design_path , header=list(HYPERPARAMETER_DIC.keys()), index=False)



                                                    #### Meta-Experiment ####
# This function generates -1 and 1 which need to be converted to the 
# levels of hyperparamters
me_design = fullfact([15, 4, 2])

# Convert the design to a list object
meta_experiment_runs = me_design.tolist()

# Convert -1 and 1 to hyperparameter levels
meta_experiment_design =[]

for run in meta_experiment_runs:
    meta_experiment_design.append([META_FACTOR_DIC["case_study"][int(run[0])], 
                                META_FACTOR_DIC["experimental_design"][int(run[1])],
                                META_FACTOR_DIC["sampling_method"][int(run[2])]])


# converting the design from a list to a dataframe object 
#(dataframes are easily converted to csv)
meta_experiment_design_df = pd.DataFrame(meta_experiment_design)

# Shuffle the design
if SHUFFLE:
    meta_experiment_design_df = meta_experiment_design_df.sample(frac=1)

# CSV fil name and path
meta_experiment_design_path = DESIGN_DIR / Path(r'me_design.csv')

# Convert to CSV and save
if not os.path.exists(meta_experiment_design_path):
    meta_experiment_design_df.to_csv(meta_experiment_design_path, header=list(META_FACTOR_DIC.keys()), index=False)

