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


def assign_hyp_to_design(design:pd.DataFrame, hyp: dict)-> pd.DataFrame:
    # replae design points with hyperparameter levels
    for col in design.columns:
            # get unique values of the column
            unique_values = design[col].unique()
            
            # replace unique values with different values
            for i in range(len(unique_values)):
                design[col] = design[col].replace({unique_values[i]: hyp[col][i]})
    return design


def get_levels(search_space: dict)-> list:
    """Get the number of levels each hyperparameter has

    Args:
        search_space (dict): A dictionary with hyperparameter names as the keys.
                             If the hyperparamter is a float or integer, the key values should be [lower bound, upper bound].
                             If the hyperparameter is a string then the values should be [str1, str2, str3, ...]
    Returns:
        list: levels
    """
    levels = list()
    for key in search_space.keys():
        levels.append(len(list(search_space[key])))
    return levels


def random_value_generator(search_space: dict)-> list:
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


def generate_pb_design(
        search_space: dict, csv_name:str = "pb_design.csv",
        shuffle: bool= True, rewrite: bool= False
)-> pd.DataFrame:
    """Generates Plackett-Burman design
       Each hyperparameter must have exactly two levels.

    Args:
        search_space (dict): search_space (dict): A dictionary with hyperparameter names as the keys.
                             If the hyperparamter is a float or integer, the key values should be [lower bound, upper bound].
                             If the hyperparameter is a string then the values should be [str1, str2, str3, ...]
        csv_name (str, optional): _description_. Defaults to "pb_design.csv".
        shuffle (bool, optional): shuffle the design. Defaults to True.
        rewrite (bool, optional): rewrite the design if the CSV file already exists. Defaults to True.

    Returns:
        pd.DataFrame: design
    """
    sorted_hyp = sort_dic(search_space)
    pb_design = pbdesign(len(sorted_hyp.keys()))
    pb_design_df = pd.DataFrame(pb_design, columns=sorted_hyp.keys())

    # replae design points with hyperparameter levels
    pb_design_df = assign_hyp_to_design(pb_design_df, sorted_hyp)

    # Shuffle the design
    if shuffle: 
        pb_design_df = pb_design_df.sample(frac=1)

    # CSV fil name and path
    pb_design_path = DESIGN_DIR / Path(csv_name)

    # Convert to CSV and save
    save_design_as_csv(pb_design_df, pb_design_path, rewrite)
    return pb_design_df

    
def generate_ds_design(
        search_space: dict, csv_name:str = "ds_design.csv",
        shuffle: bool= True, rewrite: bool= True
)-> pd.DataFrame:
    """Generates definitve screening design
       Each numerical hyperparameter must have exactly two levels [lower bound, upper bound].
    Args:
        search_space (dict): search_space (dict): A dictionary with hyperparameter names as the keys.
                             If the hyperparamter is a float or integer, the key values should be [lower bound, upper bound].
                             If the hyperparameter is a string then the values should be [str1, str2, str3, ...]
        csv_name (str, optional): _description_. Defaults to "pb_design.csv".
        shuffle (bool, optional): shuffle the design. Defaults to True.
        rewrite (bool, optional): rewrite the design if the CSV file already exists. Defaults to True.

    Returns:
        pd.DataFrame: design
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
    dsd_path = DESIGN_DIR / Path(csv_name)

    # Convert to CSV and save
    save_design_as_csv(dsd_design, dsd_path, rewrite)
    return dsd_design


def generate_ffv_design(
        search_space: dict, csv_name:str = "ffv_design.csv",
        design_reduction:int = 4, shuffle: bool= True,
        rewrite: bool= True
)-> pd.DataFrame:
    """Generates fractional factorial resolution V
       To find the design_reduction see: https://online.stat.psu.edu/stat503/book/export/html/672

    Args:
        search_space (dict): search_space (dict): A dictionary with hyperparameter names as the keys.
                             If the hyperparamter is a float or integer, the key values should be [lower bound, upper bound].
                             If the hyperparameter is a string then the values should be [str1, str2, str3, ...]
        csv_name (str, optional): _description_. Defaults to "pb_design.csv".
        design_reduction (int, optional): _description_. Defaults to 4.
        shuffle (bool, optional): shuffle the design. Defaults to True.
        rewrite (bool, optional): rewrite the design if the CSV file already exists. Defaults to True.

    Returns:
        pd.DataFrame: design
    """
    # This function generates -1 and 1 which need to be converted to the 
    # levels of hyperparamters
    # We generate a full factorial design, then reduce it by 4 since resolution V
    # requires 2 folds

    sorted_hyp = sort_dic(search_space)

    levels = get_levels(sorted_hyp)
    ffv_design = gsd(levels = levels, reduction = design_reduction) 
    ffv_design_df = pd.DataFrame(ffv_design, columns=sorted_hyp.keys())

    # replae design points with hyperparameter levels
    ffv_design_df = assign_hyp_to_design(ffv_design_df, sorted_hyp)

    # Shuffle the design 
    if SHUFFLE:
        ffv_design_df = ffv_design_df.sample(frac=1)

    # CSV fil name and path
    ffv_design_path = DESIGN_DIR / Path(csv_name)

    # Convert to CSV and save
    save_design_as_csv(ffv_design_df, ffv_design_path, rewrite)
    return ffv_design_df


def generate_random_design(
        search_space: dict, num_runs:int, csv_name:str = "random_design.csv",
        shuffle: bool= True, rewrite: bool= False
)-> pd.DataFrame:
    """Generates Plackett-Burman design
       Each hyperparameter must have exactly two levels.

    Args:
        search_space (dict): search_space (dict): A dictionary with hyperparameter names as the keys.
                             If the hyperparamter is a float or integer, the key values should be [lower bound, upper bound].
                             If the hyperparameter is a string then the values should be [str1, str2, str3, ...]
        csv_name (str, optional): _description_. Defaults to "pb_design.csv".
        shuffle (bool, optional): shuffle the design. Defaults to True.
        rewrite (bool, optional): rewrite the design if the CSV file already exists. Defaults to True.

    Returns:
        pd.DataFrame: design
    """
    sorted_hyp = sort_dic(search_space)

    # The number of runs in the random design
    random_design_length = num_runs

    # Generate an empty list for the design
    random_design = []  

    # Generate the design
    for i in range(random_design_length):
        random_design.append(random_value_generator(sorted_hyp))

    # converting the design from a list to a dataframe object 
    #(dataframes are easily converted to csv)
    random_design_df = pd.DataFrame(random_design)

    # Shuffle the design 
    if shuffle:
        random_design_df = random_design_df.sample(frac=1)

    # CSV fil name and path
    random_design_path = DESIGN_DIR / Path(csv_name)

    # Convert to CSV and save
    save_design_as_csv(random_design_df, random_design_path, rewrite)

    return random_design_df


def generate_full_factorial_design(
        search_space: dict, num_runs:int, csv_name:str = "ff_design.csv",
        shuffle: bool= True, rewrite: bool= False
)-> pd.DataFrame:
    """Generates Plackett-Burman design
       Each hyperparameter must have exactly two levels.

    Args:
        search_space (dict): search_space (dict): A dictionary with hyperparameter names as the keys.
                             If the hyperparamter is a float or integer, the key values should be [lower bound, upper bound].
                             If the hyperparameter is a string then the values should be [str1, str2, str3, ...]
        csv_name (str, optional): _description_. Defaults to "pb_design.csv".
        shuffle (bool, optional): shuffle the design. Defaults to True.
        rewrite (bool, optional): rewrite the design if the CSV file already exists. Defaults to True.

    Returns:
        pd.DataFrame: design
    """
    sorted_hyp = sort_dic(search_space)
    levels = get_levels(sorted_hyp)

    # Generate design
    ff_design = fullfact(levels)
    ff_design_df = pd.DataFrame(ff_design, columns=sorted_hyp.keys())

    # Assign hyperparameters to levels
    ff_design_df = assign_hyp_to_design(ff_design_df, sorted_hyp)

    # Shuffle the design 
    if shuffle:
        ff_design_df = ff_design_df.sample(frac=1)

    # CSV fil name and path
    ff_design_df_path = DESIGN_DIR / Path(csv_name)

    # Convert to CSV and save
    save_design_as_csv(ff_design_df, ff_design_df_path, rewrite)

    return ff_design_df

#%%
# if __name__ == "__main__":
REPO_PATH = Path(os.path.abspath('.'))
DESIGN_DIR = REPO_PATH / Path("designs")
SHUFFLE = True
RANDOM_DESIGN_LENGTH = 64
REWRITE = False # Whether or not rewrite the existing design CSV file
REDUCTION = 4  # reduction in general subset design to control the reslution and number of runs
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

