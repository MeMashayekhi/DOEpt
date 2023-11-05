"""
This script generated the designs and saves them in CSV format
"""
from pathlib import Path
import os
import random
import numpy as np
import pandas as pd
import definitive_screening_design as dsd
from pyDOE2 import pbdesign, fullfact, gsd


def get_design_dir() -> Path:
    """returns the directory path to the designs folder
       It creates the folder if it does bot exist

    Returns:
        Path: _description_
    """
    repo_path = Path(__file__).resolve().parents[1]
    design_dir = repo_path / Path("designs")
    if not os.path.exists(design_dir):
        os.makedirs(design_dir)
    return design_dir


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
    for key in sorted_dict:
        if isinstance(sorted_dict[key][1], (float, int)):
            sorted_dict[key].sort()

    return sorted_dict


def assign_hyp_to_design(design: pd.DataFrame, hyp: dict) -> pd.DataFrame:
    """replae design points with hyperparameter levels

    Args:
        design (pd.DataFrame): _description_
        hyp (dict): _description_

    Returns:
        pd.DataFrame: _description_
    """
    for col in design.columns:
        # get unique values of the column and sort them
        design_points = sorted(design[col].unique().tolist())
        hyp_levels = sorted(hyp[col])

        if isinstance(hyp_levels[-1], (str, bool)):
            # replace unique values with different values
            if len(hyp_levels) != len(design_points):
                print("inequal lengths for {hyp_levels} and {design_points}")
                break
            for idx, _ in enumerate(design_points):
                design[col] = design[col].replace(
                    {design_points[idx]: hyp_levels[idx]}
                    )

        elif isinstance(hyp_levels[-1], int):
            # replace unique values with different values
            # Multiply the integers by 10000,
            # so the values don't mix with indices
            hyp_levels = [x * 1000 for x in hyp_levels]
            if len(hyp_levels) != len(design_points):
                hyp_levels = np.linspace(
                    hyp_levels[0], hyp_levels[-1], len(design_points), dtype=int
                )
            for idx, _ in enumerate(design_points):
                design[col] = design[col].replace(
                    {design_points[idx]: hyp_levels[idx]}
                    )
            design[col] = design[col].apply(lambda x: x / 1000)
            design[col] = design[col].astype(int)

        elif isinstance(hyp_levels[-1], float):
            # replace unique values with different values
            if len(hyp_levels) != len(design_points):
                min_val = hyp_levels[0]
                max_val = hyp_levels[-1]
                n = len(design_points)
                hyp_levels = [
                    min_val + (max_val - min_val) * i / (n - 1) for i in range(n)
                ]
            # Add a constant, so the values are not mixed with the indices
            hyp_levels = [x + 10 for x in hyp_levels]
            for idx, _ in enumerate(design_points):
                design[col] = design[col].replace(
                    {design_points[idx]: hyp_levels[idx]}
                    )
            design[col] = design[col].subtract(10)
    return design


def get_levels(search_space: dict) -> list:
    """Get the number of levels each hyperparameter has

    Args:
        search_space (dict):
            A dictionary with hyperparameter names as the keys.
            If the hyperparamter is a float or integer,
            the key values should be [lower bound, upper bound].
            If the hyperparameter is a string
            then the values should be [str1, str2, str3, ...]
    Returns:
        list: levels
    """
    levels = list()
    for _, val in search_space.items():
        levels.append(len(val))
    return levels


def random_value_generator(search_space: dict) -> list:
    """Generates one random value for each hyperparameter

    Args:
        search_space (dict): 
            A dictionary with hyperparameter names as the keys.
            If the hyperparamter is a float or integer,
            the key values should be [lower bound, upper bound].
            If the hyperparameter is a string then the
            values should be [str1, str2, str3, ...]

    Returns:
        (list): generated random values for each hyperparameter
    """
    design_list = list()
    for _, key in enumerate(search_space):
        if isinstance(search_space[key][-1], int):
            design_list.append(
                int(
                    random.randrange(search_space[key][0], search_space[key][-1] + 1)
                )
            )
        elif isinstance(search_space[key][-1], float):
            design_list.append(
                float(
                    random.uniform(search_space[key][0], search_space[key][-1])
                )
            )
        elif isinstance(search_space[key][-1], str):
            design_list.append(
                str(random.choice(search_space[key]))
            )
    return design_list


def save_design_as_csv(
        design_df: pd.DataFrame, path: str, rewrite: bool = True
):
    """Save the design dataframe in the path.
       If the file already exists, gives the option to skip
       If the pathe is invalid, raises the error

    Args:
        design_df (pd.DataFrame): _description_
        path (str): Where the CSV file is saved
        rewrite (bool, optional): _description_. Defaults to True.

    Raises:
        Exception: The provided path is invalid.
    """
    if os.path.exists(path):
        if rewrite:
            design_df.to_csv(path, index=False)
            print(f"design is rewritten in {path}")
        else:
            print(
                f'{path} file already exists, you can set rewrite=True'
            )
    else:
        design_df.to_csv(path, index=False)
        print(f"design is saved in {path}")


def generate_plackett_burman_design(
        search_space: dict, csv_name: str = "plackett_burman.csv",
        shuffle: bool = False, rewrite: bool = True
) -> pd.DataFrame:
    """Generates Plackett-Burman design
       Each hyperparameter must have exactly two levels.

    Args:
        search_space (dict):
        search_space (dict): A dictionary with
        hyperparameter names as the keys.
        If the hyperparamter is a float or integer,
        the key values should be [lower bound, upper bound].
        If the hyperparameter is a string then
        the values should be [str1, str2, str3, ...].
        csv_name (str, optional): _description_. Defaults to "pb_design.csv".
        shuffle (bool, optional): shuffle the design. Defaults to True.
        rewrite (bool, optional): rewrite the design if the CSV
        file already exists. Defaults to True.

    Returns:
        pd.DataFrame: design
    """
    hyp = search_space.copy()
    deigsn_dir = get_design_dir()
    sorted_hyp = sort_dic(hyp)
    pb_design = pbdesign(len(sorted_hyp.keys()))
    pb_design_df = pd.DataFrame(pb_design, columns=sorted_hyp.keys())

    # replae design points with hyperparameter levels
    pb_design_df = assign_hyp_to_design(pb_design_df, sorted_hyp)

    # Set indices to keep track of runs after shuffling
    pb_design_df.index.name = 'index'
    pb_design_df = pb_design_df.reset_index()
    pb_design_df = pb_design_df.rename(columns={'index': 'run'})

    # Shuffle the design
    if shuffle: 
        pb_design_df = pb_design_df.sample(frac=1)

    # CSV fil name and path
    pb_design_path = deigsn_dir / Path(csv_name)

    # Convert to CSV and save
    save_design_as_csv(pb_design_df, pb_design_path, rewrite)
    return pb_design_df


def generate_definitive_screening_design(
        search_space: dict, csv_name: str = "definitive_screening.csv",
        shuffle: bool = False, rewrite: bool = True
) -> pd.DataFrame:
    """Generates definitve screening design
       Each numerical hyperparameter must have exactly two levels [lower bound, upper bound].
    Args:
        search_space (dict):
        search_space (dict): A dictionary with
        hyperparameter names as the keys.
        If the hyperparamter is a float or integer,
        the key values should be [lower bound, upper bound].
        If the hyperparameter is a string
        then the values should be [str1, str2, str3, ...].
        csv_name (str, optional): _description_. Defaults to "pb_design.csv".
        shuffle (bool, optional): shuffle the design. Defaults to True.
        rewrite (bool, optional): rewrite the design
        if the CSV file already exists. Defaults to True.

    Returns:
        pd.DataFrame: design
    """   
    hyp = search_space.copy()
    deigsn_dir = get_design_dir()
    sorted_hyp = sort_dic(hyp)

    n_numerical = 0
    n_categorical = 0

    # Find the number of categorical and numerical factors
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
    dsd_design = pd.concat(
        [string_cols, dsd_design.drop(string_cols.columns, axis=1)], axis=1
    )
    # replace categorical levels with integers
    for str_col in string_cols:
        dsd_design[str_col] = pd.factorize(dsd_design[str_col])[0]

    # Rename the columns
    new_columns = {
        col: list(
            sorted_hyp.keys())[i] for i, col in enumerate(dsd_design.columns
        )
    }
    dsd_design .rename(columns=new_columns, inplace=True)

    # replae design points with hyperparameter levels
    dsd_design = assign_hyp_to_design(dsd_design, sorted_hyp)

    # Set indices to keep track of runs after shuffling
    dsd_design.index.name = 'index'
    dsd_design = dsd_design.reset_index()
    dsd_design = dsd_design.rename(columns={'index': 'run'})

    # Shuffle the design 
    if shuffle:
        dsd_design = dsd_design.sample(frac=1)

    # CSV fil name and path
    dsd_path = deigsn_dir / Path(csv_name)

    # Convert to CSV and save
    save_design_as_csv(dsd_design, dsd_path, rewrite)
    return dsd_design


def generate_fractional_factorial_design(
        search_space: dict, csv_name: str = "fractional_factorial_v.csv",
        design_reduction: int = 4, shuffle: bool = False,
        rewrite: bool = True
) -> pd.DataFrame:
    """Generates fractional factorial resolution V
       To find the design_reduction see: https://online.stat.psu.edu/stat503/book/export/html/672

    Args:
        search_space (dict): search_space (dict): A dictionary
        with hyperparameter names as the keys.
        If the hyperparamter is a float or integer,
        the key values should be [lower bound, upper bound].
        If the hyperparameter is a string then
        the values should be [str1, str2, str3, ...].
        csv_name (str, optional): _description_. Defaults to "pb_design.csv".
        design_reduction (int, optional): _description_. Defaults to 4.
        shuffle (bool, optional): shuffle the design. Defaults to True.
        rewrite (bool, optional): rewrite the design
        if the CSV file already exists. Defaults to True.

    Returns:
        pd.DataFrame: design
    """
    # This function generates -1 and 1 which need to be converted to the
    # levels of hyperparamters
    # We generate a full factorial design,
    # then reduce it by 4 since resolution V
    # requires 2 folds

    hyp = search_space.copy()
    deigsn_dir = get_design_dir()
    sorted_hyp = sort_dic(hyp)

    levels = get_levels(sorted_hyp)
    ffv_design = gsd(levels=levels, reduction=design_reduction) 
    ffv_design_df = pd.DataFrame(ffv_design, columns=sorted_hyp.keys())

    # replae design points with hyperparameter levels
    ffv_design_df = assign_hyp_to_design(ffv_design_df, sorted_hyp)

    # Set indices to keep track of runs after shuffling
    ffv_design_df.index.name = 'index'
    ffv_design_df = ffv_design_df.reset_index()
    ffv_design_df = ffv_design_df.rename(columns={'index': 'run'})

    # Shuffle the design
    if shuffle:
        ffv_design_df = ffv_design_df.sample(frac=1)

    # CSV fil name and path
    ffv_design_path = deigsn_dir / Path(csv_name)

    # Convert to CSV and save
    save_design_as_csv(ffv_design_df, ffv_design_path, rewrite)
    return ffv_design_df


def generate_random_design(
        search_space: dict, num_runs: int, csv_name: str = "random_design.csv",
        shuffle: bool = False, rewrite: bool = True
) -> pd.DataFrame:
    """Generates Plackett-Burman design
       Each hyperparameter must have exactly two levels.

    Args:
        search_space (dict): search_space (dict): A dictionary
        with hyperparameter names as the keys.
        If the hyperparamter is a float or integer,
        the key values should be [lower bound, upper bound].
        If the hyperparameter is a string then
        the values should be [str1, str2, str3, ...].
        csv_name (str, optional): _description_. Defaults to "pb_design.csv".
        shuffle (bool, optional): shuffle the design. Defaults to True.
        rewrite (bool, optional): rewrite the design
        if the CSV file already exists. Defaults to True.

    Returns:
        pd.DataFrame: design
    """
    hyp = search_space.copy()
    deigsn_dir = get_design_dir()
    sorted_hyp = sort_dic(hyp)

    # The number of runs in the random design
    random_design_length = num_runs

    # Generate an empty list for the design
    random_design = []

    # Generate the design
    for i in range(random_design_length):
        random_design.append(random_value_generator(sorted_hyp))

    # converting the design from a list to a dataframe object
    # (dataframes are easily converted to csv)
    random_design_df = pd.DataFrame(random_design, columns=sorted_hyp.keys())

    # Set indices to keep track of runs after shuffling
    random_design_df.index.name = 'index'
    random_design_df = random_design_df.reset_index()
    random_design_df = random_design_df.rename(columns={'index': 'run'})

    # Shuffle the design 
    if shuffle:
        random_design_df = random_design_df.sample(frac=1)

    # CSV fil name and path
    random_design_path = deigsn_dir / Path(csv_name)

    # Convert to CSV and save
    save_design_as_csv(random_design_df, random_design_path, rewrite)

    return random_design_df


def generate_full_factorial_design(
        search_space: dict, csv_name: str = "full_factorial.csv",
        shuffle: bool = False, rewrite: bool = True
) -> pd.DataFrame:
    """Generates Plackett-Burman design
       Each hyperparameter must have exactly two levels.

    Args:
        search_space (dict): search_space (dict): A dictionary
        with hyperparameter names as the keys.
        If the hyperparamter is a float or integer,
        the key values should be [lower bound, upper bound].
        If the hyperparameter is a string then
        the values should be [str1, str2, str3, ...].
        csv_name (str, optional): _description_. Defaults to "pb_design.csv".
        shuffle (bool, optional): shuffle the design. Defaults to True.
        rewrite (bool, optional): rewrite the design
        if the CSV file already exists. Defaults to True.

    Returns:
        pd.DataFrame: design
    """
    hyp = search_space.copy()
    deigsn_dir = get_design_dir()
    sorted_hyp = sort_dic(hyp)
    levels = get_levels(sorted_hyp)

    # Generate design
    ff_design = fullfact(levels)
    ff_design_df = pd.DataFrame(ff_design, columns=sorted_hyp.keys())

    # Assign hyperparameters to levels
    ff_design_df = assign_hyp_to_design(ff_design_df, sorted_hyp)

    # Set indices to keep track of runs after shuffling
    ff_design_df.index.name = 'index'
    ff_design_df = ff_design_df.reset_index()
    ff_design_df = ff_design_df.rename(columns={'index': 'run'})

    # Shuffle the design
    if shuffle:
        ff_design_df = ff_design_df.sample(frac=1)

    # CSV fil name and path
    ff_design_df_path = deigsn_dir / Path(csv_name)

    # Convert to CSV and save
    save_design_as_csv(ff_design_df, ff_design_df_path, rewrite)

    return ff_design_df


if __name__ == "__main__":
    RANDOM_DESIGN_LENGTH = 64   # The number of tuns in the random design
    REDUCTION = 4  # reduction in general subset design to control
    # the reslution and number of runs
    SHUFFLE = True  # shuffle the designs to captur noise
    # Name of hyperparameters and their levels
    HYPERPARAMETER_DIC = {
        "hidden_layers": [2, 10], "batch_size": [32, 256],
        "learning_rate": [0.0001, 0.6], "dropout_rate": [0, 0.5],
        "neurons": [50, 200], "activation_first": ['relu', 'tanh'],
        "activation": ['relu', 'tanh'], "optimizer": ["Adam", 'SGD']
    }

    META_FACTOR_DIC = {
        "case_study": [
            'balance_scale', 'banknote_authentication', 'blood_transformation',
            'climate', 'contraceptive_method_choice',
            'electricity_grid_stability_regression',
            'letter_recognition', 'magic_gamma_telescope',
            'parkinsons_telemonitoring',
            'red_wine_quality', 'seeds', 'spambase', 'wall_following_robot',
            'white_wine_quality', 'wholesale_customers'
        ],
        "experimental_design": [
            "plackett_burman", "definitive_screening",
            "fractional_factorial_v",
            "random_design", "full_factorial"
        ],
        "random_sampling": [True, False]
    }

    # Generate the designs
    generate_plackett_burman_design(
        shuffle=SHUFFLE,
        search_space=HYPERPARAMETER_DIC
    )

    generate_definitive_screening_design(
        shuffle=SHUFFLE,
        search_space=HYPERPARAMETER_DIC
    )

    generate_fractional_factorial_design(
        shuffle=SHUFFLE,
        search_space=HYPERPARAMETER_DIC,
        design_reduction=REDUCTION
    )

    generate_random_design(
        shuffle=SHUFFLE,
        search_space=HYPERPARAMETER_DIC,
        num_runs=RANDOM_DESIGN_LENGTH
    )

    generate_full_factorial_design(
        shuffle=SHUFFLE,
        search_space=HYPERPARAMETER_DIC
    )

    generate_full_factorial_design(
        shuffle=SHUFFLE,
        search_space=META_FACTOR_DIC,
        csv_name="meta_experiment.csv"
    )
