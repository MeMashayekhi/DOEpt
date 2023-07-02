#%%
# UTF-8 code
# Importing Necessary packages
import json
import os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def get_dataset_json(f_path: Path) -> json:
    """Get the json fie containing the dataset specifications

    Args:
        f_path (Path): path to the json file for the datasets
        dataset_name (str): _description_

    Returns:
        json: dataset specifications
    """
    with open(f_path, "r") as f:
        datasets = json.load(f)
    return datasets



def load_dataset(dataset_specs: json):
    """Loads the dataset 

    Args:
        dataset (json): _description_

    Returns:
        pd.DataFrame: _description_
    """
    df = pd.read_csv(
        dataset_specs["dataset_file_path"],
        header=dataset_specs["datset_header"], names=dataset_specs["dataset_column_names"],
        index_col=dataset_specs["dataset_index_col"], decimal=dataset_specs["decimal"],
        skiprows=dataset_specs["skiprows"], sep=dataset_specs["sep"]
    )

    if dataset_specs["drop_column"]:
        for i in dataset_specs["redundant_columns"]:
            df.drop(i, inplace=True, axis=1)

    if not dataset_specs["is_regression"]:
        for col in dataset_specs["target_column_name"]:
            df[col] = pd.factorize(df[col])[0]
    feat_cols = list(set(list(df.columns))-set(data_specs["target_column_name"]))
    return df, feat_cols


def standardize_features(df: pd.DataFrame, pred_col: list) -> pd.DataFrame:
    """Standardizes the features

    Args:
        df (pd.DataFrame): _description_
        pred_col (list): list of feature columns in the datafarme.

    Returns:
        pd.DataFrame: _description_
    """
    std_scaler = StandardScaler()
    df_scaled = std_scaler.fit_transform(df[pred_col].to_numpy())
    df_scaled = pd.DataFrame(df_scaled, columns=pred_col)
    return df_scaled


def get_split_idx(
    df: pd.DataFrame, training_frac: float,
    is_refereshing: bool = True, random_state=None
):
    """Get the indices in the training and test sets

    Args:
        df (pd.DataFrame): _description_
        training_frac (float): _description_
        is_refereshing (bool, optional): Use refreshing, otherwise
        select the first partition of the dataset. Defaults to True.
        random_state (_type_, optional): _description_. Defaults to None.

    Returns:
        _type_: _description_
    """
    if is_refereshing:
        train_idx = df.sample(
            frac=training_frac, random_state=random_state
        ).index
    else:
        train_idx = pd.RangeIndex(
            start=0,
            stop=int(df.shape[0]*training_frac)
        )
    test_idx = df.drop(train_idx).index
    return train_idx.tolist(), test_idx.tolist()


def save_datasets(
        datasets: json, trial_dir: Path,
        experiment_name: str, f_name: str = "datasets.json"
):
    """Save the datasets

    Args:
        datasets (json): _description_
        trial_path (Path): path to the trail directory
        f_name (str): _description_
    """
    if not os.path.exists(trial_dir):
        os.makedirs(trial_dir)
    datasets_fpath = trial_dir / Path(experiment_name + f_name)
    with open(datasets_fpath, "w") as f:
        json.dump(datasets, f)


trial_name = Path("trial_0")
repo_dir = Path(os.getcwd()).parents[0]
results_dir = repo_dir / Path("results")
datasets_path = repo_dir / Path("development/datasets/datasets.json")
trial_dir = results_dir / trial_name
train_size = 0.7

dataset_name = "balance_scale"
experiment_name = "meta_exp_1"

#%%
# Load specs for the datasets
datasets = get_dataset_json(f_path=datasets_path)
data_specs = datasets[dataset_name]

# Get the features and target variable
dataset_df, predictors = load_dataset(data_specs)
standardized_feat = standardize_features(dataset_df, predictors)

# Split the dataset
train_idx, test_idx = get_split_idx(standardized_feat, train_size)
data_specs["training_idx"], data_specs["test_idx"] = train_idx, test_idx
datasets[dataset_name] = data_specs
save_datasets(datasets, trial_dir, experiment_name)


#%%
X_ = standardized_feat.values
y = dataset_df[data_specs["target_column_name"]].values

# %%
