#%%
# UTF-8 code
# Importing Necessary packages
import json
import os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from keras.utils import to_categorical


def get_dataset_json(f_path: Path) -> json:
    """Get the json fie containing the dataset specifications

    Args:
        f_path (Path): path to the json file for the datasets

    Returns:
        json: dataset specifications
    """
    with open(f_path, "r") as f:
        datasets = json.load(f)
    return datasets


def load_dataset(data_specs: json):
    """Loads the dataset 

    Args:
        dataset (json): _description_

    Returns:
        pd.DataFrame: _description_
    """
    dataframe = pd.read_csv(
        data_specs["dataset_file_path"],
        header=data_specs["datset_header"],
        names=data_specs["dataset_column_names"],
        index_col=data_specs["dataset_index_col"],
        decimal=data_specs["decimal"],
        skiprows=data_specs["skiprows"], sep=data_specs["sep"]
    )

    if data_specs["drop_column"]:
        for i in data_specs["redundant_columns"]:
            dataframe.drop(i, inplace=True, axis=1)

    if not data_specs["is_regression"]:
        for col in data_specs["target_column_name"]:
            dataframe[col] = pd.factorize(dataframe[col])[0]
    feat_cols = list(set(list(dataframe.columns))-set(data_specs["target_column_name"]))
    return dataframe, feat_cols, data_specs["target_column_name"]


def standardize_features(d_f: pd.DataFrame, pred_col: list) -> pd.DataFrame:
    """Standardizes the features

    Args:
        d_f (pd.DataFrame): _description_
        pred_col (list): list of feature columns in the datafarme.

    Returns:
        pd.DataFrame: _description_
    """
    std_scaler = StandardScaler()
    df_scaled = std_scaler.fit_transform(d_f[pred_col].to_numpy())
    df_scaled = pd.DataFrame(df_scaled, columns=pred_col)
    return df_scaled


def get_split_idx(
    whole_data: pd.DataFrame, training_frac: float,
    is_refereshing: bool = True, random_state=None
):
    """Get the indices in the training and test sets

    Args:
        whole_data (pd.DataFrame): _description_
        training_frac (float): _description_
        is_refereshing (bool, optional): Use refreshing, otherwise
        select the first partition of the dataset. Defaults to True.
        random_state (_type_, optional): _description_. Defaults to None.

    Returns:
        _type_: _description_
    """
    if is_refereshing:
        train_idx = whole_data.sample(
            frac=training_frac, random_state=random_state
        ).index
    else:
        train_idx = pd.RangeIndex(
            start=0,
            stop=int(whole_data.shape[0]*training_frac)
        )
    test_idx = whole_data.drop(train_idx).index
    return train_idx.tolist(), test_idx.tolist()


def save_datasets(
        datasets: json, trial_folder: Path,
        exp_name: str, f_name: str = "datasets.json"
):
    """Save the datasets

    Args:
        datasets (json): _description_
        trial_path (Path): path to the trail directory
        f_name (str): _description_
    """
    if not os.path.exists(trial_folder):
        os.makedirs(trial_folder)
    datasets_fpath = trial_folder / Path(exp_name + f_name)
    with open(datasets_fpath, "w") as f:
        json.dump(datasets, f)

def prep_dataset(
        datasets_loc: Path, dataset_prob: str,
        # trial_dir: Path, experiment_name: str,
        do_refereshing: bool, traininig_size: float = 0.7
    ):
    # Load specs for the datasets
    datasets = get_dataset_json(datasets_loc)
    data_specs = datasets[dataset_prob]
    
    # Get the features and target variable
    dataset_df, pred_col, target_col = load_dataset(data_specs)
    standardized_feat = standardize_features(dataset_df, pred_col)

    # Split the dataset
    if data_specs["training_idx"] is None:
        train_idx, test_idx = get_split_idx(
            standardized_feat, traininig_size,
            is_refereshing=do_refereshing
        )
        data_specs["training_idx"], data_specs["test_idx"] \
            = train_idx, test_idx
        # datasets[dataset_prob] = data_specs
        # save_datasets(datasets, trial_dir, experiment_name)

    # Split the data
    xtrain, xtest = standardized_feat.iloc[train_idx].values, \
        standardized_feat.iloc[test_idx].values
    ytrain, ytest = dataset_df[target_col].iloc[train_idx].values, \
        dataset_df[target_col].iloc[test_idx].values

    # Do one hot encoding for calssification
    if data_specs["do_onehot_encoding"]:
        ytrain = to_categorical(ytrain)
        ytest = to_categorical(ytest)
    return xtrain, xtest, ytrain, ytest, data_specs


trial_name = Path("trial_0")
repo_dir = Path(os.getcwd()).parents[0]
results_dir = repo_dir / Path("results")
datasets_path = repo_dir / Path("development/datasets/datasets.json")
trial_dir = results_dir / trial_name
train_size = 0.7

dataset_name = "balance_scale"
experiment_name = "meta_exp_1"

#%%
X_train, X_test, y_train, y_test, _ = prep_dataset(
        datasets_path, dataset_name, True
    )

# %%
