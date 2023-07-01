#%%
# UTF-8 code
# Importing Necessary packages
import json
import pandas as pd
from pathlib import Path


def get_dataset_json(f_path: Path, dataset_name: str) -> json:
    """Get the json fie containing the dataset specifications

    Args:
        f_path (Path): path to the json file for the datasets
        dataset_name (str): _description_

    Returns:
        json: dataset specifications
    """
    with open(f_path, "r") as f:
        datasets = json.load(f)

    return datasets[dataset_name]


def load_dataset(datasetspecs: json) -> pd.DataFrame:
    """Loads the dataset 

    Args:
        dataset (json): _description_

    Returns:
        pd.DataFrame: _description_
    """
    df = pd.read_csv(
        datasetspecs["dataset_file_path"],
        header=datasetspecs["datset_header"], names=datasetspecs["dataset_column_names"],
        index_col=datasetspecs["dataset_index_col"], decimal=datasetspecs["decimal"],
        skiprows=datasetspecs["skiprows"], sep=datasetspecs["sep"]
    )

    if datasetspecs["drop_column"]:
        for i in datasetspecs["redundant_columns"]:
            df.drop(i, inplace=True, axis=1)

    if not datasetspecs["is_regression"]:
        for col in datasetspecs["target_column_name"]:
            df[col] = pd.factorize(df[col])[0]
    return df


# %%
datasets_path = "./datasets/datasets.json"
data_specs = get_dataset_json(f_path=datasets_path, dataset_name="balance_scale")
dataset_df = load_dataset(data_specs)

#%%