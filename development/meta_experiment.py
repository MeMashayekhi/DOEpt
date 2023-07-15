#%%
# UTF-8 code
# Importing Necessary packages
import json
import os
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, PredefinedSplit
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Dense, Dropout
from keras.optimizers import SGD, Adam
from keras.callbacks import EarlyStopping


def get_repo_folders(trial_title: Path, repo_folder: Path):
    """Get paths to trials, designs, datasets, and results

    Args:
        trial_title (Path): _description_
        repo_folder (Path): _description_

    Returns:
        _type_: _description_
    """
    results_fol = repo_folder / Path("results")
    datasets_json_path = \
        repo_folder / Path("development/datasets/datasets.json")
    trial_fol = results_fol / trial_title
    if not os.path.exists(trial_fol):
        os.makedirs(trial_fol)
    designs_fol = repo_folder / Path("development/designs")
    return results_fol, datasets_json_path, trial_fol, designs_fol


def create_logger(path_to_log: str) -> logging:
    """Cleans existing logs, and creates a logger

    Args:
        path_to_log (str): _description_

    Returns:
        logging: _description_
    """
    # Create a logger object
    logging.basicConfig(level=logging.DEBUG)
    log_obj = logging.getLogger(__name__)
    # empty existing log to keep it clean
    with open(path_to_log, 'w'):
        pass
    # Create a file handler and save the log
    handler_obj = logging.FileHandler(path_to_log)

    log_obj.addHandler(handler_obj)
    return log_obj, handler_obj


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
    """Loads data and splits the features and target variable
    for training and teststing.

    Args:
        datasets_loc (Path): Path to json file containing all the datasets specs
        dataset_prob (str): The name of the dataset
        do_refereshing (bool): Randomly split the datasets
        or just pick the first indices.
        traininig_size (float, optional): _description_. Defaults to 0.7.

    Returns:
        _type_: _description_
    """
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


def load_design(
        design_name: str, designs_folder_path: Path,
        suffle_design: bool = True
) -> pd.DataFrame:
    """Loads the designs

    Args:
        design_name (str): _description_
        designs_folder_path (Path): Path to where the designs are stored.
        suffle_design (bool, optional): _description_. Defaults to True.

    Returns:
        pd.DataFrame: _description_
    """
    if design_name == "plackett_burman":
        csv_path = designs_folder_path / Path("pb_design.csv")
    elif design_name == "definitive_screening":
        csv_path = designs_folder_path / Path("ds_design.csv")
    elif design_name == "fractional_factorial_v":
        csv_path = designs_folder_path / Path("ffv_design.csv")
    elif design_name == "random":
        csv_path = designs_folder_path / Path("random_design.csv")
    elif design_name == "full_factorial":
        csv_path = designs_folder_path / Path("ff_design.csv")
    elif design_name == "meta_experiment":
        csv_path = designs_folder_path / Path("meta_exp_design.csv")
    # Convert csv to a dataframe
    design_dataframe = pd.read_csv(csv_path)
    if suffle_design:
        design_dataframe = design_dataframe.sample(frac=1)
    return design_dataframe


def assign_heyperparameters(hyp_values: dict):
    """Assigns levels in single run to hyperparameters

    Args:
        hyp_values (dict): hyperparameter names are the keys
        and their levels are the values
    """
    for hyperparameter, level in hyp_values.items():
        globals()[hyperparameter] = level


def compile_model(
        hyp_lvl_dict: dict, problem_specs: dict,
        eagerly_mode: bool, compiler_opt: bool
) -> Sequential:
    """Builds a sequential model with hyperparameters

    Args:
        hyp_lvl_dict (dict): _description_
        problem_specs (dict): Information about the dataset

    Returns:
        Sequential: _description_
    """
    
    # Assign the values to hyperparamters based on the run
    assign_heyperparameters(hyp_lvl_dict)
    
    # Set optimizer and learning rate
    if optimizer == 'Adam':
        optimizer_val = Adam(lr=learning_rate)
    elif optimizer == 'SGD':
        optimizer_val = SGD(lr=learning_rate)
    
    # Set metrics and loss
    if problem_specs["is_regression"]:
        loss_val , metrics_val = 'mae', ['mse']
    else:
        loss_val = 'categorical_crossentropy'
        metrics_val = [
            'accuracy',
            tf.keras.metrics.Precision(),
            tf.keras.metrics.Recall()
        ]
    # Build the architecture of the model
    seq_model = Sequential()
    seq_model.add(
        Dense(
            units=200,
            input_dim=problem_specs["input_dimension"],
            activation=activation_first
        )
    )
    for i in range(hidden_layers):
        seq_model.add(
            Dense(
                units=neurons,
                activation=activation
            )
        )
    seq_model.add(
        Dropout(dropout_rate)
    )
    seq_model.add(
        Dense(
            problem_specs["output_dimension"],
            activation='softmax'
        )
    )
    seq_model.compile(
        optimizer=optimizer_val,
        loss=loss_val,
        metrics=metrics_val,
        run_eagerly=eagerly_mode,
        jit_compile=compiler_opt
    )  
    return seq_model


def creat_test_fold_idx(numb_folds: int, features: np.array) -> list:
    """Generates the indices for split using PredefiendSplit

    Args:
        numb_folds (int): _description_
        features (np.array): _description_

    Returns:
        list: _description_
    """
    data_inst = features.shape[0]
    part_length = int(data_inst/numb_folds)
    test_fol = [i for i in range(numb_folds) for j in range(part_length)]
    missed_sample = data_inst - len(test_fol)
    if missed_sample > 0:
        for _ in range(missed_sample):
            test_fol.append(numb_folds - 1)
    return test_fol


def get_cv_splits(
        numb_fol: int, feats: np.array,
        do_refresh: bool, rand_stat_cv:int=None
):
    """Get the indices for the cv splits

    Args:
        numb_fol (int): _description_
        feats (np.array): _description_
        do_refresh (bool): _description_
        rand_stat_cv (int, optional): _description_. Defaults to None.

    Returns:
        _type_: _description_
    """
    if do_refresh:
        kfold = KFold(numb_fol, shuffle=True, random_state=rand_stat_cv)
        return kfold.split(feats)
    else:
        test_cv_splits = creat_test_fold_idx(numb_fol, feats)
        ps = PredefinedSplit(test_cv_splits)
        return ps.split()


def eval_regressor(
        num_of_folds: int,
        pred: np.array, targ: np.array,
        sequential_model: Sequential, num_epochs: int,
        refereshing_val: bool, early_stop_cb: bool,
        rand_state_val: int = None
        
):
    """Evaluates the performance of hyperparamaeters

    Args:
        num_of_folds (int): _description_
        pred (np.array): _description_
        targ (np.array): _description_
        sequential_model (Sequential): _description_
        num_epochs (int): _description_
        prob_specs (dict): _description_
        rand_state_val (_type_, optional): _description_. Defaults to Nonerefereshing_val:True.

    Returns:
        _type_: _description_
    """
    val_mae, val_mse = [], []
    # prepare cross validation
    cv_reg_split = get_cv_splits(
        num_of_folds, pred,
        refereshing_val, rand_state_val
    )
    # enumerate splits
    for train_ix, test_ix in cv_reg_split:
        # Add early stopping to save time
        if early_stop_cb:
            c_backs = [EarlyStopping(monitor='val_loss', patience=5)]
        else:
            c_backs = None
        # select rows for train and test
        cv_train_x, cv_train_y, cv_test_x, cv_test_y = pred[train_ix], \
            targ[train_ix], pred[test_ix], targ[test_ix]
        # fit model
        _ = sequential_model.fit(
            cv_train_x, cv_train_y,
            epochs=num_epochs,
            batch_size=batch_size,
            validation_data=(cv_test_x, cv_test_y),
            verbose=0, callbacks=c_backs
        )
        # evaluate model
        model_loss, model_metric = \
            sequential_model.evaluate(cv_test_x, cv_test_y, verbose=0)
        # stores scores
        val_mae.append(model_loss)
        val_mse.append(model_metric)
    return val_mae, val_mse


def eval_classifier(
        num_of_folds: int,
        pred: np.array, targ: np.array,
        sequential_model: Sequential, num_epochs: int,
        refereshing_val: bool, early_stop: bool,
        rand_state_val: int = None
        
):
    """Evaluates the performance of hyperparamaeters

    Args:
        num_of_folds (int): _description_
        pred (np.array): _description_
        targ (np.array): _description_
        sequential_model (Sequential): _description_
        num_epochs (int): _description_
        prob_specs (dict): _description_
        rand_state_val (_type_, optional): _description_. Defaults to None.

    Returns:
        _type_: _description_
    """
    val_loss, val_acc, \
        val_prec, val_rec = [], [], [], []
    # prepare cross validation
    cv_reg_split = get_cv_splits(
        num_of_folds, pred,
        refereshing_val, rand_state_val
    )
    # enumerate splits
    for train_ix, test_ix in cv_reg_split:
        # Add early stopping to save time
        if early_stop:
            call_back = [EarlyStopping(monitor='val_loss', patience=5)]
        else:
            call_back = None
        # select rows for train and test
        cv_train_x, cv_train_y, cv_test_x, cv_test_y = pred[train_ix], \
            targ[train_ix], pred[test_ix], targ[test_ix]
        # fit model
        _ = sequential_model.fit(
            cv_train_x, cv_train_y,
            epochs=num_epochs,
            batch_size=batch_size,
            validation_data=(cv_test_x, cv_test_y),
            verbose=0, callbacks=call_back
        )
        # evaluate model
        model_loss, model_acc, \
            model_prec, mpdel_rec = \
            sequential_model.evaluate(cv_test_x, cv_test_y, verbose=0)
        # stores scores
        val_loss.append(model_loss)
        val_acc.append(model_acc)
        val_prec.append(model_prec)
        val_rec.append(mpdel_rec)
    return val_loss, val_acc, val_prec, val_rec


def eval_model(
        hyp_levels: dict, data_prob_info: dict,
        feat: np.array, target: np.array,
        n_epochs: int, num_folds: int,
        refresh: bool, do_eagerly: bool,
        opt_compiler: bool, early_stopping_cb: bool,
        random_state_val: int = None
):
    """Evaluates the model

    Args:
        hyp_levels (dict): _description_
        data_prob_info (dict): _description_
        feat (np.array): _description_
        target (np.array): _description_
        n_epochs (int): _description_
        num_folds (int): _description_
        refresh (bool): _description_
        random_state_val (int, optional): _description_. Defaults to None.
    """
    d_l_model = compile_model(
        hyp_levels, data_prob_info,
        do_eagerly, opt_compiler
    )
    if data_prob_info["is_regression"]:
        eval_regressor(
            num_folds, feat, target,
            d_l_model, n_epochs,
            refresh, early_stopping_cb,
            random_state_val
        )
    else:
        eval_classifier(
            num_folds, feat, target,
            d_l_model, n_epochs,
            refresh, early_stopping_cb,
            random_state_val
        )


REPO_DIR = Path(os.getcwd()).parents[0]
TRIAL_NAME = Path("trial_0")
TRAIN_SIZE = 0.7
EPOCHS = 2
N_FOLDS = 3
EAGEAR_MODE = False
COMPILE_OPTIMIZER = False
DO_EARLY_STOPPING = True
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
        "random", "full_factorial"
    ],
    "sampling_method": ["constant", "refreshing"]
}

# Get paths to read datasets and save the results
results_dir, datasets_json_path, \
    trial_dir, designs_dir = get_repo_folders(TRIAL_NAME, REPO_DIR)

# log parameters in the experiment
LOGGER_PATH = str(trial_dir / TRIAL_NAME) + '.log'
logger, handler= create_logger(LOGGER_PATH)

logger.info("TRAINING SIZE (training and testing): %s" % (TRAIN_SIZE))
logger.info("EPOCHS: %s" % (EPOCHS))
logger.info("number of folds for cross-validation: %s" % (N_FOLDS))
logger.info("Run in eager mode: %s" % (EAGEAR_MODE))
logger.info("optimize compiler: %s" % (COMPILE_OPTIMIZER))
logger.info("use early stopping: %s" % (DO_EARLY_STOPPING ))
logger.info("hyperparameter levels: %s" % (HYPERPARAMETER_DIC))
logger.info("meta-factors' levels: %s" % (META_FACTOR_DIC))
handler.close()

#%%
# EXP_NAME = "meta_exp_1"
# _, datasets_path, trial_dir, design_dir = \
#     get_repo_folders(TRIAL_NAME, REPO_DIR)

# DESIGN_NAME = "plackett_burman"
# REFRESH = True
# DATSET_NAME = 'letter_recognition'
# design_d_f = load_design(DESIGN_NAME, design_dir)
# run = design_d_f.iloc[0]
# X_train, X_test, y_train, y_test, dataset_info = prep_dataset(
#         datasets_path, DATSET_NAME, REFRESH
#     )
# dl_model = compile_model(run, dataset_info, EAGEAR_MODE, COMPILE_OPTIMIZER)
# dl_model.fit(X_train, y_train, epochs=EPOCHS, batch_size=16, verbose=0)
# dl_model.evaluate(X_test, y_test,
#                             batch_size=16)

# eval_model(
#         run, dataset_info,
#         X_train, y_train,
#         EPOCHS, N_FOLDS,
#         REFRESH, EAGEAR_MODE,
#         COMPILE_OPTIMIZER, DO_EARLY_STOPPING
# )


# %%
