#%%
# UTF-8 code
# Importing Necessary packages
import json
import os
import os.path as osp
import logging
import shutil
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from statsmodels.graphics.factorplots import interaction_plot
from sklearn.model_selection import KFold, PredefinedSplit
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Dense, Dropout
from keras.optimizers import SGD, Adam
from keras.callbacks import EarlyStopping
from scipy.optimize import minimize
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error


def sort_dict(unsorted_dict: dict) -> dict:
    """Sort the numerical values of keys in an ascending order

    Args:
        unsorted_dict (dict): _description_

    Returns:
        dict: _description_
    """
    for dict_key, dict_value in unsorted_dict.items():
        # sort the list in ascending order
        value = sorted(dict_value)
        # update the dictionary with the sorted list
        unsorted_dict[dict_key] = value
    return unsorted_dict


def get_df_col_unique_values(
    dataframe: pd.DataFrame,
    col_names_list: list
) -> dict:
    """Gets the unique values of selected columns

    Args:
        dataframe (pd.DataFrame): _description_
        col_names_list (list): _description_

    Returns:
        dict: _description_
    """
    # initialize an empty dictionary
    uq_values = {}
    # loop through the list of columns
    for col in col_names_list:
        # get the unique values of the column and convert to a list
        uq_values[col] = list(dataframe[col].unique())
    # return the dictionary
    return sort_dict(uq_values)


def get_repo_folders(
        trial_title: str,
        meta_exp_dir_name: str = "validation"
):
    """Get paths to trials, designs, datasets, and results

    Args:
        trial_title (Path): _description_
        repo_folder (Path): _description_

    Returns:
        _type_: _description_
    """
    repo_folder = Path(__file__).resolve().parents[1]
    results_fol = repo_folder / Path("results")
    path_to_data = \
        repo_folder / Path("development/datasets/datasets.json")
    trial_fol = results_fol / trial_title
    meta_run_result_fol = trial_fol / meta_exp_dir_name
    if not osp.exists(meta_run_result_fol):
        os.makedirs(meta_run_result_fol)
    designs_fol = repo_folder / Path("designs")
    return results_fol, path_to_data, trial_fol, designs_fol


def load_design(
        design_name: str, path_to_design_dir: Path,
        col_to_drop: str = None
) -> pd.DataFrame:
    """Loads the design as a dataframe

    Args:
        design_name (str): _description_
        path_to_design_dir (Path): _description_

    Returns:
        pd.DataFrame: _description_
    """
    design_csv = Path(design_name + ".csv")
    path_to_des = path_to_design_dir / design_csv
    return pd.read_csv(path_to_des, usecols=lambda x: x != col_to_drop)


def record_trial_exp_designs(backup_dir: Path, design_src: Path):
    """Backs up the designs in the training folder

    Args:
        design_src (Path): Copy source folder
        backup_dir (Path): Copy destination folder
    """
    dst_folder = osp.join(backup_dir, "designs")
    if not osp.exists(dst_folder):
        os.makedirs(dst_folder)
    for filename in os.listdir(design_src):
        file_path = osp.join(design_src, filename)
        if osp.isfile(file_path):
            shutil.copy(file_path, dst_folder)


def create_logger(path_to_log: str, logging_lvl = logging.DEBUG) -> logging:
    """Cleans existing logs, and creates a logger

    Args:
        path_to_log (str): _description_

    Returns:
        logging: _description_
    """
    # Create a logger object
    logging.basicConfig(level=logging_lvl)
    log_obj = logging.getLogger(__name__)
    # empty existing log to keep it clean
    with open(path_to_log, 'w'):
        pass
    # Create a file handler and save the log
    handler_obj = logging.FileHandler(path_to_log)

    log_obj.addHandler(handler_obj)
    return log_obj, handler_obj


def log_trial_parameters(
        path_to_traial_dir: Path, name_of_trail: str,
        train_size_par: float, epoch_par: int,
        n_folds_par: int, eagar_mode_par: bool,
        jit_compiler_par: bool, early_stopping_par: bool,
        hyp_space: dict, meta_factors_dic: dict,
        lvl_of_logging=logging.DEBUG,
        selected_meta_runs_to_analyze: list = None
):
    """Logs the parameters for the trials
    to track the trials.

    Args:
        path_to_traial_dir (Path): _description_
        name_of_trail (str): _description_
        train_size_par (float): _description_
        epoch_par (int): _description_
        n_folds_par (int): _description_
        eagar_mode_par (bool): _description_
        jit_compiler_par (bool): _description_
        early_stopping_par (bool): _description_
        hyp_space (dict): _description_
        meta_factors_dic (dict): _description_
        lvl_of_logging (_type_, optional):
            _description_. Defaults to logging.DEBUG.

    Returns:
        _type_: logging and handler objects.
        The logging could be used later to log more parameters
    """
    if not osp.exists(path_to_traial_dir):
        os.makedirs(path_to_traial_dir / name_of_trail)
    path_to_log = str(path_to_traial_dir / name_of_trail) + '_info.log'
    logger_obj, handler_obj = create_logger(path_to_log, lvl_of_logging)
    logger_obj.info("TRAINING SIZE (training and testing): %s", train_size_par)
    logger_obj.info("EPOCHS: %s", epoch_par)
    logger_obj.info("number of folds for cross-validation: %s", n_folds_par)
    logger_obj.info("Run in eager mode: %s", eagar_mode_par)
    logger_obj.info("optimize compiler: %s", jit_compiler_par)
    logger_obj.info("Is early stopping used: %s", early_stopping_par)
    if selected_meta_runs_to_analyze is None:
        logger_obj.info(
            "All of meta-runs are selected to be validated and optimized"
        )
    else:
        logger_obj.info(
            "Only these meta-runs are validated and optimized: %s", selected_meta_runs_to_analyze
        )
    logger_obj.info("-----hyperparameter levels-----")
    for hyp_key, hyp_value in hyp_space.items():
        logger_obj.info("%s: %s" % (hyp_key, hyp_value))
    logger_obj.info("-----meta-factors' levels-----")
    for meta_key, meta_value in meta_factors_dic.items():
        logger_obj.info("%s: %s" % (meta_key, meta_value))
    return logger_obj, handler_obj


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


def save_holdout_idx(
        src_datasets_path: Path, updated_dataset: dict,
        trial_folder: Path, f_name: str = "datasets.json"
):
    """Save the indices of the test dataset

    Args:
        datasets (json): _description_
        trial_path (Path): path to the trail directory
        f_name (str): _description_
    """
    if not osp.exists(trial_folder):
        os.makedirs(trial_folder)

    dst_datasets_fpath = trial_folder / Path(f_name)
    if osp.exists(dst_datasets_fpath):
        prev_dataset = get_dataset_json(dst_datasets_fpath)
    else:
        prev_dataset = get_dataset_json(src_datasets_path)

    prev_dataset[updated_dataset["dataset_name"]] = updated_dataset
    with open(dst_datasets_fpath, "w") as f:
        json.dump(prev_dataset, f)


def prep_dataset(
        datasets_loc: Path, dataset_prob: str,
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
    else:
        train_idx, test_idx = data_specs["training_idx"], data_specs["test_idx"]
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
        eagerly_mode: bool = False, compiler_opt: bool = False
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
        do_refresh: bool, rand_stat_cv: int = None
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
        rand_state_val (_type_, optional): _description_. Defaults to None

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
    return val_mae, val_mse, None, None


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
        validation_los, validation_met_1,\
            validation_met_2, validation_met_3 = eval_regressor(
                num_folds, feat, target,
                d_l_model, n_epochs,
                refresh, early_stopping_cb,
                random_state_val
            )
    else:
        validation_los, validation_met_1,\
            validation_met_2, validation_met_3 = eval_classifier(
                num_folds, feat, target,
                d_l_model, n_epochs,
                refresh, early_stopping_cb,
                random_state_val
            )
    return validation_los, validation_met_1, validation_met_2, validation_met_3


def run_micro_exp(
        exp_design: Path, dataset_prob: str,
        do_refresh: bool, dir_designs: Path,
        path_to_prob: Path
):
    """Gets the validation metrics for the micro runs

    Args:
        exp_design (Path): _description_
        dataset_prob (str): name of case study
        do_refresh (bool): _description_
        dir_designs (Path): path to design folder
        path_to_prob (Path): path to datasets json file.

    Returns:
        _type_: _description_
    """
    micro_exp_results = []
    micro_experiment_df = load_design(exp_design, dir_designs)
    feat_train, _, res_train, _, dataset_info = prep_dataset(
            path_to_prob, dataset_prob, do_refresh
        )
    meta_run_start_time = time.time()
    for _, micro_exp_row in micro_experiment_df.iterrows():
        micro_run_start_time = time.time()
        val_los, val_met_1, val_met_2, val_met_3 = eval_model(
            micro_exp_row, dataset_info,
            feat_train, res_train,
            EPOCHS, N_FOLDS,
            do_refresh, EAGEAR_MODE,
            COMPILE_OPTIMIZER, DO_EARLY_STOPPING
        )
        if dataset_info["is_regression"]:
            micro_exp_row_list = micro_exp_row.tolist()
            micro_exp_row_list.append(val_los)
            micro_exp_row_list.append(val_met_1)
            micro_exp_row_list.append(np.average(val_los))
            micro_exp_row_list.append(np.average(val_met_1))
            micro_exp_row_list.append(time.time() - micro_run_start_time)
        else:
            micro_exp_row_list = micro_exp_row.tolist()
            micro_exp_row_list.append(val_los)
            micro_exp_row_list.append(val_met_1)
            micro_exp_row_list.append(val_met_2)
            micro_exp_row_list.append(val_met_3)
            micro_exp_row_list.append(np.average(val_los))
            micro_exp_row_list.append(np.average(val_met_1))
            micro_exp_row_list.append(np.average(val_met_2))
            micro_exp_row_list.append(np.average(val_met_3))
            micro_exp_row_list.append(time.time() - micro_run_start_time)
    
        micro_exp_results.append(micro_exp_row_list)

    meta_run_computational_time = time.time() - meta_run_start_time
    if dataset_info["is_regression"]:
        micro_col = micro_experiment_df.columns.values.tolist()
        micro_col.append("val_maes")
        micro_col.append("val_mses")
        micro_col.append("mae")
        micro_col.append("mse")
        micro_col.append("micro_run_time_s")
    else:
        micro_col = micro_experiment_df.columns.values.tolist()
        micro_col.append("val_losses")
        micro_col.append("val_accuracies")
        micro_col.append("val_precisions")
        micro_col.append("val_recalls")
        micro_col.append("loss")
        micro_col.append("accuracy")
        micro_col.append("precision")
        micro_col.append("recall")
        micro_col.append("micro_run_time_s")
    meta_run_res_df = pd.DataFrame(micro_exp_results, columns=micro_col)
    meta_run_res_df["exp_total_time_sec"] = meta_run_computational_time
    return meta_run_res_df, dataset_info


def save_meat_run_results(
        meat_run_results: pd.DataFrame,
        path_to_store_meta_run: Path
):
    """Saves the results of meta runs in validation folder

    Args:
        meat_run_results (pd.DataFrame): _description_
        path_to_store_meta_run (Path): _description_
    """
    meat_run_results.to_csv(path_to_store_meta_run, index=False)


def validate_hyperparameters(
        designs_fol_path: Path,
        trial_fol_path: Path,
        path_to_dataets: Path,
        selected_meta_runs_to_validate: list = None,
        val_res_folder_name: Path = Path("validation"),
        meta_exp_design_name: str = "meta_experiment"
):
    """Validates the hyperparameters for each meta-run and saves them

    Args:
        designs_fol_path (Path): _description_
        trial_fol_path (Path): _description_
        path_to_dataets (Path): _description_
        val_res_folder_name (Path, optional):
            _description_. Defaults to Path("validation").
        meta_exp_design_name (str, optional):
            _description_. Defaults to "meta_experiment".
    """
    warnings.filterwarnings("ignore", category=UserWarning)
    meta_exp_df = load_design(meta_exp_design_name, designs_fol_path)
    if selected_meta_runs_to_validate == "all":
        sampled_meta_exp = meta_exp_df
    else:
        sampled_meta_exp = meta_exp_df[meta_exp_df["run"].isin(selected_meta_runs_to_validate)]

    for _, meta_exp_row in sampled_meta_exp.iterrows():
        meta_run_name = "metarun_" + str(meta_exp_row["run"]) + ".csv"
        meta_run_path = (
            trial_fol_path / val_res_folder_name / 
            Path(meta_run_name)
        )

        if osp.isfile(osp.join(meta_run_path)):
            continue
        assign_heyperparameters(meta_exp_row)
        micro_exp_res_df, updated_info = run_micro_exp(
                experimental_design, case_study,
                refreshing_sampling, designs_fol_path,
                path_to_dataets
        )
        save_holdout_idx(
                path_to_dataets, updated_info,
                trial_fol_path
        )
        save_meat_run_results(
            micro_exp_res_df, meta_run_path
        )


def load_validated_meta_run(
        meta_run_num: int, path_to_trial: Path,
        meta_runs_fol_name: Path = Path("validation"),
) -> pd.DataFrame:
    """loads validated hyperparameters for the meta-run 

    Args:
        meta_run_num (int): _description_
        path_to_trial (Path): _description_
        meta_runs_fol_name (Path, optional): _description_. Defaults to Path("validation").

    Returns:
        pd.DataFrame: _description_
    """
    meta_runs_results_dir = path_to_trial / meta_runs_fol_name
    validated_meta_run_fname = Path("metarun_%s.csv" % meta_run_num)
    validated_meta_run_path = meta_runs_results_dir / validated_meta_run_fname
    return pd.read_csv(validated_meta_run_path)


def load__splitted_data_info(
        path_to_trails_fol: Path,
        name_of_dataset: str
) -> dict:
    """Loads a dictionary containing split indices of the dataset

    Args:
        path_to_trails_fol (Path): _description_
        name_of_dataset (str): _description_

    Returns:
        dict: _description_
    """
    splitted_data_json_path = path_to_trails_fol / Path("datasets.json")
    splitted_data_json = get_dataset_json(splitted_data_json_path)
    return splitted_data_json[name_of_dataset]


def save_opt_results(
        opt_values: pd.DataFrame,
        trial_dir_pat: Path,
        meta_run_number: int,
        opt_fol_name: str
):
    """Saves the optimization results

    Args:
        opt_values (pd.DataFrame): _description_
        trial_dir_pat (Path): _description_
        meta_run_number (int): _description_
        opt_fol_name (str): _description_
    """
    file_name = Path("metarun_%s.csv" % meta_run_number)
    optimization_dir_path = (
        trial_dir_pat / Path("hyp_opt") / Path(opt_fol_name)
    )
    if not osp.exists(optimization_dir_path):
        os.makedirs(optimization_dir_path)
    file_path = optimization_dir_path / file_name
    opt_values.to_csv(file_path)


def get_opt_hyp_as_iterator(
    optimal_hyp_dataframe: pd.DataFrame,
    dict_of_search_space: dict
):
    """Converts a dataframe to an iterator object
    This is done to transform dataframes fo the assign_hyp function

    Args:
        optimal_hyp_dataframe (pd.DataFrame): _description_
        dict_of_search_space (dict): _description_

    Returns:
        _type_: _description_
    """
    opt_hyp_values = optimal_hyp_dataframe[list(dict_of_search_space.keys())]
    opt_hyp_values = opt_hyp_values.reset_index(drop=True)
    for _, hyp_df_row in opt_hyp_values.iterrows():
        hyp_iterrow = hyp_df_row
    return hyp_iterrow


def test_opt_hyp(
        trial_dir_path: Path, dataset_prob_name: str,
        whether_refresh: bool, opt_hyp_df: pd.DataFrame,
        epoch_num: int, dic_of_hyp: dict
) -> float:
    """Tests the trained model with optimal hyperparameters on the test set.

    Args:
        trial_dir_path (Path): _description_
        dataset_prob_name (str): _description_
        whether_refresh (bool): _description_
        opt_hyp_df (pd.DataFrame): _description_
        epoch_num (int): _description_
        dic_of_hyp (dict): _description_

    Returns:
        float: _description_
    """
    path_to_splitted_dataset = trial_dir_path / Path("datasets.json")
    trainx, testx, trainy, testy, info_about_dataset = prep_dataset(
        path_to_splitted_dataset, dataset_prob_name, whether_refresh
    )
    opt_row = get_opt_hyp_as_iterator(opt_hyp_df, dic_of_hyp)
    opt_model = compile_model(opt_row, info_about_dataset)
    opt_model.fit(trainx, trainy, epochs=epoch_num, batch_size=batch_size, verbose=0)
    if info_about_dataset["is_regression"]:
        opt_mae, opt_mse = opt_model.evaluate(testx, testy, batch_size=batch_size)
        opt_hyp_df["opt_mae"] = opt_mae
        opt_hyp_df["opt_mse"] = opt_mse
        return opt_hyp_df
    else:
        opt_loss, opt_accuracy, \
              opt_precision, opt_recall = opt_model.evaluate(testx, testy, batch_size=16)
        opt_hyp_df["opt_loss"] = opt_loss
        opt_hyp_df["opt_accuracy"] = opt_accuracy
        opt_hyp_df["opt_precision"] = opt_precision
        opt_hyp_df["opt_recall"] = opt_recall
        return opt_hyp_df


def opt_hyp_best_sample_method(
        val_res_df: pd.DataFrame,
        classification_response_variable: str,
        regression_response_variable: str,
        trial_fol_pat: Path, meta_run_numb: int,
        name_of_dataset: str, shall_refresh_samples: bool,
        hyp_dic: dict, num_of_epoch: int
) -> pd.DataFrame:
    """Finds the best sample in a validated meta-run

    Args:
        val_res_df (pd.DataFrame): _description_
        classification_response_variable (str): _description_
        regression_response_variable (str): _description_
        trial_fol_pat (Path): _description_
        meta_run_numb (int): _description_

    Returns:
        pd.DataFrame: _description_
    """
    val_res_df["cumulative_micro_run_time_s"] = val_res_df["micro_run_time_s"].cumsum()
    if classification_response_variable in val_res_df.columns:
        response_col_name = classification_response_variable
        best_row = val_res_df.loc[val_res_df[response_col_name].idxmax()]
    elif regression_response_variable in val_res_df.columns:
        response_col_name = regression_response_variable
        best_row = val_res_df.loc[val_res_df[response_col_name].idxmin()]
    best_row = best_row.to_frame().T
    best_row.index.name = "best_sample_exp_order"
    opt_output = test_opt_hyp(
        trial_fol_pat, name_of_dataset,
        shall_refresh_samples, best_row,
        num_of_epoch, hyp_dic
    )
    save_opt_results(
        opt_output, trial_fol_pat, meta_run_numb,
        "pick_best_sample"
    )


def optimize_hyperparameters(
        designs_dir_path: Path,
        list_of_selected_metaruns: list,
        path_to_trials_and_results: Path,
        cls_response_name: str,
        regr_response_name: str,
        dict_of_hyp: dict, epochs_num: int
):
    """Optimize the validated hyperparameters

    Args:
        designs_dir_path (Path): _description_
        list_of_selected_metaruns (list): _description_
        path_to_trials_and_results (Path): _description_
        cls_response_name (str): _description_
        regr_response_name (str): _description_
        dict_of_hyp (dict): _description_
        epochs_num (int): _description_
    """
    meta_exp_design = load_design("meta_experiment", designs_dir_path)
    for _, meta_row in meta_exp_design.iterrows():
        assign_heyperparameters(meta_row)
        meta_run_num = run
        # Check if the meta run is selected
        if list_of_selected_metaruns != "all" and meta_run_num not in list_of_selected_metaruns:
            continue
        # Check if the meta-run is validated
        if not osp.isfile(
            osp.join(path_to_trials_and_results, "validation", "metarun_%s.csv" % meta_run_num)
        ):
            logger.debug(
                "meta-run %s must be validated first.", meta_run_num
            )
            continue
        validated_run = load_validated_meta_run(
            meta_run_num, path_to_trials_and_results
        )
        # Method 1: Optimization by picking the best run
        if osp.isfile(
            osp.join(
                path_to_trials_and_results,
                "hyp_opt", "pick_best_sample",
                "metarun_%s.csv" % meta_run_num
            )
        ):
            continue
        opt_hyp_best_sample_method(
            validated_run, 
            cls_response_name,
            regr_response_name,
            path_to_trials_and_results, meta_run_num,
            case_study, refreshing_sampling,
            dict_of_hyp, epochs_num
        )
    for opt_dir in os.listdir(path_to_trials_and_results / Path("hyp_opt")):
        merge_metaruns(
            path_to_trials_and_results / Path("hyp_opt") / opt_dir,
            designs_dir_path
        )
        plot_interactions(path_to_trials_and_results / Path("hyp_opt") / opt_dir)


def merge_metaruns(
        path_to_metaruns_dir: Path,
        path_to_design_folder: Path
):
    """Goes through all the optimization methods merges 
    all the csv files to one file
    Args:
        path_to_trial_results (Path): _description_
        path_to_design_folder (Path): _description_
    """
    # Load the meta-experiment to get maet-factor values
    meta_exp_design_dframe = load_design(
        "meta_experiment", path_to_design_folder
    )

    regr_frames = []
    cls_frames = []
    for csv_file in os.listdir(path_to_metaruns_dir):
        # Make sure to merge only metaruns
        if csv_file.endswith(".csv") and csv_file.startswith("metarun"):
            meta_run_numb = int(
                csv_file.split("_")[1].split(".")[0]
            )

            # Get meta-factors' values
            meta_factors_val = meta_exp_design_dframe[
                meta_exp_design_dframe["run"] == meta_run_numb
            ]

            for _, meta_iter_df in meta_factors_val.iterrows():
                meta_iter_df_val = meta_iter_df

            assign_heyperparameters(meta_iter_df_val)
            merged_metarun_df = pd.read_csv(
                os.path.join(path_to_metaruns_dir, csv_file)
            )

            merged_metarun_df["case_study"] = case_study
            merged_metarun_df["experimental_design"] = experimental_design
            merged_metarun_df["refreshing_sampling"] = refreshing_sampling
            merged_metarun_df["meta_run"] = meta_run_numb

            if "mse" in merged_metarun_df.columns:
                regr_frames.append(merged_metarun_df)
            elif "accuracy" in merged_metarun_df.columns:
                cls_frames.append(merged_metarun_df)

    regr_merged_df = pd.concat(regr_frames, ignore_index=True)
    regr_merged_df.to_csv(
        osp.join(path_to_metaruns_dir, "regression_datasets.csv"),
        index=False
    )

    cls_merged_df = pd.concat(cls_frames, ignore_index=True)
    cls_merged_df.to_csv(
        osp.join(path_to_metaruns_dir, "classification_datasets.csv"),
        index=False
    )

    regr_merged_df["is_regression"] = True
    regr_merged_df.rename(
        columns={
            "mae": "loss", "mse": "metric",
            "val_maes": "val_losses", "val_mses": "val_metrics"
        }, inplace=True
    )

    if "opt_mae" in regr_merged_df.columns:
        regr_merged_df.rename(
            columns={
                "opt_mae": "opt_loss", "opt_mse": "opt_metric",
            }, inplace=True
        )

    cls_merged_df["is_regression"] = False
    cls_merged_df.rename(
        columns={
            "accuracy": "metric", "val_accuracies": "val_metrics",
        }, inplace=True
    )

    if "opt_accuracy" in cls_merged_df.columns:
        cls_merged_df.rename(
            columns={
                "opt_accuracy": "opt_metric"
            }, inplace=True
        )

    metaexperiment_df = pd.concat([cls_merged_df, regr_merged_df], axis=0, join='inner')
    metaexperiment_df.to_csv(
        osp.join(path_to_metaruns_dir, "meta_experiment.csv"),
        index=False
    )


def get_markers(n_markers: int) -> list:
    """Returns a list of matpolotlib markers

    Args:
        n_markers (int): _description_

    Returns:
        list: _description_
    """
    markers = [".", "o", "s", "^", "v", "<", ">", "1", "2", "3", "4", "+", "x", "D", "d", "*", "h", "H", "$f$", (3, 0, 30)]
    if n_markers > len(markers):
        markers = markers * (n_markers // len(markers) + 1)
    return markers[:n_markers]


def interaction_plotter(
        opt_dir_path: Path,
        x_data: pd.DataFrame,
        trace_data: pd.DataFrame,
        response_data: pd.DataFrame
):
    """Creates an interaction plot and saves it

    Args:
        opt_dir_path (Path): _description_
        x_data (pd.DataFrame): _description_
        trace_data (pd.DataFrame): _description_
        response_data (pd.DataFrame): _description_
    """
    plt.set_loglevel(level='warning')

    if x_data.name == "refreshing_sampling":
        x_data.replace(
            {True: "refreshing_sampling", False: "constant_sampling"}, inplace=True
        )
    elif trace_data.name == "refreshing_sampling":
        trace_data.replace(
            {True: "refreshing_sampling", False: "constant_sampling"}, inplace=True
        )

    plot_markers = get_markers(trace_data.nunique())

    _, _ax = plt.subplots(figsize=(8, 6))
    _ = interaction_plot(
        x=x_data,
        trace=trace_data,
        response=response_data,
        ax=_ax,
        markers=plot_markers, 
    )
    plt.legend(bbox_to_anchor=(1, 1), loc="upper left")
    if not osp.exists(opt_dir_path / Path("plots")):
        os.makedirs(opt_dir_path / Path("plots"))
    plt.savefig(
        opt_dir_path / Path("plots") / Path(
            "%s_%s_%s.png" % (response_data.name, trace_data.name, x_data.name)
        )
    )


def plot_interactions(
        path_to_optimization_folder: Path
):
    """Plots interaction plots for the meta-experiments (9 plots)

    Args:
        path_to_optimization_folder (Path): _description_
    """

    optimized_meta_exp = pd.read_csv(
        osp.join(path_to_optimization_folder, "meta_experiment.csv")
    )
    interaction_plotter(
        path_to_optimization_folder,
        optimized_meta_exp["experimental_design"],
        optimized_meta_exp["case_study"],
        optimized_meta_exp["opt_loss"],
    )
    interaction_plotter(
        path_to_optimization_folder,
        optimized_meta_exp["refreshing_sampling"],
        optimized_meta_exp["case_study"],
        optimized_meta_exp["opt_loss"],
    )
    interaction_plotter(
        path_to_optimization_folder,
        optimized_meta_exp["refreshing_sampling"],
        optimized_meta_exp["experimental_design"],
        optimized_meta_exp["opt_loss"],
    )

    optimized_cls_exp = pd.read_csv(
        osp.join(path_to_optimization_folder, "classification_datasets.csv")
    )
    interaction_plotter(
        path_to_optimization_folder,
        optimized_cls_exp["experimental_design"],
        optimized_cls_exp["case_study"],
        optimized_cls_exp["opt_accuracy"],
    )
    interaction_plotter(
        path_to_optimization_folder,
        optimized_cls_exp["refreshing_sampling"],
        optimized_cls_exp["case_study"],
        optimized_cls_exp["opt_accuracy"],
    )
    interaction_plotter(
        path_to_optimization_folder,
        optimized_cls_exp["refreshing_sampling"],
        optimized_cls_exp["experimental_design"],
        optimized_cls_exp["opt_accuracy"],
    )

    optimized_regr_exp = pd.read_csv(
        osp.join(path_to_optimization_folder, "regression_datasets.csv")
    )
    interaction_plotter(
        path_to_optimization_folder,
        optimized_regr_exp["experimental_design"],
        optimized_regr_exp["case_study"],
        optimized_regr_exp["opt_mse"],
    )
    interaction_plotter(
        path_to_optimization_folder,
        optimized_regr_exp["refreshing_sampling"],
        optimized_regr_exp["case_study"],
        optimized_regr_exp["opt_mse"],
    )
    interaction_plotter(
        path_to_optimization_folder,
        optimized_regr_exp["refreshing_sampling"],
        optimized_regr_exp["experimental_design"],
        optimized_regr_exp["opt_mse"],
    )


def get_column_types(dataf: pd.DataFrame):
    """Returns the categrical and numerical columns

    Args:
        dataf (pd.DataFrame): _description_

    Returns:
        _type_: _description_
    """
    categorical_columns = []
    numerical_columns = []
    for col in dataf.columns:
        dtype = dataf[col].dtypes
        if dtype == 'object':
            categorical_columns.append(col)
        elif dtype == 'int' or dtype == 'float':
            numerical_columns.append(col)
    return categorical_columns, numerical_columns


def count_string_bool(unique_lvls=dict):
    """Counts the number of strings and booleans in 
       a dictionary items.
    Args:
        unique_lvls (_type_, optional): _description_. Defaults to dict.

    Returns:
        _type_: _description_
    """
    count = 0
    for _, value in unique_lvls.items():
        for v in value:
            if isinstance(v, str) or isinstance(v, bool):
                count += 1
    return count


def select_var_for_opt(
        validated_df_all_vars: pd.DataFrame, dic_of_hyp: dict
) -> pd.DataFrame:
    """Selects the columns for the optimization

    Args:
        validated_df_all_vars (pd.DataFrame): _description_
        dic_of_hyp (dict): _description_

    Returns:
        pd.DataFrame: _description_
    """
    hyper_list = list(dic_of_hyp.keys())
    if "mse" in validated_df_all_vars.columns:
        hyper_list.append("mse")
    elif "accuracy" in validated_df_all_vars.columns:
        hyper_list.append("accuracy")
    return validated_df_all_vars[hyper_list]


def linear_regression_optimizer(
        validated_exp_dataframe: pd.DataFrame,
) -> tuple[float, list]:
    """Optimizes hyperparameters using a linear regression estimator

    Args:
        validated_exp_dataframe (pd.DataFrame): _description_

    Returns:
        tuple[float, list]: optimized hyperparameters, optimized mse/ accuracy
    """
    # Split dataframe into features and target
    depenedent_var = validated_exp_dataframe.iloc[:, -1:]
    independent_vars = validated_exp_dataframe[
        validated_exp_dataframe.columns[:-1]
    ]
    hyp_col_names = independent_vars.columns
    categotical_cols, numerical_cols = get_column_types(independent_vars)

    # Create a column transformer
    transformed_columns = ColumnTransformer(
        [
            ('ohe', OneHotEncoder(), categotical_cols),
            ('scaler', StandardScaler(), numerical_cols),
        ]
    )

    # Fit and transform the features using the column transformer
    transformed_vars = transformed_columns.fit_transform(independent_vars)

    # Create a linear regression model
    regression_model = LinearRegression()

    # Fit the model to the data
    regression_model.fit(transformed_vars, depenedent_var)

    # Define a function to map independent variables to the depenedent one
    def prediction_error_estimator(features):
        features = features.reshape(1, -1)
        if "mse" in depenedent_var.columns:
            return regression_model.predict(features)
        elif "accuracy" in depenedent_var.columns:
            return - regression_model.predict(features)

    lr_opt_result = minimize(
        prediction_error_estimator, x0=transformed_vars[0],
        method='Nelder-Mead'
    )
    optimal_x = lr_opt_result.x
    optimal_metric_value = lr_opt_result.fun
    orig_opt_x = inverse_column_transformation(optimal_x, transformed_columns)
    return orig_opt_x, optimal_metric_value


def get_original_col_names(transformed_col_names: np.ndarray) -> list:
    """ Returns the original column names"""
    # initialize an empty list to store the unique strings
    unique_strings = []
    # loop through each element in the transformed_col_names
    for element in transformed_col_names:
        # split the element by underscores
        words = element.split("_")
        # check if the element starts with "ohe" or "scalar"
        if words[0] == "ohe":
            # remove the first and last word and join the remaining words with underscores
            new_element = "_".join(words[2:-1])
        elif words[0] == "scaler":
            # remove the first word and join the remaining words with underscores
            new_element = "_".join(words[2:])
        else:
            raise("The %s transformation is not supported", words[0])
        # check if the new element is already in the list
        if new_element not in unique_strings:
            # append the new element to the list
            unique_strings.append(new_element)
    # return the list of unique strings
    return unique_strings


def inverse_column_transformation(
        transformed_var: np.ndarray, transformed_columns: ColumnTransformer
) -> np.ndarray:
    """Transforms the output of ColumnTransformer back to the original domain

    Args:
    transformed_var (_type_): _description_
    transformed_columns (_type_): _description_

    Returns:
        _type_: _description_
    """
    # Get the number of columns for each transformer
    ohe_cols = len(
        transformed_columns.named_transformers_['ohe'].get_feature_names_out()
    )
    # Split the transformed_var array into two parts
    ohe_part = transformed_var[:ohe_cols]
    scaler_part = transformed_var[ohe_cols:]

    # Inverse transform the one-hot encoded part
    ohe_inverse = transformed_columns.named_transformers_['ohe'].inverse_transform(ohe_part.reshape(1, -1))

    # Inverse transform the scaled part
    scaler_inverse = transformed_columns.named_transformers_['scaler'].inverse_transform(scaler_part.reshape(1, -1))

    # Concatenate the two parts and return
    inverse_var = np.concatenate((ohe_inverse, scaler_inverse), axis=1)

    # Get the column names from the ColumnTransformer object
    transformed_column_names = transformed_columns.get_feature_names_out()

    column_names = get_original_col_names(transformed_column_names)

    # Create a pandas DataFrame with the inverse_var and column_names
    return pd.DataFrame(inverse_var, columns=column_names)


# Select meta runs to validate and optimize.
# If it is set to "all", it will validate and optimzes all of them.
# If set to a list of integers, it will go thorough all the meta-runs.
SELECTED_META_RUNS = [5, 19, 46, 56, 91, 98, 130, 141]

TRIAL_NAME = Path("trial_0")
CLASSIFICATION_RESPONSE = "accuracy"
REGRESSION_RESPONSE = "mse"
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
    "refreshing_sampling": [True, False]
}

# Get paths to read datasets and save the results
results_dir, datasets_json_path, \
    trial_dir, designs_dir = get_repo_folders(TRIAL_NAME)

# Copy the designs in the trial folder for tracking
record_trial_exp_designs(trial_dir, designs_dir)

logger, handler = log_trial_parameters(
        trial_dir, TRIAL_NAME,
        TRAIN_SIZE, EPOCHS,
        N_FOLDS, EAGEAR_MODE,
        COMPILE_OPTIMIZER, DO_EARLY_STOPPING,
        HYPERPARAMETER_DIC, META_FACTOR_DIC,
        logging.DEBUG,
        SELECTED_META_RUNS
)

# validate_hyperparameters(
#     designs_dir, trial_dir,
#     datasets_json_path,
#     SELECTED_META_RUNS
# )


# optimize_hyperparameters(
#     designs_dir, SELECTED_META_RUNS,
#     trial_dir, CLASSIFICATION_RESPONSE,
#     REGRESSION_RESPONSE, HYPERPARAMETER_DIC,
#     EPOCHS
# )

# validated_exp = load_validated_meta_run(5, trial_dir)
# vars_for_opt_df = select_var_for_opt(validated_exp, HYPERPARAMETER_DIC)
# uq_hyp_design_values = get_df_col_unique_values(
#     validated_exp, HYPERPARAMETER_DIC.keys()
# )

# optimal_hyp, optimal_score = linear_regression_optimizer(vars_for_opt_df)

# %%
def opt_hyp_best_sample_method(
        val_res_df: pd.DataFrame,
        classification_response_variable: str,
        regression_response_variable: str,
        trial_fol_pat: Path, meta_run_numb: int,
        name_of_dataset: str, shall_refresh_samples: bool,
        hyp_dic: dict, num_of_epoch: int
) -> pd.DataFrame:
    """Finds the best sample in a validated meta-run

    Args:
        val_res_df (pd.DataFrame): _description_
        classification_response_variable (str): _description_
        regression_response_variable (str): _description_
        trial_fol_pat (Path): _description_
        meta_run_numb (int): _description_

    Returns:
        pd.DataFrame: _description_
    """
    val_res_df["cumulative_micro_run_time_s"] = val_res_df["micro_run_time_s"].cumsum()
    if classification_response_variable in val_res_df.columns:
        response_col_name = classification_response_variable
        best_row = val_res_df.loc[val_res_df[response_col_name].idxmax()]
    elif regression_response_variable in val_res_df.columns:
        response_col_name = regression_response_variable
        best_row = val_res_df.loc[val_res_df[response_col_name].idxmin()]
    best_row = best_row.to_frame().T
    best_row.index.name = "best_sample_exp_order"
    opt_output = test_opt_hyp(
        trial_fol_pat, name_of_dataset,
        shall_refresh_samples, best_row,
        num_of_epoch, hyp_dic
    )
    save_opt_results(
        opt_output, trial_fol_pat, meta_run_numb,
        "pick_best_sample"
    )
def optimize_hyperparameters(
        designs_dir_path: Path,
        list_of_selected_metaruns: list,
        path_to_trials_and_results: Path,
        cls_response_name: str,
        regr_response_name: str,
        dict_of_hyp: dict, epochs_num: int
):
    """Optimize the validated hyperparameters

    Args:
        designs_dir_path (Path): _description_
        list_of_selected_metaruns (list): _description_
        path_to_trials_and_results (Path): _description_
        cls_response_name (str): _description_
        regr_response_name (str): _description_
        dict_of_hyp (dict): _description_
        epochs_num (int): _description_
    """
    meta_exp_design = load_design("meta_experiment", designs_dir_path)
    for _, meta_row in meta_exp_design.iterrows():
        assign_heyperparameters(meta_row)
        meta_run_num = run
        # Check if the meta run is selected
        if list_of_selected_metaruns != "all" and meta_run_num not in list_of_selected_metaruns:
            continue
        # Check if the meta-run is validated
        if not osp.isfile(
            osp.join(path_to_trials_and_results, "validation", "metarun_%s.csv" % meta_run_num)
        ):
            logger.debug(
                "meta-run %s must be validated first.", meta_run_num
            )
            continue
        validated_run = load_validated_meta_run(
            meta_run_num, path_to_trials_and_results
        )
        # Method 1: Optimization by picking the best run
        # if osp.isfile(
        #     osp.join(
        #         path_to_trials_and_results,
        #         "hyp_opt", "pick_best_sample",
        #         "metarun_%s.csv" % meta_run_num
        #     )
        # ):
        #     continue
        opt_hyp_best_sample_method(
            validated_run, 
            cls_response_name,
            regr_response_name,
            path_to_trials_and_results, meta_run_num,
            case_study, refreshing_sampling,
            dict_of_hyp, epochs_num
        )

        # Method 2: This method uses linear regression to optimize hyperparameters
        if osp.isfile(
            osp.join(
                path_to_trials_and_results,
                "hyp_opt", "linear_regression",
                "metarun_%s.csv" % meta_run_num
            )
        ):
            continue
        opt_hyp_linear_regression(
            validated_run, dict_of_hyp,
            path_to_trials_and_results, meta_run_num,
        )
    for opt_dir in os.listdir(path_to_trials_and_results / Path("hyp_opt")):
        merge_metaruns(
            path_to_trials_and_results / Path("hyp_opt") / opt_dir,
            designs_dir_path
        )
        plot_interactions(path_to_trials_and_results / Path("hyp_opt") / opt_dir)

def opt_hyp_linear_regression(
        validated_experiment: pd.DataFrame, hyperparameter_dict: dict,
        path_to_tri_dir: Path, meta_reun_numbe: int,
):
    vars_for_opt_df = select_var_for_opt(validated_experiment, hyperparameter_dict)
    optimal_hyp, optimal_score = linear_regression_optimizer(vars_for_opt_df)
    save_opt_results(
        optimal_hyp, path_to_tri_dir, meta_reun_numbe,
        "linear_regression"
    )
    return optimal_hyp, optimal_score

optimize_hyperparameters(
    designs_dir, SELECTED_META_RUNS,
    trial_dir, CLASSIFICATION_RESPONSE,
    REGRESSION_RESPONSE, HYPERPARAMETER_DIC,
    EPOCHS
)

#%%