"""Runs the ARCH meta-experiment. Run from the repository root:

    uv run --group arch python benchmarks/arch/run_meta_experiment.py

Results go to output/<trial name>/.
"""
import logging
from pathlib import Path

from experiment import (
    get_repo_folders,
    log_trial_parameters,
    optimize_hyperparameters,
    record_trial_exp_designs,
    validate_hyperparameters,
)


def main():
    # Select meta runs to validate and optimize.
    # If it is set to "all", it will validate and optimzes all of them.
    # If set to a list of integers, it will go thorough all the meta-runs.
    # SELECTED_META_RUNS = "all"
    SELECTED_META_RUNS = [0, 7]
    TRIAL_NAME = Path("trial_2")
    CLASSIFICATION_RESPONSE = "accuracy"
    REGRESSION_RESPONSE = "mse"
    TRAIN_SIZE = 0.7
    EPOCHS = 2
    N_FOLDS = 3
    EAGER_MODE = False
    COMPILE_OPTIMIZER = False
    DO_EARLY_STOPPING = True
    SOLVER = 'Nelder-Mead'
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

    # Get paths to read datasets and save the results
    results_dir, datasets_json_path, \
        trial_dir, designs_dir = get_repo_folders(TRIAL_NAME, output_dir=Path("output"), designs_dir=Path("benchmarks/designs"))

    # Copy the designs in the trial folder for tracking
    record_trial_exp_designs(trial_dir, designs_dir)

    logger, handler = log_trial_parameters(
            trial_dir, TRIAL_NAME,
            TRAIN_SIZE, EPOCHS,
            N_FOLDS, EAGER_MODE,
            COMPILE_OPTIMIZER, DO_EARLY_STOPPING,
            HYPERPARAMETER_DIC, META_FACTOR_DIC,
            logging.DEBUG,
            SELECTED_META_RUNS
    )

    validate_hyperparameters(
        designs_dir, trial_dir,
        datasets_json_path, EPOCHS,
        N_FOLDS, EAGER_MODE,
        COMPILE_OPTIMIZER, DO_EARLY_STOPPING,
        SELECTED_META_RUNS
    )

    optimize_hyperparameters(
        designs_dir, SELECTED_META_RUNS,
        trial_dir, CLASSIFICATION_RESPONSE,
        REGRESSION_RESPONSE, HYPERPARAMETER_DIC,
        EPOCHS, SOLVER,
        logger,
    )


if __name__ == "__main__":
    main()
