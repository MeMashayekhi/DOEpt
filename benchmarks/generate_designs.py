"""Generates the experimental designs. Run from the repository root.

Design files that already exist are kept. CSV files are not stored in git, and run order and the
random design are random, so a fresh checkout gets different ones from those used in the paper.
"""
from pathlib import Path

from doept.designs import (
    generate_definitive_screening_design,
    generate_fractional_factorial_design,
    generate_full_factorial_design,
    generate_plackett_burman_design,
    generate_random_design,
)

DESIGN_DIR = Path("benchmarks/designs")


def main():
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
        design_dir=DESIGN_DIR,
        rewrite=False,
        shuffle=SHUFFLE,
        search_space=HYPERPARAMETER_DIC
    )

    generate_definitive_screening_design(
        design_dir=DESIGN_DIR,
        rewrite=False,
        shuffle=SHUFFLE,
        search_space=HYPERPARAMETER_DIC
    )

    generate_fractional_factorial_design(
        design_dir=DESIGN_DIR,
        rewrite=False,
        shuffle=SHUFFLE,
        search_space=HYPERPARAMETER_DIC,
        design_reduction=REDUCTION
    )

    generate_random_design(
        design_dir=DESIGN_DIR,
        rewrite=False,
        shuffle=SHUFFLE,
        search_space=HYPERPARAMETER_DIC,
        num_runs=RANDOM_DESIGN_LENGTH
    )

    generate_full_factorial_design(
        design_dir=DESIGN_DIR,
        rewrite=False,
        shuffle=SHUFFLE,
        search_space=HYPERPARAMETER_DIC
    )

    generate_full_factorial_design(
        design_dir=DESIGN_DIR,
        rewrite=False,
        shuffle=SHUFFLE,
        search_space=META_FACTOR_DIC,
        csv_name="meta_experiment.csv"
    )


if __name__ == "__main__":
    main()
