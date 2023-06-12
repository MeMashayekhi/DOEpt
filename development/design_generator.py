#%%
# This script generated the designs and saves them in CSV format
# 
import pandas as pd
from pyDOE2 import pbdesign, fullfact, ff2n
from pyDOE2 import gsd
from pathlib import Path
import os
import random

REPO_PATH = Path(os.path.abspath('..'))
DESIGN_DIR = REPO_PATH / Path("designs")
SHUFFLE = True
RANDOM_DESIGN_LENGTH = 64

# Name of hyperparameters on the design table

HYPERPARAMETER_DIC = {"hidden_layers":[1,11], "batch_size":[32,257],
                      "learning_rate":[0.0001, 0.6],"dropout_rate":[0, 0.5],
                      "neurons":[50,201], "activation_first":['relu', 'tanh'],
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

def random_design_generator(hidden_layers_range, batch_size_range,learning_rate_range,
                    dropout_rate_range, neurons_range, activation_first_range,
                    activation_range, optimizer_range): 
  """Uniformly samples a solution from the whole search space of hyperparameters.

  Args:
      hidden_layers_range (list of integers): Upper and lower bounds of the range.
      batch_size_range (list of integers): Upper and lower bounds of the range.
      learning_rate_range (list of integers): Upper and lower bounds of the range.
      dropout_rate_range (list of integers): Upper and lower bounds of the range.
      neurons_first_range (list of integers): Upper and lower bounds of the range.
      neurons (list of integers): Upper and lower bounds of the range.
      activation_first_range (list of strings): List of all the possible strings.
      optimizer_range (list of strings): List of all the possible strings.

  Returns:
      List: A set of values for hyperparamters.
  """
  return [int(random.randrange(hidden_layers_range[0],hidden_layers_range[1])), 
            int(random.randrange(batch_size_range[0],batch_size_range[1])),
            float(random.uniform(learning_rate_range[0], learning_rate_range[1])),
            float(random.uniform(dropout_rate_range[0], dropout_rate_range[1])),
            int(random.randrange(neurons_range[0],neurons_range[1])), 
            str(random.choice(activation_first_range)), 
            str(random.choice(activation_range)),
            str(random.choice(optimizer_range))]

#%%
if __name__ == "__main__":
                                                    #### Plackett-Burman Design #####
    # This function generates -1 and 1 which need to be converted to the 
    # levels of hyperparamters
    pb_design = pbdesign(len(HYPERPARAMETER_DIC.keys()))

    # Convert the design to a list object
    plackett_burman_design = pb_design.tolist()

    # Convert -1 and 1 to hyperparameter levels
    for i in range(len(plackett_burman_design)):
        for j in range(len(HYPERPARAMETER_DIC.keys())):
            if plackett_burman_design[i][j]==-1:
                plackett_burman_design[i][j]= HYPERPARAMETER_DIC[list(HYPERPARAMETER_DIC.keys())[j]][0]
            elif plackett_burman_design[i][j]==1:
                if list(HYPERPARAMETER_DIC.keys())[j] =="hidden_layers" or \
                    list(HYPERPARAMETER_DIC.keys())[j] =="batch_size" or \
                        list(HYPERPARAMETER_DIC.keys())[j] =="neurons" :
                    plackett_burman_design[i][j]= HYPERPARAMETER_DIC[list(HYPERPARAMETER_DIC.keys())[j]][1]-1
                else:
                    plackett_burman_design[i][j]= HYPERPARAMETER_DIC[list(HYPERPARAMETER_DIC.keys())[j]][1]

    # converting the design from a list to a dataframe object 
    #(dataframes are easily converted to csv)
    plackett_burman_design_df = pd.DataFrame(plackett_burman_design)  

    # Shuffle the design
    if SHUFFLE: 
        plackett_burman_design_df = plackett_burman_design_df.sample(frac=1)

    # CSV fil name and path
    plackett_burman_design_path = DESIGN_DIR / Path(r'plackett_burman_design.csv')

    # Convert to CSV and save
    plackett_burman_design_df.to_csv(plackett_burman_design_path, header=list(HYPERPARAMETER_DIC.keys()), index=False)


                                        #### Definitive Screening Design #####
    # This function generates -1 and 1 which need to be converted to the 
    # levels of hyperparamters
    dsd_design = pbdesign(len(HYPERPARAMETER_DIC.keys()))

    # Convert the design to a list object
    definitive_screening_design = dsd_design.tolist()

    # Convert -1 and 1 to hyperparameter levels
    for i in range(len(definitive_screening_design)):
        for j in range(len(HYPERPARAMETER_DIC.keys())):
            if definitive_screening_design[i][j]==-1:
                definitive_screening_design[i][j]= HYPERPARAMETER_DIC[list(HYPERPARAMETER_DIC.keys())[j]][0]
            elif definitive_screening_design[i][j]==1:
                if list(HYPERPARAMETER_DIC.keys())[j] =="hidden_layers" or \
                    list(HYPERPARAMETER_DIC.keys())[j] =="batch_size" or \
                        list(HYPERPARAMETER_DIC.keys())[j] =="neurons" :
                    definitive_screening_design[i][j]= HYPERPARAMETER_DIC[list(HYPERPARAMETER_DIC.keys())[j]][1]-1
                else:
                    definitive_screening_design[i][j]= HYPERPARAMETER_DIC[list(HYPERPARAMETER_DIC.keys())[j]][1]

    # converting the design from a list to a dataframe object 
    #(dataframes are easily converted to csv)
    definitive_screening_design_df = pd.DataFrame(definitive_screening_design)

    # Shuffle the design 
    if SHUFFLE:
        definitive_screening_design_df = definitive_screening_design_df.sample(frac=1)

    # CSV fil name and path
    definitive_screening_design_path = DESIGN_DIR / Path(r'definitive_screening_design.csv')

    # Convert to CSV and save
    definitive_screening_design_df.to_csv(definitive_screening_design_path, header=list(HYPERPARAMETER_DIC.keys()), index=False)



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
    fractional_factorial_design_path = DESIGN_DIR / Path(r'fractional_factorial_design.csv')

    # Convert to CSV and save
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
    full_factorial_design_path = DESIGN_DIR / Path(r'full_factorial_design.csv')

    # Convert to CSV and save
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
    meta_experiment_design_path = DESIGN_DIR / Path(r'meta_experiment_design.csv')

    # Convert to CSV and save
    meta_experiment_design_df.to_csv(meta_experiment_design_path, header=list(META_FACTOR_DIC.keys()), index=False)

