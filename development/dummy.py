#%%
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




#%%




#%%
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