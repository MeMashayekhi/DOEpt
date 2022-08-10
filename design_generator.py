#%%
import pandas as pd
from pyDOE2 import pbdesign, fullfact, ff2n
from pyDOE2 import gsd




from functions import random_design_generator

#%%
# Name of hyperparameters on the design table

hyperparamters_dic = {"hidden_layers":[1,11], "batch_size":[32,257],
                      "learning_rate":[0.0001, 0.6],"dropout_rate":[0, 0.5],
                      "neurons":[50,201], "activation_first":['relu', 'tanh'],
                       "activation":['relu', 'tanh'], "optimizer":["Adam", 'SGD']}


meta_factors_dic = {"case_study":['balance_scale','banknote_authentication', 'blood_transformation',
                                 'climate', 'contraceptive_method_choice', 'electricity_grid_stability',
                                 'letter_recognition', 'magic_gamma_telescope', 'parkinsons_telemonitoring',
                                 'red_wine_quality', 'seeds', 'spambase', 'wall_following_robot',
                                 'white_wine_quality', 'wholesale_customers'], 
                   "experimental_design":["plackett_burman","fractional_factorial_v",
                                          "random", "full_factorial"],
                   "sampling_method":["constant", "refreshing"]}


#%%
# # Generate random design

# # The number of runs in the random design
# random_design_length = 256  

# # Generate an empty list for the design
# random_design = []  

# # Generate the design
# for i in range(random_design_length):
#     random_design.append(random_design_generator(hyperparamters_dic["hidden_layers"], hyperparamters_dic["batch_size"],
#                                                  hyperparamters_dic["learning_rate"], hyperparamters_dic["dropout_rate"], 
#                                                  hyperparamters_dic["neurons"], hyperparamters_dic["activation_first"],
#                                                  hyperparamters_dic["activation"], hyperparamters_dic["optimizer"]))

# # converting the design from a list to a dataframe object 
# #(dataframes are easily converted to csv)
# random_design_df = pd.DataFrame(random_design)  

# # CSV fil name and path
# random_design_csv_name = 'designs/random_design.csv'

# # Convert to CSV and save
# random_design_df.to_csv(random_design_csv_name, header=list(hyperparamters_dic.keys()), index=False)


#%%
# # Generate Plackett-Burman design with 8 hyperparameters
# # This function generates -1 and 1 which need to be converted to the 
# # levels of hyperparamters
# pb_design = pbdesign(len(hyperparamters_dic.keys()))

# # Convert the design to a list object
# plackett_burman_design = pb_design.tolist()


# # Convert -1 and 1 to hyperparameter levels
# for i in range(len(plackett_burman_design)):
#     for j in range(len(hyperparamters_dic.keys())):
#         if plackett_burman_design[i][j]==-1:
#             plackett_burman_design[i][j]= hyperparamters_dic[list(hyperparamters_dic.keys())[j]][0]
#         elif plackett_burman_design[i][j]==1:
#             if list(hyperparamters_dic.keys())[j] =="hidden_layers" or \
#                 list(hyperparamters_dic.keys())[j] =="batch_size" or \
#                     list(hyperparamters_dic.keys())[j] =="neurons" :
#                 plackett_burman_design[i][j]= hyperparamters_dic[list(hyperparamters_dic.keys())[j]][1]-1
#             else:
#                 plackett_burman_design[i][j]= hyperparamters_dic[list(hyperparamters_dic.keys())[j]][1]


# # converting the design from a list to a dataframe object 
# #(dataframes are easily converted to csv)
# plackett_burman_design_df = pd.DataFrame(plackett_burman_design)  

# # CSV fil name and path
# random_design_csv_name = 'designs/plackett_burman_design.csv'

# # Convert to CSV and save
# plackett_burman_design_df.to_csv(random_design_csv_name, header=list(hyperparamters_dic.keys()), index=False)



#%%
# # Generate fractional factorial design resolution V with 8 hyperparameters
# # This function generates -1 and 1 which need to be converted to the 
# # levels of hyperparamters
# # We generate a full factorial design, then reduce it by 4 since resolution V
# # requires 2 folds
# ffv_design = gsd(levels = [2, 2, 2, 2, 2, 2, 2, 2], reduction = 4)  

# # Convert the design to a list object
# fractional_factorial_design = ffv_design.tolist()


# # Convert -1 and 1 to hyperparameter levels
# for i in range(len(fractional_factorial_design)):
#     for j in range(len(hyperparamters_dic.keys())):
#         if fractional_factorial_design[i][j]==0:
#             fractional_factorial_design[i][j]= hyperparamters_dic[list(hyperparamters_dic.keys())[j]][0]
#         elif fractional_factorial_design[i][j]==1:
#             if list(hyperparamters_dic.keys())[j] =="hidden_layers" or \
#                 list(hyperparamters_dic.keys())[j] =="batch_size" or \
#                     list(hyperparamters_dic.keys())[j] =="neurons" :
#                 fractional_factorial_design[i][j]= hyperparamters_dic[list(hyperparamters_dic.keys())[j]][1]-1
#             else:
#                 fractional_factorial_design[i][j]= hyperparamters_dic[list(hyperparamters_dic.keys())[j]][1]


# # converting the design from a list to a dataframe object 
# #(dataframes are easily converted to csv)
# fractional_factorial_design_df = pd.DataFrame(fractional_factorial_design)  

# # CSV fil name and path
# fractional_factorial_design_csv_name = 'designs/fractional_factorial_design.csv'

# # Convert to CSV and save
# fractional_factorial_design_df.to_csv(fractional_factorial_design_csv_name, header=list(hyperparamters_dic.keys()), index=False)



#%%
# # Generate full factorial design  with 8 hyperparameters
# # This function generates -1 and 1 which need to be converted to the 
# # levels of hyperparamters
# ff_design = fullfact([2, 2, 2, 2, 2, 2, 2, 2])

# # Convert the design to a list object
# full_factorial_design = ff_design.tolist()


# # Convert -1 and 1 to hyperparameter levels
# for i in range(len(full_factorial_design)):
#     for j in range(len(hyperparamters_dic.keys())):
#         if full_factorial_design[i][j]==0:
#             full_factorial_design[i][j]= hyperparamters_dic[list(hyperparamters_dic.keys())[j]][0]
#         elif full_factorial_design[i][j]==1:
#             if list(hyperparamters_dic.keys())[j] =="hidden_layers" or \
#                 list(hyperparamters_dic.keys())[j] =="batch_size" or \
#                     list(hyperparamters_dic.keys())[j] =="neurons" :
#                 full_factorial_design[i][j]= hyperparamters_dic[list(hyperparamters_dic.keys())[j]][1]-1
#             else:
#                 full_factorial_design[i][j]= hyperparamters_dic[list(hyperparamters_dic.keys())[j]][1]


# # converting the design from a list to a dataframe object 
# #(dataframes are easily converted to csv)
# full_factorial_design_df = pd.DataFrame(full_factorial_design)  

# # CSV fil name and path
# full_factorial_design_csv_name = 'designs/full_factorial_design.csv'

# # Convert to CSV and save
# full_factorial_design_df.to_csv(full_factorial_design_csv_name, header=list(hyperparamters_dic.keys()), index=False)



#%%
# Generate full factorial design  for the meta-experiment
# This function generates -1 and 1 which need to be converted to the 
# levels of hyperparamters
me_design = fullfact([15, 4, 2])

# Convert the design to a list object
meta_experiment_runs = me_design.tolist()



# Convert -1 and 1 to hyperparameter levels
meta_experiment_design =[]

for run in meta_experiment_runs:
    meta_experiment_design.append([meta_factors_dic["case_study"][int(run[0])], 
                                   meta_factors_dic["experimental_design"][int(run[1])],
                                   meta_factors_dic["sampling_method"][int(run[2])]])


# converting the design from a list to a dataframe object 
#(dataframes are easily converted to csv)
meta_experiment_design_df = pd.DataFrame(meta_experiment_design)  


# CSV fil name and path
meta_experiment_design_csv_name = 'designs/meta_experiment_design.csv'

# Convert to CSV and save
meta_experiment_design_df.to_csv(meta_experiment_design_csv_name, header=list(meta_factors_dic.keys()), index=False)

#%%