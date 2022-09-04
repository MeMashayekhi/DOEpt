#%%
# Importing Necessary packages
import numpy as np
import pandas as pd
import os
from numpy import mean
import time
from numpy import std
from numpy import arange
from sklearn.model_selection import train_test_split

# from matplotlib import pyplot
# from sklearn.model_selection import KFold
# from keras.datasets import mnist
# from keras.utils import to_categorical
# from keras.models import Sequential
# from keras.layers import Conv2D
# from keras.layers import MaxPooling2D
# from keras.layers import Dense
# from keras.layers import Dropout
# from keras.layers import Flatten
# from keras.optimizers import Adadelta, SGD, Adam
# from sklearn.metrics import confusion_matrix, classification_report, accuracy_score,precision_score, recall_score
# from keras.utils import to_categorical


#%%
# Import functions
from functions import define_DL_model
from functions import crossvalidatioçn_for_DL_model
from functions import save_training_test_splist
from functions import get_dataset_info
from functions import prepare_dataset
from functions import get_constant_training_sample


#%%
# datasets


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


# paths to load the experimental designs
ffv_design_path = "designs/fractional_factorial_design.csv" # Fractional factorial resolution V design
ff_design_path = "designs/full_factorial_design.csv"        # Full factorial design
pb_design_path = "designs/plackett_burman_design.csv"       # Placett-Burman design
random_design_path = "designs/random_design.csv"            # Random design
meta_experiment_path = "designs/meta_experiment_design.csv" # The meta-experiment which is a full factorial design


# experimental_runs = pd.read_csv(experimental_runs_path)


# output_csv_name='fractional_factorial_resIV_42run_3fold_spambase.csv'
DOE_results_header=['runs', 'cvscores','mean_loss', 'loss_cv_std', 'computational_time']

# hyperparameters = list(experimental_runs.columns.values)
meta_factors_name = list(meta_factors_dic.keys())


#%%
# List of hyperparameters
# n_features = 100
# activation_first = 'relu'
# neurons = 50
# hidden_layers = 1
# activation = 'relu'
# dropout_rate=0
# optimizer = 'Adam'
# learning_rate=0.0447
# batch_size=64
# epochs=10


# Other hyperparameters
# loss_function='categorical_crossentropy'
# metrics=['accuracy']
random_state = 7
random_state_test_split = 3
n_folds = 3
test_size = 0.3
n_features = 100
epochs = 10

# list of factors for the meta experiment
# experimental_design = "Definitive Screening"
# case_study = "Spambase"
# sampling_method = "Random"




#%%
# Load the meta-experiment design
meta_experiment_runs = pd.read_csv(meta_experiment_path)

# loop to go through every meta-run
# for k in range(meta_experiment_runs.shape[0]):
for k in range(0,1):
    print('Starting meta run{}'.format(k+1))


    meta_run = list(meta_experiment_runs.iloc[k, :])
  
    # Assigning values of the experimental_run meta-factors based in meta_run k
    for r in range(len(meta_run)):
       
        if meta_factors_name[r] == 'experimental_design':
            experimental_design = meta_run[r]
        elif meta_factors_name[r] == 'case_study':
            case_study = meta_run[r]
        elif meta_factors_name[r] == 'sampling_method':
            sampling_method = meta_run[r]
    
    print("meta run{} = [{},{},{}]".format(k+1, experimental_design, case_study, sampling_method))
    
    # Loading the experimental_run design
    if experimental_design == "fractional_factorial_v":
        experimental_runs = pd.read_csv(ffv_design_path)
        hyp_names = list(experimental_runs.columns.values)

    elif experimental_design == "full_factorial":
        experimental_runs = pd.read_csv(ff_design_path)
        hyp_names = list(experimental_runs.columns.values)

    elif experimental_design == "plackett_burman":
        experimental_runs = pd.read_csv(pb_design_path)
        hyp_names = list(experimental_runs.columns.values)

    elif experimental_design == "random":
        experimental_runs = pd.read_csv(random_design_path)
        hyp_names = list(experimental_runs.columns.values)
  
    print("{} runs in meta run {}".format( experimental_runs.shape[0], k+1))


    # Load the information about the dataset
    dataset_file_path, dataset_column_names, datset_header, \
            dataset_index_col, skiprows, decimal, sep, target_column_name, \
            input_dimension, output_dimension, drop_column, redundant_columns, \
            do_onehot_encoding, is_regression = get_dataset_info(case_study)


    # Clarify the features and the response for the dataset problem
    X, y = prepare_dataset(dataset_file_path, dataset_column_names, datset_header,
            dataset_index_col, skiprows, decimal, sep, target_column_name,
            drop_column, is_regression, redundant_columns,
            do_onehot_encoding)

    
    # Sample the training set based on the sampling strategy
    if sampling_method == "constant":
        X_train, X_test, y_train, y_test = get_constant_training_sample(X, y, test_size)

    elif sampling_method == "refreshing":
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=random_state)
  
    doe_run_results = []

    # Start runs in the meta-run k
    for i in range(experimental_runs.shape[0]):
        
        run_start_time = time.time()
        run = list(experimental_runs.iloc[i, :])
        
        for j in range(len(hyp_names)):
            globals()[hyp_names[j]]=run[j]
           
       
        validation_losses, validation_metrics = crossvalidatioçn_for_DL_model(n_features, input_dimension, activation_first,
                                  neurons, activation,hidden_layers, dropout_rate,
                                  output_dimension, learning_rate, is_regression, optimizer,
                                  X_train, y_train, epochs, batch_size, random_state, n_folds)
                                               
        duration_of_the_last_of_the_run = time.time() - run_start_time
        doe_run_results.append([run,
                                           validation_losses, np.mean(validation_losses),np.std(validation_losses),
                                           validation_metrics, np.mean(validation_metrics),np.std(validation_metrics),
                                           duration_of_the_last_of_the_run])
    DOE_results_header=['runs', 'cv_losses','mean_loss', 'loss_cv_std',
                                       'cv_metric','mean_metric', 'metric_cv_std',
                                        'computational_time']

    # Convert the results of meta_run k to a dataframe
    end_results = pd.DataFrame(doe_run_results)
    meta_runs_path = "results/meta_runs"

    # create a path to save the files if it does not exist
    if not os.path.exists(meta_runs_path):
        os.makedirs(meta_runs_path)
        print("{} was created".format(meta_runs_path))

    output_csv_name = 'results/meta_runs/meta_run_{}_{}_{}_{}.csv'.format(k+1, experimental_design,
                                                                    case_study, sampling_method)
    end_results.to_csv(output_csv_name, header=DOE_results_header)


print(" The meta experiment is done, and the response estimates are stored")

    


    
#%%

#     X = np.load("Datasets/X_tran&validation_{}.npy".format(Case_Study))
#     y = np.load("Datasets/y_tran&validation_{}.npy".format(Case_Study))
    
#     print("X sahpe and y shape =",[X.shape,y.shape])
#     input_dimension = X.shape[1]
#     output_dimension = y.shape[1]
#     print("input_dimension and output_dimension =",[input_dimension,output_dimension])
#     X_train_fixed, X_test_fixed, y_train_fixed, y_test_fixed = train_test_split(X, y, 
#                                                                                 test_size=0.3, 
#                                                                                 random_state=random_state)

#     fixed_folds = []
#     kfold = KFold(n_folds, shuffle=True, random_state=random_state)
    
#     for train_ix, test_ix in kfold.split(X):
#         cv_trainX, cv_trainY, cv_testX, cv_testY = X[train_ix], y[train_ix], X[test_ix], y[test_ix]
#         print(cv_trainX.shape, cv_trainY.shape, cv_testX.shape, cv_testY.shape)
#         fixed_folds.append([cv_trainX, cv_trainY, cv_testX, cv_testY])
      
            
#     for train_ix, test_ix in kfold.split(X):
#         cv_trainX, cv_trainY, cv_testX, cv_testY = X[train_ix], y[train_ix], X[test_ix], y[test_ix]
#         print('shape of folds', cv_trainX.shape, cv_trainY.shape, cv_testX.shape, cv_testY.shape)
#         fixed_folds.append([cv_trainX, cv_trainY, cv_testX, cv_testY])
        
        
#     doe_run_results = []


#     for i in range(experimental_runs.shape[0]):
        

#         run_start_time = time.time()
#         run = list(experimental_runs.iloc[i, :])
        
#         for j in range(len(hyp_names)):
#             globals()[hyp_names[j]]=run[j]
        
#         if Sampling == "Random":
#             if Cross_Validation == "k-fold": 
#                 print("{} run {} in metarun {} started with random sampling & k-fold".format(Method, i+1, k+1))
#                 cvscores, _ = crossvalidatioçn_for_DL_model(n_features, input_dimension, activation_first,
#                                   neurons, activation,hidden_layers, dropout_rate,
#                                   output_dimension, learning_rate, optimizer,
#                                   X, y, epochs, batch_size, random_state, n_folds)
                                               
#                 duration_of_the_last_of_the_run = time.time() - run_start_time
#                 doe_run_results.append([run,
#                                            cvscores, np.mean(cvscores),np.std(cvscores),
#                                            duration_of_the_last_of_the_run])
#                 DOE_results_header=['runs', 'cvscores','mean_acc', 'acc_cv_std', 'computational_time']
    
#             elif Cross_Validation == "Fixed": 
#                 print("{} run {} in metarun {} started with random sampling & no k-fold".format(Method, i+1, k+1))
#                 X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=random_state)
#                 DL_Model = define_DL_model(n_features, input_dimension, activation_first,
#                     neurons, activation,hidden_layers, dropout_rate,
#                     output_dimension, learning_rate, optimizer)
  
#                 DL_Model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)

#                 score, acc = DL_Model.evaluate(X_test, y_test,
#                             batch_size=batch_size)
      
#                 duration_of_the_last_of_the_run = time.time() - run_start_time
#                 doe_run_results.append([run, acc,
#                                                duration_of_the_last_of_the_run])
#                 DOE_results_header=['runs', 'accuracy','computational_time']
    
#         if Sampling == "Fixed":
#             if Cross_Validation == "k-fold": 
#                 print("{} run {} in metarun {} started with fixed sampling & k-fold".format(Method, i+1, k+1))
#                 print("input_dimension and output_dimension =",[input_dimension,output_dimension])

#                 model = define_DL_model(n_features, input_dimension, activation_first,
#                     neurons, activation,hidden_layers, dropout_rate,
#                     output_dimension, learning_rate, optimizer)
#                 cvscores, training_scores = list(), list()
    
#                 for ix in range(len(fixed_folds)):
#                     cv_trainX, cv_trainY, cv_testX, cv_testY = fixed_folds[ix][0], fixed_folds[ix][1], fixed_folds[ix][2], fixed_folds[ix][3]


#                     history = model.fit(cv_trainX, cv_trainY, epochs=epochs, batch_size=batch_size, validation_data=(cv_testX, cv_testY),                               verbose=0)
#                     _, modle_metric = model.evaluate(cv_testX, cv_testY, verbose=0)
#                     print('> %.3f' % (modle_metric * 100.0))
#                     cvscores.append(modle_metric)
#                     training_scores.append(history)
                                               
#                 duration_of_the_last_of_the_run = time.time() - run_start_time
#                 doe_run_results.append([run,
#                                            cvscores, np.mean(cvscores),np.std(cvscores),
#                                            duration_of_the_last_of_the_run])
#                 DOE_results_header=['runs', 'cvscores','mean_acc', 'acc_cv_std', 'computational_time']
    
#             elif Cross_Validation == "Fixed":
#                 print("{} run {} in metarun {} started with fixed sampling & no k-fold".format(Method, i+1, k+1))

     
#                 DL_Model = define_DL_model(n_features, input_dimension, activation_first,
#                     neurons, activation,hidden_layers, dropout_rate,
#                     output_dimension, learning_rate, optimizer)
  
#                 DL_Model.fit(X_train_fixed, y_train_fixed, epochs=epochs, batch_size=batch_size, verbose=0)

#                 score, acc = DL_Model.evaluate(X_test_fixed, y_test_fixed,
#                             batch_size=batch_size)
      
#                 duration_of_the_last_of_the_run = time.time() - run_start_time
#                 doe_run_results.append([run, acc,
#                                                duration_of_the_last_of_the_run])
#                 DOE_results_header=['runs', 'accuracy','computational_time']
    
    
#     end_results = pd.DataFrame(doe_run_results)
#     output_csv_name = 'Results/meta_run_{}_{}_{}_{}_{}.csv'.format(k+1, Method, Case_Study,
#                                                               Cross_Validation, Sampling)
#     end_results.to_csv(output_csv_name, header=DOE_results_header)
# print(" The meta experiment is done, and the response estimates are stored")


#%%





















#%%
# dataset_name = 'climate'


# dataset_file_path, dataset_column_names, datset_header, \
#          dataset_index_col, skiprows, decimal, sep, target_column_name, \
#          input_dimension, output_dimension, drop_column, redundant_columns, \
#          do_onehot_encoding, is_regression = get_dataset_info(dataset_name)

#%%
# X, y = prepare_dataset(dataset_file_path, dataset_column_names, datset_header,
#          dataset_index_col, skiprows, decimal, sep, target_column_name,
#          drop_column, is_regression, redundant_columns,
#          do_onehot_encoding)
# print(X.shape, y.shape)

#%%


# train_end_ix = int(X.shape[0]*0.7)
# X_train, y_train = X[:train_end_ix], y[:train_end_ix]
# X_test, y_test = X[train_end_ix:], y[train_end_ix:]
# print(X_test.shape, y_test.shape)




#%%
# Split datasets to training-validation and test, then save them
# for data_set in meta_factors_dic["case_study"]:
#     dataset_name = data_set
#     dataset_file_path, dataset_column_names, datset_header, \
#     dataset_index_col, skiprows, decimal, sep, target_column_name, \
#     input_dimension, output_dimension, drop_column, redundant_columns, \
#     do_onehot_encoding = get_dataset_info(dataset_name)
    
#     X_train, X_test, y_train, y_test = prepare_dataset(dataset_file_path, dataset_column_names, datset_header,
#          dataset_index_col, skiprows, decimal, sep, target_column_name,
#          drop_column, redundant_columns,
#          do_onehot_encoding, test_size, random_state_test_split)
    
#     save_training_test_splist(X_train, X_test, y_train, y_test, dataset_name)



#%%
# X = np.load("Datasets/X_tran&validation_{}.npy".format(Case_Study))
# y = np.load("Datasets/y_tran&validation_{}.npy".format(Case_Study))
# print("X sahpe and y shape =",[X.shape,y.shape])
# input_dimension = X.shape[1]
# output_dimension = y.shape[1]


#%%
# kfold = KFold(n_folds, shuffle=True, random_state=random_state)

# fixed_folds = []

# for train_ix, test_ix in kfold.split(X):
#     cv_trainX, cv_trainY, cv_testX, cv_testY = X[train_ix], y[train_ix], X[test_ix], y[test_ix]
#     print(cv_trainX.shape, cv_trainY.shape, cv_testX.shape, cv_testY.shape)
#     fixed_folds.append([cv_trainX, cv_trainY, cv_testX, cv_testY])



#%%
# model = define_DL_model(n_features, input_dimension, activation_first,
#                     neurons, activation,hidden_layers, dropout_rate,
#                     output_dimension, learning_rate, optimizer)
# cvscores, training_scores = list(), list()
    
# for ix in range(len(fixed_folds)):
#     cv_trainX, cv_trainY, cv_testX, cv_testY = fixed_folds[ix][0], fixed_folds[ix][1], fixed_folds[ix][2], fixed_folds[ix][3]
#     history = model.fit(cv_trainX, cv_trainY, epochs=epochs, batch_size=batch_size, validation_data=(cv_testX, cv_testY),                               verbose=0)
#     _, modle_metric = model.evaluate(cv_testX, cv_testY, verbose=0)
#     print('> %.3f' % (modle_metric * 100.0))
#     cvscores.append(modle_metric)
#     training_scores.append(history)


#%%
# This is the old meta experiment
# meta_experiment_runs = meta_experiment_runs
# for k in range(meta_experiment_runs.shape[0]):

#   print('Starting meta run{}'.format(k+1))
#   meta_run = list(meta_experiment_runs.iloc[k, :])
  
#   for r in range(len(meta_run)):
       
#     if meta_experiment_hyperparameters[r] == 'Method':
#           Method = meta_run[r]
#     elif meta_experiment_hyperparameters[r] == 'Case_Study':
#           Case_Study = meta_run[r]
#     elif meta_experiment_hyperparameters[r] == 'Cross_Validation':
#           Cross_Validation = meta_run[r]
#     elif meta_experiment_hyperparameters[r] == 'Sampling':
#           Sampling = meta_run[r]
  
#   if Method == "Definitive Screening":
#     experimental_runs_path = "Designs/definitive_screening.csv"
#     experimental_runs = pd.read_csv(experimental_runs_path)
#     hyperparameters = list(experimental_runs.columns.values)
#     output_csv_name='Results/run_{}_{}_{}.csv'.format(k+1, Method, Case_Study)

#   elif Method == "Grid Search 5 Factors":
#     experimental_runs_path = "Designs/full_factorial_5_factors.csv"
#     experimental_runs = pd.read_csv(experimental_runs_path)
#     hyperparameters = list(experimental_runs.columns.values)
#     output_csv_name='Results/run_{}_{}_{}.csv'.format(k+1, Method, Case_Study)

#   elif Method == "Grid Search 8 Factors":
#     experimental_runs_path = "Designs/full_factorial_8_factors.csv"
#     experimental_runs = pd.read_csv(experimental_runs_path)
#     hyperparameters = list(experimental_runs.columns.values)
#     output_csv_name='Results/run_{}_{}_{}.csv'.format(k+1, Method, Case_Study)

#   elif Method == "Resolution V":
#     experimental_runs_path = "Designs/fractional_factorial_resolution_V.csv"
#     experimental_runs = pd.read_csv(experimental_runs_path)
#     hyperparameters = list(experimental_runs.columns.values)
#     output_csv_name='Results/run_{}_{}_{}.csv'.format(k+1, Method, Case_Study)
  
#   print("number of runs:", experimental_runs.shape[0])
  
#   if Case_Study == "Magic Gamma Telescope":
#     if Sampling == "Random":
      
#       dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/magic/magic04.data'
#       dataset_column_names = [str(x) for x in range(10 + 1)]
#       datset_header = None
#       dataset_index_col = None
#       skiprows = None
#       decimal =  '.'
#       sep= ","
#       target_column_name = ['10']
#       input_dimension = 10
#       output_dimension = 2
#       drop_column = False
#       redundant_columns = []
#       do_onehot_encoding = True
        
#       df = pd.read_csv(dataset_file_path,
#                        header = datset_header, names=dataset_column_names,
#                        index_col=dataset_index_col, decimal = decimal,
#                        skiprows=skiprows, sep=sep)


#       if drop_column == True:
#         for i in redundant_columns:
#           df.drop(i, inplace=True, axis=1)

#       i = 0
#       class_to_int = {}
#       for name, group in df.groupby(target_column_name):
#         class_to_int[name] = i
#         i +=1
#       df[target_column_name[0]].replace(class_to_int, inplace=True)

#       predictors = list(set(list(df.columns))-set(target_column_name))
#       df[predictors]=(df[predictors] - df[predictors].min())/(df[predictors].max()- df[predictors].min())
#       X = df[predictors].values
#       y = df[target_column_name].values
#       X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=1500, random_state=random_state)
#       np.save("Datasets/run{}_X_tran&validation_{}.npy".format(k+1, Case_Study), X_train)
#       np.save("Datasets/run{}_y_tran&validation_{}.npy".format(k+1, Case_Study), y_train)
#       np.save("Datasets/run{}_X_test_{}.npy".format(k+1, Case_Study), X_test)
#       np.save("Datasets/run{}_y_test_{}.npy".format(k+1, Case_Study), y_test)
#       X = X_train 
#       y = y_train 


#     elif Sampling == "Fixed":
#       X = np.load(gamma_training_validation_features_path)
#       y = np.load(gamma_training_validation_response_path)
    
   
#     y = to_categorical(y)


#   elif Case_Study == "Spambase":
#     if Sampling == "Random":
      
#       dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/spambase/spambase.data'
#       dataset_column_names = [str(x) for x in range(57 + 1)]
#       datset_header = None
#       dataset_index_col = None
#       skiprows = None
#       decimal =  '.'
#       sep= ","
#       target_column_name = ['57']
#       input_dimension = 57
#       output_dimension = 2
#       drop_column = False
#       redundant_columns = []
#       do_onehot_encoding = True
      
#       df = pd.read_csv(dataset_file_path,
#                        header = datset_header, names=dataset_column_names,
#                        index_col=dataset_index_col, decimal = decimal,
#                        skiprows=skiprows, sep=sep)


#       if drop_column == True:
#         for i in redundant_columns:
#           df.drop(i, inplace=True, axis=1)

#       i = 0
#       class_to_int = {}
#       for name, group in df.groupby(target_column_name):
#         class_to_int[name] = i
#         i +=1
#       df[target_column_name[0]].replace(class_to_int, inplace=True)

#       predictors = list(set(list(df.columns))-set(target_column_name))
#       df[predictors]=(df[predictors] - df[predictors].min())/(df[predictors].max()- df[predictors].min())
#       X = df[predictors].values
#       y = df[target_column_name].values
#       X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=1500, random_state=random_state)
#       np.save("Datasets/run{}_X_tran&validation_{}.npy".format(k+1, Case_Study), X_train)
#       np.save("Datasets/run{}_y_tran&validation_{}.npy".format(k+1, Case_Study), y_train)
#       np.save("Datasets/run{}_X_test_{}.npy".format(k+1, Case_Study), X_test)
#       np.save("Datasets/run{}_y_test_{}.npy".format(k+1, Case_Study), y_test)
#       X = X_train 
#       y = y_train 

#     elif Sampling == "Fixed":
#       X = np.load(spambase_training_validation_features_path)
#       y = np.load(spambase_training_validation_response_path)

#     y = to_categorical(y)
  

#   doe_run_results_for_3fold_random = []
#   for i in range(experimental_runs.shape[0]):
    
#     run_start_time = time.time()
#     run = list(experimental_runs.iloc[i, :])
#     for j in range(len(run)):

#       if hyperparameters[j] == 'n_features':
#         n_features = int(run[j])
      
#       elif hyperparameters[j] == 'activation_first':
#         activation_first = run[j]

#       elif hyperparameters[j] == 'neurons':
#         neurons = int(run[j])
      
#       elif hyperparameters[j] == 'hidden_layers':
#         hidden_layers = int(run[j])
            
#       elif hyperparameters[j] == 'activation':
#         activation = run[j]

#       elif hyperparameters[j] == 'dropout_rate':
#         dropout_rate = run[j]

      
#       elif hyperparameters[j] == 'optimizer':
#         optimizer = run[j]

#       elif hyperparameters[j] == 'learning_rate':
#         learning_rate = run[j]

#       elif hyperparameters[j] == 'batch_size':
#         batch_size = int(run[j])

#       elif hyperparameters[j] == 'epochs':
#         epochs = int(run[j])

        

#     if Cross_Validation == "k-fold": 
    
#       cvscores, _ = crossvalidatioçn_for_DL_model(n_features, input_dimension, activation_first,
#                                   neurons, activation,hidden_layers, dropout_rate,
#                                   output_dimension, learning_rate, optimizer,
#                                   X, y, epochs, batch_size, random_state, n_folds)
                                               
#       duration_of_the_last_of_the_run = time.time() - run_start_time
#       doe_run_results_for_3fold_random.append([run,
#                                            cvscores, np.mean(cvscores),np.std(cvscores),
#                                            duration_of_the_last_of_the_run])
#       DOE_results_header=['runs', 'cvscores','mean_acc', 'acc_cv_std', 'computational_time']
    
#     elif Cross_Validation == "Fixed": 
      
#       X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=1000, random_state=random_state)
#       DL_Model = define_DL_model(n_features, input_dimension, activation_first,
#                     neurons, activation,hidden_layers, dropout_rate,
#                     output_dimension, learning_rate, optimizer)
  
#       DL_Model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)

#       score, acc = DL_Model.evaluate(X_test, y_test,
#                             batch_size=batch_size)
      
#       duration_of_the_last_of_the_run = time.time() - run_start_time
#       doe_run_results_for_3fold_random.append([run, acc,
#                                                duration_of_the_last_of_the_run])
#       DOE_results_header=['runs', 'accuracy','computational_time']
#   end_results = pd.DataFrame(doe_run_results_for_3fold_random)
#   end_results.to_csv(output_csv_name, header=DOE_results_header)
# print(" The meta experiment is done, and the response estimates are stored")