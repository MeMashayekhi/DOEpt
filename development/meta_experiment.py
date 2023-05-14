# UTF-8 code
# Importing Necessary packages
import numpy as np
import pandas as pd
import os
from numpy import mean
import time
from numpy import std
from numpy import arange
from sklearn.model_selection import train_test_split




# Import functions
from comparison.utilities import get_dataset_info
from comparison.utilities import prepare_dataset
from comparison.utilities import get_constant_training_sample
from comparison.utilities import get_constant_training_sample
from comparison.utilities import define_DL_model
from comparison.utilities import crossvalidatioçn_for_DL_model
from comparison.utilities import optimize_hyperparameters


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




# Load the meta-experiment design
meta_experiment_runs = pd.read_csv(meta_experiment_path)

# loop to go through every meta-run
# for k in range(meta_experiment_runs.shape[0]):
for k in range(0, meta_experiment_runs.shape[0]):
    print('Starting meta run{}'.format(k+1))
    
    meta_run_results = []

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
  
    print("There are {} runs in meta run {}".format( experimental_runs.shape[0], k+1))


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
    
    # Check to see if the meta_run is already stored. If so, continue to save computational time.
    if os.path.exists('results/opt_metrics/opt_metrics_meta_run_{}_{}_{}_{}.csv'.format(k+1, experimental_design,
                                                                    case_study, sampling_method)):
        print("Meta_run {} is already performed and stored.". format(k+1))                                                        
        continue


    doe_run_results = []

    # Start runs in the meta-run k
    for i in range(experimental_runs.shape[0]):
        
        print("run {} from {} runs in meta-run {}".format(i+1, experimental_runs.shape[0], k+1))
        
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


    for categorical in ["activation_first", "activation", "optimizer"]:
        i=0
        str_to_int = {}
        for name, group in experimental_runs.groupby(categorical):
            str_to_int[name] = i
            i +=1
        experimental_runs[categorical].replace(str_to_int, inplace=True)

    coded_hyp = (experimental_runs - experimental_runs.min())/(experimental_runs.max()- experimental_runs.min())

    response = pd.read_csv(output_csv_name)["mean_loss"]
    
    # Deriving the optimal hyperaramters for the meta-run
    opt_hidden_layers, opt_batch_size, opt_learning_rate, \
    opt_dropout_rate, opt_neurons, opt_activation_first, \
    opt_activation, opt_optimizer = optimize_hyperparameters(coded_hyp, response, hyperparamters_dic)
    
    # Train the model with the optimal hyperparamters
    opt_model = define_DL_model(n_features, input_dimension, opt_activation_first,
                    opt_neurons, opt_activation, opt_hidden_layers, opt_dropout_rate,
                    output_dimension, opt_learning_rate, is_regression, opt_optimizer)
    
    opt_model.fit(X_train, y_train, epochs=epochs, batch_size=opt_batch_size, verbose=0)
    
    # Check trained model prediction on test set
    opt_model_loss, opt_model_metric = opt_model.evaluate(X_test, y_test, verbose=0)
    
    # Save the optimization results
    opt_results_header=["meta_run", "meta_factors", "is_regression", "opt_hidden_layers", "opt_batch_size", "opt_learning_rate", 
                        "opt_dropout_rate", "opt_neurons", "opt_activation_first", 
                        "opt_activation", "opt_optimizer", "opt_model_loss", "opt_model_metric"]

    meta_run_results.append([k+1, meta_run, is_regression, opt_hidden_layers, opt_batch_size, opt_learning_rate, 
                           opt_dropout_rate, opt_neurons, opt_activation_first, 
                           opt_activation, opt_optimizer, opt_model_loss, opt_model_metric])
    
    opt_output_csv_name = 'results/opt_metrics/opt_metrics_meta_run_{}_{}_{}_{}.csv'.format(k+1, experimental_design,
                                                                    case_study, sampling_method)

    # Convert the results of meta_run k to a dataframe
    opt_results = pd.DataFrame(meta_run_results)
    opt_runs_path = "results/opt_metrics"

    # create a path to save the files if it does not exist
    if not os.path.exists(opt_runs_path):
        os.makedirs(opt_runs_path)
        print("{} was created".format(opt_runs_path))

    opt_results.to_csv(opt_output_csv_name, header=opt_results_header)

    
print(" The meta experiment is done, and the response estimates are stored")

