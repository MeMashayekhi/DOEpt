# UTF-8 code
import numpy as np
import random
import pandas as pd
import time
from numpy import amin
from numpy import amax
from numpy import mean
from numpy import arange
from numpy import std
import statsmodels.api as sm
from scipy.optimize import minimize
from sklearn.model_selection import KFold, train_test_split, cross_val_score
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score,precision_score, recall_score, r2_score, mean_squared_error
import matplotlib.pyplot as plt

from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Dense, Dropout
from keras.optimizers import SGD, Adam





def assign_hyp(hyp_names, sample):

  """Assigns the sampled values for each hyperparameter to
     a variable with the name of that hyperparameter.
  """
  for i in range(len(hyp_names)):
    globals()[hyp_names[i]] = sample[i]
   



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




def get_dataset_info(dataset_name):
  """Clarifies required information
  about a dataset, such as path, dimensions, etc.

  Args:
      dataset_name (str): This script has set 13 datasets which are {"Banknote_Authentication",
      "Balance Scale", "Blood Transformation", "Climate", "Contraceptive Method Choice",
      "Electricity grid Stability", "Letter Recognition", "Magic Gamma Telescope",
      "Seeds", "Spambase", "Steel plates faults", "Wall following robot", "Wholesale Customers"}

  """
  if dataset_name == 'balance_scale':
    dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/balance-scale/balance-scale.data'
    dataset_column_names = ['class', 'left_weight',
                         'left_distance', 'right_weight', 'right_distance']
    datset_header = None
    dataset_index_col = None
    skiprows = None
    decimal =  '.'
    sep= ","
    target_column_name = ['class']
    input_dimension = 4
    output_dimension = 3
    drop_column = False
    redundant_columns = []
    do_onehot_encoding = True
    is_regression = False
  
  elif dataset_name == 'banknote_authentication':
    dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt'
    dataset_column_names = ['variance_of_wavelet_transformed_image', 'skewness_of_wavelet_transformed_image',
                         'curtosis_of_wavelet_transformed_image', 'entropy_of_image', 'class']
    datset_header = None
    dataset_index_col = None
    skiprows = None
    decimal =  '.'
    sep = ','
    target_column_name = ['class']
    input_dimension = 4
    output_dimension = 2
    drop_column = False
    redundant_columns = []
    do_onehot_encoding = True
    is_regression = False

  elif dataset_name == 'blood_transformation':
    dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/blood-transfusion/transfusion.data'
    dataset_column_names = None

    datset_header = 0
    dataset_index_col = None
    skiprows = None
    decimal =  '.'
    sep= ","
    target_column_name = ['whether he/she donated blood in March 2007']
    input_dimension = 4
    output_dimension = 2
    drop_column = False
    redundant_columns = []
    do_onehot_encoding = True
    is_regression = False

  elif dataset_name == 'climate':
    dataset_file_path = 'https://datahub.io/machine-learning/climate-model-simulation-crashes/r/climate-model-simulation-crashes.csv'
    dataset_column_names = None #[str(x) for x in range(20 + 1)]

    datset_header = [0]
    dataset_index_col = None
    skiprows = None
    decimal =  '.'
    sep= ","
    target_column_name = ['Class']
    input_dimension = 18
    output_dimension = 2
    drop_column = True
    redundant_columns = ["V1", 'V2']
    do_onehot_encoding = True
    is_regression = False

  elif dataset_name == 'contraceptive_method_choice':
    dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/cmc/cmc.data'
    dataset_column_names = ['wife_age','wife_education',
                        'husband_education','number_of_children_ever_born',
                        'wife_religion','wife_now_working?',
                        'husband_occupation','standard_of_living_index',
                        'media_exposure','class']
    datset_header = None
    dataset_index_col = None
    skiprows = None
    decimal =  '.'
    sep= ","
    target_column_name = ['class']
    input_dimension = 9
    output_dimension = 3
    drop_column = False
    redundant_columns = []
    do_onehot_encoding = True
    is_regression = False

  

  elif dataset_name == 'electricity_grid_stability':
    dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00471/Data_for_UCI_named.csv'
    dataset_column_names = None
    datset_header = [0]
    dataset_index_col = None
    skiprows = None
    decimal =  '.'
    sep = ','
    target_column_name = ['stab']
    input_dimension = 12
    output_dimension = 1
    drop_column = True
    redundant_columns = ['stabf']
    do_onehot_encoding = False
    is_regression = True

  elif dataset_name == 'letter_recognition':
    dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/letter-recognition/letter-recognition.data'
    dataset_column_names = [str(x) for x in range(16 + 1)]

    datset_header = None
    dataset_index_col = None
    skiprows = None
    decimal =  '.'
    sep= ","
    target_column_name = ['0']
    input_dimension = 16
    output_dimension = 26
    drop_column = False
    redundant_columns = []
    do_onehot_encoding = True
    is_regression = False

  elif dataset_name == 'magic_gamma_telescope':
    dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/magic/magic04.data'
    dataset_column_names = [str(x) for x in range(10 + 1)]

    datset_header = None
    dataset_index_col = None
    skiprows = None
    decimal =  '.'
    sep= ","
    target_column_name = ['10']
    input_dimension = 10
    output_dimension = 2
    drop_column = False
    redundant_columns = []
    do_onehot_encoding = True
    is_regression = False

  elif dataset_name == 'parkinsons_telemonitoring':
    dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/telemonitoring/parkinsons_updrs.data'
    dataset_column_names = None
    datset_header = [0]
    dataset_index_col = None
    skiprows = None
    decimal =  '.'
    sep = ','
    target_column_name = ['motor_UPDRS', 'total_UPDRS']
    input_dimension = 19
    output_dimension = 2
    drop_column = True
    redundant_columns = ['subject#']
    do_onehot_encoding = False
    is_regression = True


  elif dataset_name == 'red_wine_quality':
    dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv'
    dataset_column_names = None
    datset_header = [0]
    dataset_index_col = None
    skiprows = None
    decimal =  '.'
    sep = ';'
    target_column_name = ['quality']
    input_dimension = 11
    output_dimension = 1
    drop_column = True
    redundant_columns = []
    do_onehot_encoding = False
    is_regression = True

  
  elif dataset_name == 'seeds':
    dataset_file_path = 'http://archive.ics.uci.edu/ml/machine-learning-databases/00236/seeds_dataset.txt'
    dataset_column_names = [str(x) for x in range(7 + 1)]

    datset_header = None
    dataset_index_col = None
    skiprows = [7, 35, 60, 68, 106, 135, 169, 170, 172, 201, 203]
    decimal =  '.'
    sep= "\t"
    target_column_name = ['7']
    input_dimension = 7
    output_dimension = 3
    drop_column = False
    redundant_columns = []
    do_onehot_encoding = True
    is_regression = False

  elif dataset_name == 'spambase':
    dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/spambase/spambase.data'
    dataset_column_names = [str(x) for x in range(57 + 1)]

    datset_header = None
    dataset_index_col = None
    skiprows = None
    decimal =  '.'
    sep= ","
    target_column_name = ['57']
    input_dimension = 57
    output_dimension = 2
    drop_column = False
    redundant_columns = []
    do_onehot_encoding = True
    is_regression = False

  elif dataset_name == 'wall_following_robot':
    dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00194/sensor_readings_24.data'
    dataset_column_names = [str(x) for x in range(24 + 1)]

    datset_header = None
    dataset_index_col = None
    skiprows = None
    decimal =  '.' 
    sep= ","
    target_column_name = ['24']
    input_dimension = 24
    output_dimension = 4
    drop_column = False
    redundant_columns = []
    do_onehot_encoding = True
    is_regression = False

  elif dataset_name == 'white_wine_quality':
    dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv'
    dataset_column_names = None
    datset_header = [0]
    dataset_index_col = None
    skiprows = None
    decimal =  '.'
    sep = ';'
    target_column_name = ['quality']
    input_dimension = 11
    output_dimension = 1
    drop_column = True
    redundant_columns = []
    do_onehot_encoding = False
    is_regression = True

  elif dataset_name == 'wholesale_customers':
    dataset_file_path = 'http://archive.ics.uci.edu/ml/machine-learning-databases/00292/Wholesale%20customers%20data.csv'
    dataset_column_names = None
    datset_header = 0
    dataset_index_col = None
    skiprows = None
    decimal =  '.'
    sep= ","
    target_column_name = ['Region']
    input_dimension = 6
    output_dimension = 3
    drop_column = True
    redundant_columns = ['Channel']
    do_onehot_encoding = True
    is_regression = False

  return dataset_file_path, dataset_column_names, datset_header, \
         dataset_index_col, skiprows, decimal, sep, target_column_name, \
         input_dimension, output_dimension, drop_column, redundant_columns, \
         do_onehot_encoding, is_regression






def prepare_dataset(dataset_file_path, dataset_column_names, datset_header,
         dataset_index_col, skiprows, decimal, sep, target_column_name,
         drop_column, is_regression, redundant_columns,
         do_onehot_encoding):
  """_summary_

  Args:
      dataset_file_path (url): The link to load the data. Most of the data is from
                               The university of California at Irwine Machine Learning Repository.
      dataset_column_names (list of strings or None): It gives you the option to
                                                      name the columns if they don't have any.
      datset_header (List of strings or None): It shows if the first row of the data contains headers.
      dataset_index_col (None or int): Clarifies if the dataset has a column showing the indices of rows.
      skiprows (None, or list of integers): Drop redundant rows.
      decimal (comma or period): It clarifies what the original data uses to show decimals
      sep (, or /): It is used when the data is not in CSV (Comma Seprated Values) format.
      target_column_name (str): The column or coulumns that contain responses.
      drop_column (True or False): _description_
      is_regression (True or False): _description_
      redundant_columns (List of strings): Removing columns that are not features or they are insignificant features
      do_onehot_encoding (True or False): If true, the response variable is one-hot coded
      
  Returns:
      ndaray: predictors and the response
  """
  
  # Create a dataframe from the dataset
  df = pd.read_csv(dataset_file_path,
                       header = datset_header, names=dataset_column_names,
                       index_col=dataset_index_col, decimal = decimal,
                       skiprows=skiprows, sep=sep)
  
  
  # Drop redundant columns
  if drop_column:
    for i in redundant_columns:
      df.drop(i, inplace=True, axis=1)
  # Covert categorical classes t integer values
  if is_regression == False:
  # if do_onehot_encoding:
    i = 0
    class_to_int = {}
    for name, group in df.groupby(target_column_name):
        class_to_int[name] = i
        i +=1
    # df[target_column_name].replace(class_to_int, inplace=True)
    df.replace({target_column_name[0]:class_to_int}, inplace=True)

  predictors = list(set(list(df.columns))-set(target_column_name))
  df[predictors]=(df[predictors] - df[predictors].min())/(df[predictors].max()- df[predictors].min())
  X = df[predictors].values
  y = df[target_column_name].values

  # Perform onehot encoding for better classification
  if do_onehot_encoding:
    y = to_categorical(y)

  return X, y


def get_constant_training_sample(X,y, test_size):
    """Take constant taraining sample from the first 
       (1-test_size)% of the dataset.

    Args:
        X (2darray): _description_
        y (2darray): _description_
        test_size (float): The percentage of dataset
                           used for the holdout.

    Returns:
        _type_: _description_
    """

    train_end_ix = int(X.shape[0]*(1-test_size))
    X_train, y_train = X[:train_end_ix], y[:train_end_ix]
    X_test, y_test = X[train_end_ix:], y[train_end_ix:]

    return X_train, X_test, y_train, y_test


def save_training_test_splist(X_train, X_test, y_train, y_test, dataset_name):
    np.save("Datasets/X_tran&validation_{}.npy".format(dataset_name), X_train)
    np.save("Datasets/y_tran&validation_{}.npy".format(dataset_name), y_train)
    np.save("Datasets/X_test_{}.npy".format(dataset_name), X_test)
    np.save("Datasets/y_test_{}.npy".format(dataset_name), y_test)




def define_DL_model(n_features, input_dimension, activation_first,
                    neurons, activation,hidden_layers, dropout_rate,
                    output_dimension, learning_rate, is_regression, optimizer):
    """ Compiles a sequential kerass object.

    Args:
      n_features (int32): Neurons on the first layer
      input_dimension (int32): Number of predictors in the dataset problem
      activation_first (str): activation function on the first layer.
      neurons (int): Neurons on the hidden layers
      activation (str): activation function on the hidden layers
      hidden_layers (int32): The number of hidden layers
      dropout_rate (float32): A fraction usually between zero and 0.5
      output_dimension (int32): the response variable dimension
      learning_rate (float64): Initial learning rate
      is_regression (bool): Clarifies whther the problem is regresson, False
                            means classification.
      optimizer (str): solver

    Returns:
      kerass object: compiled model
    """
    
    DL_Model = Sequential()
  
    DL_Model.add(Dense(units=n_features, input_dim=input_dimension, activation=activation_first))
    for i in range(hidden_layers):
        DL_Model.add(Dense(units=neurons, activation= activation))

    DL_Model.add(Dropout(dropout_rate))

    DL_Model.add(Dense(output_dimension, activation='softmax'))

    if optimizer == 'Adam':
        if is_regression:
          DL_Model.compile(optimizer = Adam(lr=learning_rate),
                                 loss='mae', metrics= ['mse'])
        else:
          DL_Model.compile(optimizer = Adam(lr=learning_rate),
                                 loss='categorical_crossentropy', metrics= ['accuracy'])

    elif optimizer == 'SGD':
        if is_regression:
          DL_Model.compile(optimizer = SGD(lr=learning_rate),
                                 loss='mae', metrics= ['mse'])
        else:
          DL_Model.compile(optimizer = SGD(lr=learning_rate),
                                 loss='categorical_crossentropy', metrics= ['accuracy'])
    
    return DL_Model



def crossvalidatioçn_for_DL_model(n_features, input_dimension, activation_first,
                                  neurons, activation,hidden_layers, dropout_rate,
                                  output_dimension, learning_rate, is_regression, optimizer,
                                  X_train, y_train, epochs, batch_size, random_state, n_folds):
  
    """ Performs cross_validation for the Kerass deep learning model

    Args:
      n_features (int32): Neurons on the first layer
      input_dimension (int32): Number of predictors in the dataset problem
      activation_first (str): activation function on the first layer.
      neurons (int): Neurons on the hidden layers
      activation (str): activation function on the hidden layers
      hidden_layers (int32): The number of hidden layers
      dropout_rate (float32): A fraction usually between zero and 0.5
      output_dimension (int32): the response variable dimension
      learning_rate (float64): Initial learning rate
      is_regression (bool): Clarifies whther the problem is regresson, False
                            means classification.
      optimizer (str): solver
      X_train (ndaray with the dimension of [input_dimension, number of samples]): 
               predictors in the training set
      y_train (ndaray with the dimension of [output_dimension, number of samples]):
               response values in the training set
      epochs (int32): The number of times the model is trained on the whole
                      training dataset.
      batch_size (int32): The number of samples fed to the model before weights get 
                          updated.
      random_state (int32): Pseudorandom number generator.
      n_fold (int32): the number of validations or folds.

    Returns:
      float64: losses and metric values for each validation.
    """
  
  
    model = define_DL_model(n_features, input_dimension, activation_first,
                    neurons, activation,hidden_layers, dropout_rate,
                    output_dimension, learning_rate, is_regression, optimizer)
  
    validation_losses, validation_metrics = list(), list()
    # prepare cross validation
    kfold = KFold(n_folds, shuffle=True, random_state=random_state)
    # enumerate splits
    for train_ix, test_ix in kfold.split(X_train):
      # select rows for train and test
      cv_trainX, cv_trainY, cv_testX, cv_testY = X_train[train_ix], y_train[train_ix], X_train[test_ix], y_train[test_ix]
	    # fit model
      history = model.fit(cv_trainX, cv_trainY, epochs=epochs, batch_size=batch_size, validation_data=(cv_testX, cv_testY),                               verbose=0)
	    # evaluate model
      model_loss, model_metric = model.evaluate(cv_testX, cv_testY, verbose=0)
      print('> %.3f' % (model_metric * 100.0))
	    # stores scores
      validation_losses.append(model_loss)
      validation_metrics.append(model_metric)
    print('Cross-Validation loss ={:7.5f}'.format(np.mean(validation_losses)))
    return validation_losses, validation_metrics


def optimize_hyperparameters(hyp_runs, response, HYPERPARAMETER_DIC):
    """ Estimates the regression coefficients 

    Args:
        hyperparameters (dataframe): independent varaibales' values
        response (dataframe): dependent variable values
        HYPERPARAMETER_DIC (dic): A dictionary of hyperparameters
                                  with their upper and lower bounds.
    Returns:
        stasmodels object: It can be uesd to get statistics of the estimated model
    """
    #add constant to predictor variables
    hyp_runs = sm.add_constant(hyp_runs)

    #fit linear regression model
    regr = sm.OLS(response, hyp_runs).fit()
    
    const = regr.params["const"] 
    hidden_layers = regr.params["hidden_layers"] 
    batch_size = regr.params["batch_size"] 
    learning_rate = regr.params["learning_rate"] 
    dropout_rate = regr.params["dropout_rate"]
    neurons = regr.params["neurons"] 
    activation_first = regr.params["activation_first"] 
    activation = regr.params["activation"]  
    optimizer = regr.params["optimizer"]

    def predict_regression_response(hyperparameters):
        """ Reurn the 

        Args:
            hyperparameters (tuple): solver [Adam, SGD]


        Returns:
        _type_: _description_
        """
        # hyperparameters = hidden_layers, batch_size, learning_rate, dropout_rate, \
        #               neurons, activation_first, activation, optimizer

        return np.sum([const, hidden_layers*hyperparameters[0],
                  batch_size*hyperparameters[1], learning_rate*hyperparameters[2],
                  dropout_rate*hyperparameters[3], neurons*hyperparameters[4],
                  activation_first*hyperparameters[5], activation*hyperparameters[6], 
                  optimizer*hyperparameters[7]]) 
    
    hyperparameters_0 = (0,0,0,0,0,0,0,0)

    bounds =((0,1), (0,1), (0,1), (0,1), (0,1), (0,1), (0,1), (0,1))

    results = minimize(predict_regression_response, hyperparameters_0, bounds=bounds)
    
    # print(results)
    
    if results.x[0]==0:
        opt_hidden_layers = HYPERPARAMETER_DIC["hidden_layers"][0]
    else:
        opt_hidden_layers = int((HYPERPARAMETER_DIC["hidden_layers"][1]-1)*results.x[0])

    if results.x[1]==0:
        opt_batch_size = HYPERPARAMETER_DIC["batch_size"][0]
    else:
        opt_batch_size = int((HYPERPARAMETER_DIC["batch_size"][1]-1)*results.x[1])

    opt_learning_rate = HYPERPARAMETER_DIC["learning_rate"][1]*results.x[2]

    opt_dropout_rate = HYPERPARAMETER_DIC["dropout_rate"][1]*results.x[3]

    if results.x[4]==0:
        opt_neurons = HYPERPARAMETER_DIC["neurons"][0]
    else:
        opt_neurons = int((HYPERPARAMETER_DIC["neurons"][1]-1)*results.x[4])

    if results.x[5] < 0.5:
        opt_activation_first = HYPERPARAMETER_DIC["activation_first"][0]
    else:
        opt_activation_first = HYPERPARAMETER_DIC["activation_first"][1]

    if results.x[6] < 0.5:
        opt_activation = HYPERPARAMETER_DIC["activation"][0]
    else:
        opt_activation = HYPERPARAMETER_DIC["activation"][1]

    if results.x[7] < 0.5:
        opt_optimizer = HYPERPARAMETER_DIC["optimizer"][0]
    else:
        opt_optimizer = HYPERPARAMETER_DIC["optimizer"][1]

    return opt_hidden_layers, opt_batch_size, opt_learning_rate, \
           opt_dropout_rate, opt_neurons, opt_activation_first, \
           opt_activation, opt_optimizer



## The following functions are for the BERT model
def prepare_BERT_dataset(dataset_file_path, dataset_column_names, encoding, datset_header, 
         dataset_index_col, skiprows, decimal, sep, target_column_name, 
         input_dimension, output_dimension, drop_column, redundant_columns, 
         do_onehot_encoding, normalization, convert2str, test_size, random_state_test_split):
  """_summary_

  Args:
      dataset_file_path (url): The link to load the data. Most of the data is from
                               The university of California at Irwine Machine Learning Repository.
      dataset_column_names (list of strings or None): It gives you the option to
                                                      name the columns if they don't have any.
      datset_header (List of strings or None): It shows if the first row of the data contains headers.
      dataset_index_col (None or int): Clarifies if the dataset has a column showing the indices of rows.
      skiprows (None, or list of integers): Drop redundant rows.
      decimal (comma or period): It clarifies what the original data uses to show decimals
      sep (, or /): It is used when the data is not in CSV (Comma Seprated Values) format.
      target_column_name (str): The column or coulumns that contain responses.
      drop_column (True or False): _description_
      redundant_columns (List of strings): Removing columns that are not features or they are insignificant features
      do_onehot_encoding (True or False): If true, the response variable is one-hot coded
      test_size (float between 0 and 1): The portion of the whole data that is used as the houldout or test.
      random_state_test_split int): It is used to create pseudorandom numbers for
                                    splitting the data to training and test set.
  Returns:
      _type_: _description_
  """
  
  
  df = pd.read_csv(dataset_file_path,
                       header = datset_header, names=dataset_column_names,
                       encoding = encoding, index_col=dataset_index_col, decimal = decimal,
                       skiprows=skiprows, sep=sep)
  if drop_column == True:
    for i in redundant_columns:
      df.drop(i, inplace=True, axis=1)

  index_rox = 0
  class_to_int = {}
  for name, group in df.groupby(target_column_name):
    class_to_int[name] = index_rox
    index_rox +=1
  df[target_column_name[0]].replace(class_to_int, inplace=True)

  predictors = list(set(list(df.columns))-set(target_column_name))
  if normalization == True:
      df[predictors]=(df[predictors] - df[predictors].min())/(df[predictors].max()- df[predictors].min())
  X = df[predictors].values
  y = df[target_column_name].values
  
  if convert2str==True:
        X = X.astype(str)

  X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size,                                                                               random_state=random_state_test_split)
  
  if do_onehot_encoding == True:
    y_train = to_categorical(y_train)
    y_test = to_categorical(y_test)

  return X_train, X_test, y_train, y_test



if __name__ == "__main__":
    
    import tensorflow as tf
    import tensorflow_hub as hub
    import tensorflow_text as text
    from official.nlp import optimization  # to create AdamW optimizer
    
    def bert_model_selection (bert_model_name):
        map_name_to_handle = {
        'bert_en_uncased_L-12_H-768_A-12':
            'https://tfhub.dev/tensorflow/bert_en_uncased_L-12_H-768_A-12/3',
        'bert_en_cased_L-12_H-768_A-12':
            'https://tfhub.dev/tensorflow/bert_en_cased_L-12_H-768_A-12/3',
        'bert_multi_cased_L-12_H-768_A-12':
            'https://tfhub.dev/tensorflow/bert_multi_cased_L-12_H-768_A-12/3',
        'small_bert/bert_en_uncased_L-2_H-128_A-2':
            'https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-2_H-128_A-2/1',
        'small_bert/bert_en_uncased_L-2_H-256_A-4':
            'https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-2_H-256_A-4/1',
        'small_bert/bert_en_uncased_L-2_H-512_A-8':
            'https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-2_H-512_A-8/1',
        'small_bert/bert_en_uncased_L-2_H-768_A-12':
            'https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-2_H-768_A-12/1',
        'small_bert/bert_en_uncased_L-4_H-128_A-2':
            'https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-4_H-128_A-2/1',
        'small_bert/bert_en_uncased_L-4_H-256_A-4':
            'https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-4_H-256_A-4/1',
        'small_bert/bert_en_uncased_L-4_H-512_A-8':
            'https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-4_H-512_A-8/1',
        'small_bert/bert_en_uncased_L-4_H-768_A-12':
            'https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-4_H-768_A-12/1',
        'small_bert/bert_en_uncased_L-6_H-128_A-2':
            'https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-6_H-128_A-2/1',
        'small_bert/bert_en_uncased_L-6_H-256_A-4':
            'https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-6_H-256_A-4/1',
        'small_bert/bert_en_uncased_L-6_H-512_A-8':
            'https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-6_H-512_A-8/1',
        'small_bert/bert_en_uncased_L-6_H-768_A-12':
            'https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-6_H-768_A-12/1',
        'small_bert/bert_en_uncased_L-8_H-128_A-2':
            'https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-8_H-128_A-2/1',
        'small_bert/bert_en_uncased_L-8_H-256_A-4':
            'https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-8_H-256_A-4/1',
        'small_bert/bert_en_uncased_L-8_H-512_A-8':
            'https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-8_H-512_A-8/1',
        'small_bert/bert_en_uncased_L-8_H-768_A-12':
            'https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-8_H-768_A-12/1',
        'small_bert/bert_en_uncased_L-10_H-128_A-2':
            'https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-10_H-128_A-2/1',
        'small_bert/bert_en_uncased_L-10_H-256_A-4':
            'https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-10_H-256_A-4/1',
        'small_bert/bert_en_uncased_L-10_H-512_A-8':
            'https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-10_H-512_A-8/1',
        'small_bert/bert_en_uncased_L-10_H-768_A-12':
            'https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-10_H-768_A-12/1',
        'small_bert/bert_en_uncased_L-12_H-128_A-2':
            'https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-12_H-128_A-2/1',
        'small_bert/bert_en_uncased_L-12_H-256_A-4':
            'https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-12_H-256_A-4/1',
        'small_bert/bert_en_uncased_L-12_H-512_A-8':
            'https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-12_H-512_A-8/1',
        'small_bert/bert_en_uncased_L-12_H-768_A-12':
            'https://tfhub.dev/tensorflow/small_bert/bert_en_uncased_L-12_H-768_A-12/1',
        'albert_en_base':
            'https://tfhub.dev/tensorflow/albert_en_base/2',
        'electra_small':
            'https://tfhub.dev/google/electra_small/2',
        'electra_base':
            'https://tfhub.dev/google/electra_base/2',
        'experts_pubmed':
            'https://tfhub.dev/google/experts/bert/pubmed/2',
        'experts_wiki_books':
            'https://tfhub.dev/google/experts/bert/wiki_books/2',
        'talking-heads_base':
            'https://tfhub.dev/tensorflow/talkheads_ggelu_bert_en_base/1',
        }

        map_model_to_preprocess = {
        'bert_en_uncased_L-12_H-768_A-12':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'bert_en_cased_L-12_H-768_A-12':
            'https://tfhub.dev/tensorflow/bert_en_cased_preprocess/3',
        'small_bert/bert_en_uncased_L-2_H-128_A-2':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'small_bert/bert_en_uncased_L-2_H-256_A-4':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'small_bert/bert_en_uncased_L-2_H-512_A-8':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'small_bert/bert_en_uncased_L-2_H-768_A-12':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'small_bert/bert_en_uncased_L-4_H-128_A-2':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'small_bert/bert_en_uncased_L-4_H-256_A-4':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'small_bert/bert_en_uncased_L-4_H-512_A-8':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'small_bert/bert_en_uncased_L-4_H-768_A-12':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'small_bert/bert_en_uncased_L-6_H-128_A-2':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'small_bert/bert_en_uncased_L-6_H-256_A-4':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'small_bert/bert_en_uncased_L-6_H-512_A-8':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'small_bert/bert_en_uncased_L-6_H-768_A-12':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'small_bert/bert_en_uncased_L-8_H-128_A-2':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'small_bert/bert_en_uncased_L-8_H-256_A-4':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'small_bert/bert_en_uncased_L-8_H-512_A-8':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'small_bert/bert_en_uncased_L-8_H-768_A-12':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'small_bert/bert_en_uncased_L-10_H-128_A-2':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'small_bert/bert_en_uncased_L-10_H-256_A-4':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'small_bert/bert_en_uncased_L-10_H-512_A-8':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'small_bert/bert_en_uncased_L-10_H-768_A-12':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'small_bert/bert_en_uncased_L-12_H-128_A-2':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'small_bert/bert_en_uncased_L-12_H-256_A-4':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'small_bert/bert_en_uncased_L-12_H-512_A-8':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'small_bert/bert_en_uncased_L-12_H-768_A-12':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'bert_multi_cased_L-12_H-768_A-12':
            'https://tfhub.dev/tensorflow/bert_multi_cased_preprocess/3',
        'albert_en_base':
            'https://tfhub.dev/tensorflow/albert_en_preprocess/3',
        'electra_small':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'electra_base':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'experts_pubmed':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'experts_wiki_books':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        'talking-heads_base':
            'https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3',
        }

        tfhub_handle_encoder = map_name_to_handle[bert_model_name]
        tfhub_handle_preprocess = map_model_to_preprocess[bert_model_name]
    
        return tfhub_handle_encoder, tfhub_handle_preprocess



    def build_bert_classifier_model(tfhub_handle_preprocess, tfhub_handle_encoder, dropout_rate_first, neurons, dropout_rate_last):
    
        text_input = tf.keras.layers.Input(shape=(), dtype=tf.string, name='text')
        preprocessing_layer = hub.KerasLayer(tfhub_handle_preprocess, name='preprocessing')
        encoder_inputs = preprocessing_layer(text_input)
        encoder = hub.KerasLayer(tfhub_handle_encoder, trainable=True, name='BERT_encoder')
        outputs = encoder(encoder_inputs)
    
        net = outputs['pooled_output']
        net = tf.keras.layers.Dropout(dropout_rate_first)(net)
        net = tf.keras.layers.Dense(neurons, activation="relu", name='ReLU')(net)
        net = tf.keras.layers.Dropout(dropout_rate_last)(net)
        net = tf.keras.layers.Dense(1, activation="sigmoid", name='classifier')(net)
    
        return tf.keras.Model(text_input, net)



    def validate_BERT_hyperparameters(bert_model_name, batch_size, epochs,
                         learning_rate, dropout_rate_first, neurons, dropout_rate_last, output_dimension,
                         X_train, y_train, val_size, random_state_validation_split,
                         loss, metrics):
        """Tests the performance of a set of hyperparameters
           and reports the related accuracy.

  

        Returns:
          str: Accuracy of the DL model with the set of hyperparameters.
        """
    
        #Sample the validation
        X = X_train.copy()
        y = y_train.copy()
    
        trainX, testX, trainy, testy = train_test_split(X, y, test_size=val_size,                                                                               random_state=random_state_validation_split)
        
        #@title Choose a BERT model to fine-tune
        tfhub_handle_encoder, tfhub_handle_preprocess = bert_model_selection (bert_model_name)
  
    
        bert_preprocess_model = hub.KerasLayer(tfhub_handle_preprocess)
  
        bert_model = hub.KerasLayer(tfhub_handle_encoder)

    
        classifier_model = build_bert_classifier_model(tfhub_handle_preprocess, tfhub_handle_encoder,
                           dropout_rate_first, neurons, dropout_rate_last)
    

        num_train_steps = batch_size * epochs
        num_warmup_steps = int(0.1*num_train_steps)
    
    
        optimizer = optimization.create_optimizer(init_lr=learning_rate,
                                          num_train_steps=num_train_steps,
                                          num_warmup_steps=num_warmup_steps,
                                          optimizer_type='adamw')
    
    
        classifier_model.compile(optimizer=optimizer,loss=loss,metrics=metrics)
    
    
        history = classifier_model.fit(x=trainX, y=trainy, epochs=epochs)
    
        loss_value, accuracy = classifier_model.evaluate(testX, testy)
    
        return loss_value, accuracy

  
    def multiple_val_BERT_hyp(n_val, bert_model_name, batch_size, epochs,
                         learning_rate, dropout_rate_first, neurons, dropout_rate_last, output_dimension,
                         X_train, y_train, val_size, random_state_validation_split,
                         loss, metrics):
        """Tests the performance of a set of hyperparameters
           and reports the related accuracy.

  

        Returns:
          str: Accuracy of the DL model with the set of hyperparameters.
        """
        validation_scores = []
        for i in range(n_val):
        
    
            loss_value, accuracy = validate_BERT_hyperparameters(bert_model_name, batch_size, epochs,
                         learning_rate, dropout_rate_first, neurons, dropout_rate_last, output_dimension,
                         X_train, y_train, val_size, random_state_validation_split,
                         loss, metrics)
            validation_scores.append(accuracy)
    
        
        return validation_scores, sum(validation_scores)/len(validation_scores), sum(validation_scores)



    def crossvalidate_BERT_hyperparameters(bert_model_name, batch_size, epochs,
                         learning_rate, dropout_rate_first, neurons, dropout_rate_last, output_dimension,
                         X_train, y_train, n_folds, random_state_validation_split,
                         loss, metrics):
        """Tests the performance of a set of hyperparameters
           and reports the related accuracy.

  

        Returns:
          str: Accuracy of the DL model with the set of hyperparameters.
        """
        loss_values = list()
        validation_scores = list()
        # prepare cross validation
        kfold = KFold(n_folds, shuffle=True, random_state=random_state_validation_split)
        # enumerate splits
        for train_ix, test_ix in kfold.split(X_train):
            # select rows for train and test
            cv_trainX, cv_trainY, cv_testX, cv_testY = X_train[train_ix], y_train[train_ix], X_train[test_ix], y_train[test_ix]
	        # evaluate model
        
            #@title Choose a BERT model to fine-tune
            tfhub_handle_encoder, tfhub_handle_preprocess = bert_model_selection (bert_model_name)
        
            bert_preprocess_model = hub.KerasLayer(tfhub_handle_preprocess)
  
            bert_model = hub.KerasLayer(tfhub_handle_encoder)

    
            classifier_model = build_bert_classifier_model(tfhub_handle_preprocess, tfhub_handle_encoder,
                               dropout_rate_first, neurons, dropout_rate_last)
    

            num_train_steps = batch_size * epochs
            num_warmup_steps = int(0.1*num_train_steps)
    
    
            optimizer = optimization.create_optimizer(init_lr=learning_rate,
                                          num_train_steps=num_train_steps,
                                          num_warmup_steps=num_warmup_steps,
                                          optimizer_type='adamw')
    
    
            classifier_model.compile(optimizer=optimizer,loss=loss,metrics=metrics)
    
    
            history = classifier_model.fit(x=cv_trainX, y=cv_trainY, epochs=epochs)
    
            loss_value, accuracy = classifier_model.evaluate(cv_testX, cv_testY)
        
            loss_values.append(loss_value)
            validation_scores.append(accuracy)
    
    
        return validation_scores, sum(validation_scores)/len(validation_scores), sum(validation_scores)

    def optimize_BERT_hyperparameters(hyp_runs, response, HYPERPARAMETER_DIC):
        """ Estimates the regression coefficients 

        Args:
            hyperparameters (dataframe): independent varaibales' values
            response (dataframe): dependent variable values
            HYPERPARAMETER_DIC (dic): A dictionary of hyperparameters
                                  with their upper and lower bounds.
        Returns:
            stasmodels object: It can be uesd to get statistics of the estimated model
        """
        #add constant to predictor variables
        hyp_runs = sm.add_constant(hyp_runs)

        #fit linear regression model
        regr = sm.OLS(response, hyp_runs).fit()
    
        const = regr.params["const"] 
        batch_size = regr.params["batch_size"] 
        learning_rate = regr.params["learning_rate"] 
        dropout_rate_first = regr.params["dropout_rate_first"]
        dropout_rate_last = regr.params["dropout_rate_last"]
        neurons = regr.params["neurons"] 


        def predict_regression_response(hyperparameters):
            """ Reurn the 

            Args:
                hyperparameters (tuple): solver [Adam, SGD]


            Returns:
            _type_: _description_
            """
            # hyperparameters = hidden_layers, batch_size, learning_rate, dropout_rate, \
            #               neurons, activation_first, activation, optimizer

            return np.sum([const, batch_size*hyperparameters[0],
                  learning_rate*hyperparameters[1], dropout_rate_first*hyperparameters[2],
                  dropout_rate_last*hyperparameters[3], neurons*hyperparameters[4]]) 
    
        hyperparameters_0 = (0,0,0,0,0)

        bounds =((0,1), (0,1), (0,1), (0,1), (0,1))

        results = minimize(predict_regression_response, hyperparameters_0, bounds=bounds)
    
        # print(results)
    
        if results.x[0]==0:
            opt_batch_size = HYPERPARAMETER_DIC["batch_size"][0]
        else:
            opt_batch_size = int((HYPERPARAMETER_DIC["batch_size"][1]-1)*results.x[0])

        opt_learning_rate = HYPERPARAMETER_DIC["learning_rate"][1]*results.x[1]

        opt_dropout_rate_first = HYPERPARAMETER_DIC["dropout_rate_first"][1]*results.x[2]
        
        opt_dropout_rate_last = HYPERPARAMETER_DIC["dropout_rate_last"][1]*results.x[3]

        if results.x[4]==0:
            opt_neurons = HYPERPARAMETER_DIC["neurons"][0]
        else:
            opt_neurons = int((HYPERPARAMETER_DIC["neurons"][1]-1)*results.x[4])

            

        return opt_batch_size, opt_learning_rate, \
               opt_dropout_rate_first, opt_dropout_rate_last, \
                opt_neurons 
def plot_confusion_matrix(y_true, y_pred, classes=['0','1'],
                          normalize=False,
                          title=None,
                          cmap=plt.cm.Blues):
    '''
    This function prints and plots the confusion matrix.
    Normalization can be applied by setting `normalize=True`.
    '''
    if not title:
        if normalize:
            title = 'Confusion Matrix (Normalized)'
        else:
            title = 'Confusion Matrix'

    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    # Only use the labels that appear in the data
    #classes = classes[unique_labels(y_true, y_pred)]
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    else:
        pass
    
    fig, ax = plt.subplots()
    plt.style.use('seaborn-white')
    SMALL_SIZE = 11
    MEDIUM_SIZE = 12
    BIGGER_SIZE = 13
    #plt.rc('font', family='serif', serif='Times')
    plt.rc('font', size=MEDIUM_SIZE)          # controls default text sizes
    plt.rc('axes', titlesize=BIGGER_SIZE)     # fontsize of the axes title
    plt.rc('axes', labelsize=MEDIUM_SIZE)    # fontsize of the x and y labels
    plt.rc('xtick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
    plt.rc('ytick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
    plt.rc('legend', fontsize=SMALL_SIZE)    # legend fontsize
    plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title
    im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
    ax.figure.colorbar(im, ax=ax)
    # We want to show all ticks...
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           # ... and label them with the respective list entries
           xticklabels=classes, yticklabels=classes,
           title=title,
           ylabel='True label',
           xlabel='Predicted label')

    # Loop over data dimensions and create text annotations.
    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], fmt),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    
    plt.show()



# def test_hyperparameters(hidden_layers, batch_size, epochs,
#                          learning_rate, dropout_rate, neurons_first,
#                          neurons_hidden, activation_first, activation_hidden,
#                          optimizer, input_dimension, output_dimension,
#                          X_train, X_test, y_train, y_test):
#   """Tests the performance of a set of hyperparameters
#      and reports the related accuracy.

#   Args:
#       hidden_layers (int): # of hidden layers ranging from 0 to 10
#       batch_size (int): In combination with epoch, clarifies how many time the weights are estimated
#                         Ranges from 32 to 256.
#       epochs (int): Shows how many time the training set is fed to the model. Usually fixed at 10 or 15.
#       learning_rate (float): Clarifies how far the model moves from current best weights.
#                             Ranges from 0.0001 to 0.6.
#       dropout_rate (float): Shows what portion f data is set to zero to capture outliers.
#                             Ranges from zeo to 0.5.
#       neurons_first (int): Neurons on the first layer. Ranges from 50 to 200.
#       neurons_hidden (int): Neuron in the hidden layers. Ranges from 50 to 100.
#       activation_first (str): Transformation function on the first layer (Relu, tanh).
#       activation_hidden (str): Transformation function on the hidden layer (Relu, tanh).
#       optimizer (str): The optimization algorithm (Adam, SGD, RMSprop, Adadelta).
#       X_train, X_test, y_train, y_test (ndararay): predectors and responses on the training and test sets.

#   Returns:
#       str: Accuracy of the DL model with the set of hyperparameters.
#   """
  
#   DL_Model = Sequential()
  
#   DL_Model.add(Dense(neurons_first, input_dim=input_dimension, activation=activation_first))
#   for i in range(hidden_layers):
#     DL_Model.add(Dense(neurons_hidden, activation= activation_hidden))

#   DL_Model.add(Dropout(dropout_rate))

#   DL_Model.add(Dense(output_dimension, activation='softmax'))

#   if optimizer == "Adam":
#     DL_Model.compile(optimizer = Adam(lr=learning_rate),
#                                  loss='categorical_crossentropy', metrics= ['accuracy'])

#   elif optimizer == "SGD":
#     DL_Model.compile(optimizer = SGD(lr=learning_rate),
#                                  loss='categorical_crossentropy', metrics= ['accuracy'])

#   elif optimizer == "Adadelta":
#     DL_Model.compile(optimizer = Adadelta(lr=learning_rate),
#                                  loss='categorical_crossentropy', metrics= ['accuracy'])

#   elif optimizer == "RMSprop":
#     DL_Model.compile(optimizer = RMSprop(lr=learning_rate),
#                                  loss='categorical_crossentropy', metrics= ['accuracy']) 
  
#   DL_Model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)
  
#   score, acc = DL_Model.evaluate(X_test, y_test,
#                             batch_size=batch_size)
  
#   return acc

  


# def validate_hyperparameters(hidden_layers, batch_size, epochs, learning_rate,
#                              dropout_rate, neurons_first, neurons_hidden,
#                              activation_first, activation_hidden, optimizer,
#                              input_dimension, output_dimension,
#                              X_train, y_train, n_folds,random_state_validation_split):
#   """Vlidates the DL model for the set of hyperparameters
#      by performing k-fold cross-validation

#   Args:
#       hidden_layers (int): # of hidden layers ranging from 0 to 10
#       batch_size (int): In combination with epoch, clarifies how many time the weights are estimated
#                         Ranges from 32 to 256.
#       epochs (int): Shows how many time the training set is fed to the model. Usually fixed at 10 or 15.
#       learning_rate (float): Clarifies how far the model moves from current best weights.
#                             Ranges from 0.0001 to 0.6.
#       dropout_rate (float): Shows what portion f data is set to zero to capture outliers.
#                             Ranges from zeo to 0.5.
#       neurons_first (int): Neurons on the first layer. Ranges from 50 to 200.
#       neurons_hidden (int): Neuron in the hidden layers. Ranges from 50 to 100.
#       activation_first (str): Transformation function on the first layer (Relu, tanh).
#       activation_hidden (str): Transformation function on the hidden layer (Relu, tanh).
#       optimizer (str): The optimization algorithm (Adam, SGD, RMSprop, Adadelta).
#       X_train (ndarray): Predictors that are used for training the model and validating hyperparameters
#       y_train (ndarray): Responses that are used for training the model and validating hyperparameters
#       n_folds (int greater than 2): The number of folds for k-fold cross-validation
#       random_state_validation_split (int): It is used to create pseudorandom numbers for partition the data n folds.
#   """
#   validation_scores = list()
#   # prepare cross validation
#   kfold = KFold(n_folds, shuffle=True, random_state=random_state_validation_split)
#   # enumerate splits
#   for train_ix, test_ix in kfold.split(X_train):
#     # select rows for train and test
#     cv_trainX, cv_trainY, cv_testX, cv_testY = X_train[train_ix], y_train[train_ix], X_train[test_ix], y_train[test_ix]
# 	# evaluate model
#     modle_metric = test_hyperparameters(hidden_layers, batch_size, epochs, learning_rate,
#              dropout_rate, neurons_first, neurons_hidden,
#               activation_first, activation_hidden, optimizer, 
#               input_dimension, output_dimension,
#               cv_trainX, cv_testX, cv_trainY, cv_testY)
#     # print('> %.3f' % (modle_metric * 100.0))
# 	# stores scores
#     validation_scores.append(modle_metric)
#   return validation_scores, np.mean(validation_scores), np.mean(validation_scores)*n_folds

