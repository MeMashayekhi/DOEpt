#%%
import numpy as np
import pandas as pd
from numpy import mean
import time
from numpy import arange
from numpy import std
from matplotlib import pyplot
from sklearn.model_selection import KFold
from keras.datasets import mnist
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Conv2D
from keras.layers import MaxPooling2D
from keras.layers import Dense
from keras.layers import Dropout
from keras.layers import Flatten
from keras.optimizers import Adadelta, SGD, Adam
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score,precision_score, recall_score
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical






#%%
# datasets

# dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/spambase/spambase.data'
# dataset_column_names = [str(x) for x in range(57 + 1)]
# datset_header = None
# dataset_index_col = None
# skiprows = None
# decimal =  '.'
# sep= ","
# target_column_name = ['57']
# input_dimension = 57
# output_dimension = 2
# drop_column = False
# redundant_columns = []
# do_onehot_encoding = True


# dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/magic/magic04.data'
# dataset_column_names = [str(x) for x in range(10 + 1)]
# datset_header = None
# dataset_index_col = None
# skiprows = None
# decimal =  '.'
# sep= ","
# target_column_name = ['10']
# input_dimension = 10
# output_dimension = 2
# drop_column = False
# redundant_columns = []
# do_onehot_encoding = True


# paths to load the files
# experimental_runs_path = "Designs/definitive_screening.csv"
# experimental_runs_path = "Designs/full_factorial_5_factors.csv"
# experimental_runs_path = "Designs/full_factorial_8_factors.csv"
# experimental_runs_path = "Designs/fractional_factorial_resolution_V.csv"
meta_experiment_path = "Designs/meta_experiment.csv"
solutions_path = "Solutions/solutions.csv"

gamma_training_validation_features_path = "Datasets/X_train&validation_gamma.npy"
gamma_training_validation_response_path = "Datasets/y_train&validation_gamma.npy"
spambase_training_validation_features_path = "Datasets/X_train&validation_spambase.npy"
spambase_training_validation_response_path = "Datasets/y_train&validation_spambase.npy"


solutions = pd.read_csv(solutions_path)
meta_experiment_runs = pd.read_csv(meta_experiment_path)


hyperparameters = list(solutions.columns.values)
meta_experiment_hyperparameters = list(meta_experiment_runs.columns.values)

output_csv_name = "Results/meta_experiment_results.csv"


#%%
# List of hyperparameters
n_features = 100
activation_first = 'relu'
neurons = 50
hidden_layers = 1
activation = 'relu'
dropout_rate=0
optimizer = 'Adam'
learning_rate=0.0447
batch_size=64
epochs=10


# Other hyperparameters
loss_function='categorical_crossentropy'
metrics=['accuracy']
random_state=7
n_folds=3


# list of factors for the meta experiment
Method = "Definitive Screening"
Case_Study = "Spambased"
Sampling = "Random"
Cross_Validation = "k-fold"




#%%
# Define the neural net object
def define_DL_model(n_features, input_dimension, activation_first,
                    neurons, activation,hidden_layers, dropout_rate,
                    output_dimension, learning_rate, optimizer):
    
    DL_Model = Sequential()
  
    DL_Model.add(Dense(units=n_features, input_dim=input_dimension, activation=activation_first))
    for i in range(hidden_layers):
        DL_Model.add(Dense(units=neurons, activation= activation))

    DL_Model.add(Dropout(dropout_rate))

    DL_Model.add(Dense(output_dimension, activation='softmax'))

    if optimizer == 'Adam':
        DL_Model.compile(optimizer = Adam(lr=learning_rate),
                                 loss='categorical_crossentropy', metrics= ['accuracy'])

    elif optimizer == 'SGD':
        DL_Model.compile(optimizer = SGD(lr=learning_rate),
                                 loss='categorical_crossentropy', metrics= ['accuracy'])
    elif optimizer == 'Adadelta':
        DL_Model.compile(optimizer = Adadelta(lr=learning_rate),
                                 loss='categorical_crossentropy', metrics= ['accuracy'])

    return DL_Model



#%%
# def crossvalidatioçn_for_DL_model(n_features, input_dimension, activation_first,
#                                   neurons, activation,hidden_layers, dropout_rate,
#                                   output_dimension, learning_rate, optimizer,
#                                   X_train, y_train, epochs, batch_size, random_state):
  
#   model = define_DL_model(n_features, input_dimension, activation_first,
#                     neurons, activation,hidden_layers, dropout_rate,
#                     output_dimension, learning_rate, optimizer)
  
#   validation_scores, training_scores = list(), list()
#   # prepare cross validation
#   kfold = KFold(n_folds, shuffle=True, random_state=random_state)
#   # enumerate splits
#   for train_ix, test_ix in kfold.split(X_train):
#     # select rows for train and test
#     cv_trainX, cv_trainY, cv_testX, cv_testY = X_train[train_ix], y_train[train_ix], X_train[test_ix], y_train[test_ix]
# 	# fit model
#     history = model.fit(cv_trainX, cv_trainY, epochs=epochs, batch_size=batch_size, validation_data=(cv_testX, cv_testY), verbose=0)
# 	# evaluate model
#     _, modle_metric = model.evaluate(cv_testX, cv_testY, verbose=0)
#     print('> %.3f' % (modle_metric * 100.0))
# 	# stores scores
#     validation_scores.append(modle_metric)
#     training_scores.append(history)
#   print('Cross-Validation score: validation_accuracy_mean={:7.5f}'.format(np.mean(validation_scores)))
#   return validation_scores, training_scores


#%%  
      

meta_experiment_results = []
for k in range(meta_experiment_runs.shape[0]):
  run_start_time = time.time()
  print('Starting meta run{}'.format(k+1))
  meta_run = list(meta_experiment_runs.iloc[k, :])
  
  for r in range(len(meta_run)):
       
    if meta_experiment_hyperparameters[r] == 'Method':
          Method = meta_run[r]
    elif meta_experiment_hyperparameters[r] == 'Case_Study':
          Case_Study = meta_run[r]
    elif meta_experiment_hyperparameters[r] == 'Cross_Validation':
          Cross_Validation = meta_run[r]
    elif meta_experiment_hyperparameters[r] == 'Sampling':
          Sampling = meta_run[r]
  
  
  if Case_Study == "Magic Gamma":
    
    input_dimension = 10
    output_dimension = 2

    if Sampling == "Random":
      
      X = np.load("Datasets/run{}_X_tran&validation_Magic Gamma.npy".format(k+1))
      y = np.load("Datasets/run{}_y_tran&validation_Magic Gamma.npy".format(k+1))
      

    elif Sampling == "Fixed":
      X = np.load(gamma_training_validation_features_path)
      y = np.load(gamma_training_validation_response_path)
    
   
    y = to_categorical(y)
    
    
  elif Case_Study == "Spambased":
    
    input_dimension = 57
    output_dimension = 2
    
    if Sampling == "Random":
      
      X = np.load("Datasets/run{}_X_tran&validation_Spambased.npy".format(k+1))
      y = np.load("Datasets/run{}_y_tran&validation_Spambased.npy".format(k+1))  

    elif Sampling == "Fixed":
      X = np.load(spambase_training_validation_features_path)
      y = np.load(spambase_training_validation_response_path)

    y = to_categorical(y)
    
      

  run = list(solutions.iloc[k, :])
    
  for j in range(len(run)):

    if hyperparameters[j] == 'n_features':
        n_features = int(run[j])
      
    elif hyperparameters[j] == 'activation_first':
        activation_first = run[j]

    elif hyperparameters[j] == 'neurons':
        neurons = int(run[j])
      
    elif hyperparameters[j] == 'hidden_layers':
        hidden_layers = int(run[j])
            
    elif hyperparameters[j] == 'activation':
        activation = run[j]

    elif hyperparameters[j] == 'dropout_rate':
        dropout_rate = run[j]
 
    elif hyperparameters[j] == 'optimizer':
        optimizer = run[j]

    elif hyperparameters[j] == 'learning_rate':
        learning_rate = run[j]

    elif hyperparameters[j] == 'batch_size':
        batch_size = int(run[j])

    elif hyperparameters[j] == 'epochs':
        epochs = int(run[j])

        
   
    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=1000, random_state=random_state)
    DL_Model = define_DL_model(n_features, input_dimension, activation_first,
                    neurons, activation,hidden_layers, dropout_rate,
                    output_dimension, learning_rate, optimizer)
  
    DL_Model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)

    score, acc = DL_Model.evaluate(X_test, y_test,
                            batch_size=batch_size)
      
    duration_of_the_last_of_the_run = time.time() - run_start_time
    meta_experiment_results.append([k, meta_run, run, acc, duration_of_the_last_of_the_run])

DOE_results_header=['run_#','meta_factors','hyperparameters', 'accuracy','computational_time']
end_results = pd.DataFrame(meta_experiment_results)
end_results.to_csv(output_csv_name, header=DOE_results_header)
print(" The meta experiment is done, and the response estimates are stored")


#%%