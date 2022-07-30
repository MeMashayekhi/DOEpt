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
from functions import load_run_DOE



#%%
# experimental_runs_path = "JMP/definitive_screening_design.csv"
# experimental_runs_path = "JMP/full_factorial.csv"
# experimental_runs_path = "JMP/fractional_factorial_resV.csv"
experimental_runs_path = "JMP/fractional_factorial_resIV.csv"

loss_function='categorical_crossentropy'
metrics=['accuracy']
experimental_runs = pd.read_csv(experimental_runs_path)
random_state=7
n_folds=3
train_size = 1500
output_csv_name='fractional_factorial_resIV_42run_3fold_spambase.csv'
DOE_results_header=['runs', 'cvscores','mean_acc', 'acc_cv_std', 'computational_time']

hyperparameters = list(experimental_runs.columns.values)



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



#%%   Magic Gamma Telescope (84%, 86%)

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



#%%   Spambase (84%)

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
def crossvalidatioçn_for_DL_model(n_features, input_dimension, activation_first,
                                  neurons, activation,hidden_layers, dropout_rate,
                                  output_dimension, learning_rate, optimizer,
                                  X_train, y_train, epochs, batch_size, random_state):
  
  model = define_DL_model(n_features, input_dimension, activation_first,
                    neurons, activation,hidden_layers, dropout_rate,
                    output_dimension, learning_rate, optimizer)
  
  validation_scores, training_scores = list(), list()
  # prepare cross validation
  kfold = KFold(n_folds, shuffle=True, random_state=random_state)
  # enumerate splits
  for train_ix, test_ix in kfold.split(X_train):
    # select rows for train and test
    cv_trainX, cv_trainY, cv_testX, cv_testY = X_train[train_ix], y_train[train_ix], X_train[test_ix], y_train[test_ix]
	# fit model
    history = model.fit(cv_trainX, cv_trainY, epochs=epochs, batch_size=batch_size, validation_data=(cv_testX, cv_testY), verbose=0)
	# evaluate model
    _, modle_metric = model.evaluate(cv_testX, cv_testY, verbose=0)
    print('> %.3f' % (modle_metric * 100.0))
	# stores scores
    validation_scores.append(modle_metric)
    training_scores.append(history)
  print('Cross-Validation score: validation_accuracy_mean={:7.5f}'.format(np.mean(validation_scores)))
  return validation_scores, training_scores


#%%
def load_run_DOE(experimental_runs, hyperparameters,
                 n_features, input_dimension, activation_first,
                 neurons, activation,hidden_layers, dropout_rate,
                 output_dimension, learning_rate, optimizer,
                 X_train, y_train, epochs, batch_size,
                 output_csv_name, DOE_results_header,
                 random_state):
    
      
  # Make sure that to remove the response column  
  custom_design = experimental_runs
  doe_run_results_for_3fold_random = []
  for i in range(custom_design.shape[0]):
  
    run_start_time = time.time()
    run = list(custom_design.iloc[i, :])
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
      
    

    cvscores, _ = crossvalidatioçn_for_DL_model(n_features, input_dimension, activation_first,
                                  neurons, activation,hidden_layers, dropout_rate,
                                  output_dimension, learning_rate, optimizer,
                                  X_train, y_train, epochs, batch_size, random_state)
                                               
    duration_of_the_last_of_the_run = time.time() - run_start_time
    doe_run_results_for_3fold_random.append([run,
                                           cvscores, np.mean(cvscores),np.std(cvscores),
                                           duration_of_the_last_of_the_run])
  end_results = pd.DataFrame(doe_run_results_for_3fold_random)
  end_results.to_csv(output_csv_name, header=DOE_results_header)
  print(" The DOE runs have been run, and the response estimates are stored")



#%%
# Create a dataframe from the dataset
df = pd.read_csv(dataset_file_path,
                       header = datset_header, names=dataset_column_names,
                       index_col=dataset_index_col, decimal = decimal,
                       skiprows=skiprows, sep=sep)

df.head()


#%%
df.describe()



#%%
# Drop redundant columns
if drop_column == True:
  for i in redundant_columns:
    df.drop(i, inplace=True, axis=1)

df.head()


#%%
# Covert categorical classes t integer values
i = 0
class_to_int = {}
for name, group in df.groupby(target_column_name):
  class_to_int[name] = i
  i +=1
df[target_column_name[0]].replace(class_to_int, inplace=True)

df.head()



#%%
# Count the unique values of the target
df[target_column_name].value_counts()




# %%
# Clarify list predictors and targets
predictors = list(set(list(df.columns))-set(target_column_name))
df[predictors]=(df[predictors] - df[predictors].min())/(df[predictors].max()- df[predictors].min())
X = df[predictors].values
y = df[target_column_name].values
[X.shape, y.shape]



#%%
[np.min(X), np.max(X)]


#%%
# Randomly split the data to training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=train_size, random_state=random_state)
print('Train: X=%s, y=%s' % (X_train.shape, y_train.shape))
print('Test: X=%s, y=%s' % (X_test.shape, y_test.shape))



#%%
# Perform onehot encoding for better classification
if do_onehot_encoding == True:
  y_train = to_categorical(y_train)
  y_test = to_categorical(y_test)

print('Response: training=%s, testing=%s' % (y_train.shape, y_test.shape))



#%%
load_run_DOE(experimental_runs=experimental_runs, hyperparameters=hyperparameters,
                 n_features=n_features, input_dimension=input_dimension, activation_first=activation_first,
                 neurons=neurons, activation=activation,hidden_layers=hidden_layers, dropout_rate=dropout_rate,
                 output_dimension=output_dimension, learning_rate=learning_rate, optimizer=optimizer,
                 X_train=X_train, y_train=y_train, epochs=epochs, batch_size=batch_size,
                 output_csv_name=output_csv_name, DOE_results_header=DOE_results_header,
                 random_state=random_state)


#%%
# Optimal hyperparameter settings
# List of hyperparameters
n_features = 100
activation_first = 'relu'
neurons = 125
hidden_layers = 3
activation = 'relu'
dropout_rate=0.25
optimizer = 'SGD'
learning_rate=0.300005
batch_size=160
epochs=10



#%%
optimal_model = define_DL_model(n_features, input_dimension, activation_first,
                    neurons, activation,hidden_layers, dropout_rate,
                    output_dimension, learning_rate, optimizer)


#%%
optimal_model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)


#%%
score, acc = optimal_model.evaluate(X_test, y_test,
                            batch_size=batch_size)

#%%
# report the results
print('Test score:', score)
print('Test accuracy:', acc)

#%%