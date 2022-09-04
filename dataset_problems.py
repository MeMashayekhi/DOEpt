#%%
import numpy as np
import pandas as pd
from numpy import mean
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
from keras.optimizers import SGD, Adam, Adadelta
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score,precision_score, recall_score
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical





#%%   Balance Scale (64%-87%)

# dataset_name = 'balance_scale'
# dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/balance-scale/balance-scale.data'
# dataset_column_names = ['class', 'left_weight',
#                          'left_distance', 'right_weight', 'right_distance']
# datset_header = None
# dataset_index_col = None
# skiprows = None
# decimal =  '.'
# sep= ","
# target_column_name = ['class']
# input_dimension = 4
# output_dimension = 3
# drop_column = False
# redundant_columns = []
# do_onehot_encoding = True
# is_regression = False


#%%  Banknote_Authentication (89%-94%)

# dataset_name = 'banknote_authentication'
# dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt'
# dataset_column_names = ['variance_of_wavelet_transformed_image', 'skewness_of_wavelet_transformed_image',
#                          'curtosis_of_wavelet_transformed_image', 'entropy_of_image', 'class']
# datset_header = None
# dataset_index_col = None
# skiprows = None
# decimal =  '.'
# sep = ','
# target_column_name = ['class']
# input_dimension = 4
# output_dimension = 2
# drop_column = False
# redundant_columns = []
# do_onehot_encoding = True
# is_regression = False



#%%   Blood Transformation (75% to 77%)

# dataset_name = 'blood_transformation'
# dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/blood-transfusion/transfusion.data'
# dataset_column_names = None

# datset_header = 0
# dataset_index_col = None
# skiprows = None
# decimal =  '.'
# sep= ","
# target_column_name = ['whether he/she donated blood in March 2007']
# input_dimension = 4
# output_dimension = 2
# drop_column = False
# redundant_columns = []
# do_onehot_encoding = True
# is_regression = False


#%%  Climate (91%)

# dataset_name = 'climate'
# dataset_file_path = 'https://datahub.io/machine-learning/climate-model-simulation-crashes/r/climate-model-simulation-crashes.csv'
# dataset_column_names = None #[str(x) for x in range(20 + 1)]

# datset_header = [0]
# dataset_index_col = None
# skiprows = None
# decimal =  '.'
# sep= ","
# target_column_name = ['Class']
# input_dimension = 18
# output_dimension = 2
# drop_column = True
# redundant_columns = ["V1", 'V2']
# do_onehot_encoding = True
# is_regression = False


#%%   Contraceptive Method Choice (48%)

# dataset_name = 'contraceptive_method_choice'
# dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/cmc/cmc.data'
# dataset_column_names = ['wife_age','wife_education',
#                         'husband_education','number_of_children_ever_born',
#                         'wife_religion','wife_now_working?',
#                         'husband_occupation','standard_of_living_index',
#                         'media_exposure','class']
# datset_header = None
# dataset_index_col = None
# skiprows = None
# decimal =  '.'
# sep= ","
# target_column_name = ['class']
# input_dimension = 9
# output_dimension = 3
# drop_column = False
# redundant_columns = []
# do_onehot_encoding = True
# is_regression = False



#%%    Electricity grid Stability(84%-93%)

# Classification:

# dataset_name = 'electricity_grid_stability_classification'
# dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00471/Data_for_UCI_named.csv'
# dataset_column_names = None
# datset_header = [0]
# dataset_index_col = None
# skiprows = None
# decimal =  '.'
# sep = ','
# target_column_name = ['stabf']
# input_dimension = 12
# output_dimension = 2
# drop_column = True
# redundant_columns = ['stab']
# do_onehot_encoding = True
# is_regression = False

# Regression:

# dataset_name = 'electricity_grid_stability_regression'
# dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00471/Data_for_UCI_named.csv'
# dataset_column_names = None
# datset_header = [0]
# dataset_index_col = None
# skiprows = None
# decimal =  '.'
# sep = ','
# target_column_name = ['stab']
# input_dimension = 12
# output_dimension = 1
# drop_column = True
# redundant_columns = ['stabf']
# do_onehot_encoding = False
# is_regression = True



#%%   Letter Recognition (NA, 74%)

# dataset_name = 'letter_recognition'
# dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/letter-recognition/letter-recognition.data'
# dataset_column_names = [str(x) for x in range(16 + 1)]

# datset_header = None
# dataset_index_col = None
# skiprows = None
# decimal =  '.'
# sep= ","
# target_column_name = ['0']
# input_dimension = 16
# output_dimension = 26
# drop_column = False
# redundant_columns = []
# do_onehot_encoding = True
# is_regression = False



#%%   Magic Gamma Telescope (NA, 84%)

# dataset_name = 'magic_gamma_telescope'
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
# is_regression = False



#%% Parkinsons Telemonitoring

# dataset_name = 'parkinsons_telemonitoring'
# dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/telemonitoring/parkinsons_updrs.data'
# dataset_column_names = None
# datset_header = [0]
# dataset_index_col = None
# skiprows = None
# decimal =  '.'
# sep = ','
# target_column_name = ['motor_UPDRS', 'total_UPDRS']
# input_dimension = 19
# output_dimension = 2
# drop_column = True
# redundant_columns = ['subject#']
# do_onehot_encoding = False
# is_regression = True


#%% Red Wine Quality (Regression)

# dataset_name = 'red_wine_quality'
# dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv'
# dataset_column_names = None
# datset_header = [0]
# dataset_index_col = None
# skiprows = None
# decimal =  '.'
# sep = ';'
# target_column_name = ['quality']
# input_dimension = 11
# output_dimension = 1
# drop_column = True
# redundant_columns = []
# do_onehot_encoding = False
# is_regression = True

#%%  Seeds (89%)

# dataset_name = 'seeds'
# dataset_file_path = 'http://archive.ics.uci.edu/ml/machine-learning-databases/00236/seeds_dataset.txt'
# dataset_column_names = [str(x) for x in range(7 + 1)]

# datset_header = None
# dataset_index_col = None
# skiprows = [7, 35, 60, 68, 106, 135, 169, 170, 172, 201, 203]
# decimal =  '.'
# sep= "\t"
# target_column_name = ['7']
# input_dimension = 7
# output_dimension = 3
# drop_column = False
# redundant_columns = []
# do_onehot_encoding = True
# is_regression = False



#%%   Spambase (84%)

# dataset_name = 'spambase'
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
# is_regression = False


#%%   Wall following robot (94%)

# dataset_name = 'wall_following_robot'
# dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00194/sensor_readings_24.data'
# dataset_column_names = [str(x) for x in range(24 + 1)]

# datset_header = None
# dataset_index_col = None
# skiprows = None
# decimal =  '.' 
# sep= ","
# target_column_name = ['24']
# input_dimension = 24
# output_dimension = 4
# drop_column = False
# redundant_columns = []
# do_onehot_encoding = True
# is_regression = False



#%% White Wine Quality (Regression)

# dataset_name = 'white_wine_quality'
# dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv'
# dataset_column_names = None
# datset_header = [0]
# dataset_index_col = None
# skiprows = None
# decimal =  '.'
# sep = ';'
# target_column_name = ['quality']
# input_dimension = 11
# output_dimension = 1
# drop_column = True
# redundant_columns = []
# do_onehot_encoding = False
# is_regression = True


#%%  Wholesale Customers (89%)

dataset_name = 'wholesale_customers'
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


test_size = 0.2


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
if drop_column:
  for i in redundant_columns:
    df.drop(i, inplace=True, axis=1)

df.head()


#%%
# Covert categorical classes t integer values
if is_regression == False:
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
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
print('Train: X=%s, y=%s' % (X_train.shape, y_train.shape))
print('Test: X=%s, y=%s' % (X_test.shape, y_test.shape))



#%%
# Perform onehot encoding for better classification
if do_onehot_encoding:
  y_train = to_categorical(y_train)
  y_test = to_categorical(y_test)

print('Response: training=%s, testing=%s' % (y_train.shape, y_test.shape))



#%%
DL_Model = Sequential()
  
DL_Model.add(Dense(units=n_features, input_dim=input_dimension, activation=activation_first))
for i in range(hidden_layers):
    DL_Model.add(Dense(units=neurons, activation= activation))

DL_Model.add(Dropout(dropout_rate))

if is_regression:
    DL_Model.add(Dense(output_dimension, activation='linear'))
else:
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



#%% 
validation_losses, validation_metrics, training_history = list(), list(), list()
# prepare cross validation
kfold = KFold(3, shuffle=True, random_state=7)
# enumerate splits
for train_ix, test_ix in kfold.split(X_train):
    # select rows for train and test
    cv_trainX, cv_trainY, cv_testX, cv_testY = X_train[train_ix], y_train[train_ix], X_train[test_ix], y_train[test_ix]
	# fit model
    history = DL_Model.fit(cv_trainX, cv_trainY, epochs=epochs, batch_size=batch_size, validation_data=(cv_testX, cv_testY),                               verbose=0)
	# evaluate model
    model_loss, modle_metric = DL_Model.evaluate(cv_testX, cv_testY, verbose=0)
    print('> %.3f' % (modle_metric * 100.0))
	# stores scores
    validation_losses.append(model_loss)
    validation_metrics.append(modle_metric)
    training_history.append(history)
print('Cross-Validation loss ={:7.5f}'.format(np.mean(validation_losses)))
print(validation_losses, validation_metrics, training_history)

#%%
# Train the model on the training set
DL_Model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)


# %%
# Test the trained neural network on the test set
loss, metric = DL_Model.evaluate(X_test, y_test,
                            batch_size=batch_size)

#%%
# report the results
print('Test set loss score:', loss)
print('Test set metric:', metric)


# %%
def define_DL_model(n_features, input_dimension, activation_first,
                    neurons, activation,hidden_layers, dropout_rate,
                    output_dimension, learning_rate, is_regression, optimizer):
    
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
                                  output_dimension, learning_rate, optimizer,
                                  X_train, y_train, epochs, batch_size, random_state, n_folds):
  
  model = define_DL_model(n_features, input_dimension, activation_first,
                    neurons, activation,hidden_layers, dropout_rate,
                    output_dimension, learning_rate, optimizer)
  
  validation_losses, validation_metrics, training_history = list(), list(), list()
  # prepare cross validation
  kfold = KFold(n_folds, shuffle=True, random_state=random_state)
  # enumerate splits
  for train_ix, test_ix in kfold.split(X_train):
    # select rows for train and test
    cv_trainX, cv_trainY, cv_testX, cv_testY = X_train[train_ix], y_train[train_ix], X_train[test_ix], y_train[test_ix]
	# fit model
    history = model.fit(cv_trainX, cv_trainY, epochs=epochs, batch_size=batch_size, validation_data=(cv_testX, cv_testY),                               verbose=0)
	# evaluate model
    model_loss, modle_metric = model.evaluate(cv_testX, cv_testY, verbose=0)
    print('> %.3f' % (modle_metric * 100.0))
	# stores scores
    validation_losses.append(model_loss)
    validation_metrics.append(modle_metric)
    training_history.append(history)
  print('Cross-Validation loss ={:7.5f}'.format(np.mean(validation_losses)))
  return validation_losses, validation_metrics, training_history