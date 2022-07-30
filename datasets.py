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
from keras.optimizers import SGD, Adam
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score,precision_score, recall_score
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical




#%%  Banknote_Authentication (89%-94%)

# dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt'
# dataset_column_names = ['variance of Wavelet Transformed image', 'skewness of Wavelet Transformed image',
#                          'curtosis of Wavelet Transformed image', 'entropy of image', 'class']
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



#%%   Balance Scale (64%-87%)

# dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/balance-scale/balance-scale.data'
# dataset_column_names = ['class', 'Left-Weight',
#                          'Left-Distance', 'Right-Weight', 'Right-Distance']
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



#%%   Contraceptive Method Choice (48%)

# dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/cmc/cmc.data'
# dataset_column_names = ['Wife age','Wife education',
#                         'Husband education','Number of children ever born',
#                         ' Wife religion','Wife now working?',
#                         'Husband occupation','Standard-of-living index',
#                         'Media exposure','class']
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




#%%   Wall following robot (94%)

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



#%%   Blood Transformation (75% to 77%)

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



#%%  Climate (91%)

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


#%%    Electricity grid Stability(84%-93%)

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



#%%   Letter Recognition (NA, 74%)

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



#%%   Magic Gamma Telescope (NA, 84%)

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

#%% Pipe 1 (93%)

# dataset_file_path = 'pipe_1.csv'
# dataset_column_names = None

# datset_header = [0]
# dataset_index_col = None
# skiprows = None
# decimal =  '.'
# sep= ","
# target_column_name = ['response']
# input_dimension = 21
# output_dimension = 2
# drop_column = False
# redundant_columns = []
# do_onehot_encoding = True


#%%  Pipe 2 (95%)

# dataset_file_path = 'pipe_2.csv'
# dataset_column_names = None

# datset_header = [0]
# dataset_index_col = None
# skiprows = None
# decimal =  '.'
# sep= ","
# target_column_name = ['response']
# input_dimension = 21
# output_dimension = 2
# drop_column = False
# redundant_columns = []
# do_onehot_encoding = True


#%%  Pipe 3 (94%)

# dataset_file_path = 'pipe_3.csv'
# dataset_column_names = None

# datset_header = [0]
# dataset_index_col = None
# skiprows = None
# decimal =  '.'
# sep= ","
# target_column_name = ['response']
# input_dimension = 21
# output_dimension = 2
# drop_column = False
# redundant_columns = []
# do_onehot_encoding = True



#%%  Seeds (89%)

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


#%%   Spambase (84%)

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


#%%%  Steel plates faults (100%)

# dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00198/Faults.NNA'
# dataset_column_names = ['X_Minimum', 'X_Maximum', 'Y_Minimum',
#                         'Y_Maximum', 'Pixels_Areas', 'X_Perimeter',
#                         'Y_Perimeter','Sum_of_Luminosity', 'Minimum_of_Luminosity',
#                         'Maximum_of_Luminosity', 'Length_of_Conveyer', 'TypeOfSteel_A300',
#                         'TypeOfSteel_A400', 'Steel_Plate_Thickness', 'Edges_Index',
#                         'Empty_Index', 'Square_Index','Outside_X_Index',
#                         'Edges_X_Index', 'Edges_Y_Index', 'Outside_Global_Index',
#                         'LogOfAreas', 'Log_X_Index', 'Log_Y_Index', 'Orientation_Index',
#                         'Luminosity_Index', 'SigmoidOfAreas',
#                         'Pastry', 'Z_Scratch', 'K_Scatch', 'Stains',
#                         'Dirtiness', 'Bumps', 'Other_Faults']

# datset_header = None
# dataset_index_col = None
# skiprows = None
# decimal =  '.'
# sep= "\t"
# target_column_name = ['Pastry', 'Z_Scratch', 'K_Scatch', 'Stains', 'Dirtiness',
#                        'Bumps', 'Other_Faults']
# input_dimension = 27
# output_dimension = 7
# drop_column = False
# redundant_columns = []
# do_onehot_encoding = False


#%%  Wholesale Customers (89%)

# dataset_file_path = 'http://archive.ics.uci.edu/ml/machine-learning-databases/00292/Wholesale%20customers%20data.csv'
# dataset_column_names = None
# datset_header = 0
# dataset_index_col = None
# skiprows = None
# decimal =  '.'
# sep= ","
# target_column_name = ['Region']
# input_dimension = 6
# output_dimension = 3
# drop_column = True
# redundant_columns = ['Channel']
# do_onehot_encoding = True



#%%
# List of hyperparameters
hidden_layers = 1
epochs=20
batch_size=264
learning_rate=0.0447
dropout_rate=4.2338e-06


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
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
print('Train: X=%s, y=%s' % (X_train.shape, y_train.shape))
print('Test: X=%s, y=%s' % (X_test.shape, y_test.shape))



#%%
# Perform onehot encoding for better classification
if do_onehot_encoding == True:
  y_train = to_categorical(y_train)
  y_test = to_categorical(y_test)

print('Response: training=%s, testing=%s' % (y_train.shape, y_test.shape))





#%%
# Define the neural net object
DL_Model = Sequential()
  
DL_Model.add(Dense(100, input_dim=input_dimension, activation='relu'))
for i in range(hidden_layers):
  DL_Model.add(Dense(50, activation= 'relu'))

DL_Model.add(Dropout(dropout_rate))

DL_Model.add(Dense(output_dimension, activation='softmax'))

DL_Model.compile(optimizer = Adam(lr=learning_rate),
                                 loss='categorical_crossentropy', metrics= ['accuracy'])


#%%
# Train the model on the training set
DL_Model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)


# %%
# Test the trained neural network on the test set
score, acc = DL_Model.evaluate(X_test, y_test,
                            batch_size=batch_size)

#%%
# report the results
print('Test score:', score)
print('Test accuracy:', acc)


# %%
