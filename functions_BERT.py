#%%
import os
import numpy as np
import random
import pandas as pd
import time
from numpy import amin
from numpy import amax
from numpy import mean
from numpy import arange
from numpy import std

import tensorflow as tf
import tensorflow_hub as hub
import tensorflow_text as text
from official.nlp import optimization  # to create AdamW optimizer
tf.get_logger().setLevel('ERROR')

# from keras.utils import to_categorical

from matplotlib import pyplot
from matplotlib import pyplot as plt

from sklearn.model_selection import KFold, train_test_split, cross_val_score
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score,precision_score, recall_score, r2_score, mean_squared_error
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import precision_recall_curve, precision_score, recall_score, f1_score, accuracy_score
from sklearn.metrics import roc_curve, auc, roc_auc_score, confusion_matrix, classification_report







#%%
def global_sampling(batch_size_range, learning_rate_range,
                    dropout_rate_range): 
  """Uniformly samples a solution from the whole search space of hyperparameters.

  Args:
      batch_size_range (list of integers): Upper and lower bounds of the range.
      learning_rate_range (list of integers): Upper and lower bounds of the range.
      dropout_rate_range (list of integers): Upper and lower bounds of the range.

  Returns:
      List: A set of values for hyperparamters.
  """
  return [int(random.randrange(batch_size_range[0],batch_size_range[1])),
            float(random.uniform(learning_rate_range[0], learning_rate_range[1])),
            float(random.uniform(dropout_rate_range[0], dropout_rate_range[1]))]


#%%
def local_sampling(h_star, batch_size_range,
                   learning_rate_range, dropout_rate_range):
    
  """Generates a local sample for a given set of hyperparameters.

  Returns:
      list: A list of size 9 with values for the hyperparamters.
  """
  h_star_copy = h_star.copy()  
  
  # We find a neighborhood for the current batch size
  if h_star_copy[0] == batch_size_range[1]:
      h_star_copy[0] = batch_size_range[1] - 1
  elif h_star_copy[0] == batch_size_range[0]:
      h_star_copy[0] = batch_size_range[0] + 1
  else:
      if random.uniform(0,1) >= 0.5:
          h_star_copy[0] = h_star_copy[0] + 1
      else:
          h_star_copy[0] = h_star_copy[0] - 1            

  # We find a neighborhood for the current learning rate        
  if h_star_copy[1] >= learning_rate_range[1] - 0.01:
      h_star_copy[1] = learning_rate_range[1] - 0.01
  elif h_star_copy[1] <= learning_rate_range[0]+ 0.01:
      h_star_copy[1] = learning_rate_range[0] + 0.01
  else:
      if random.uniform(0,1) >= 0.5:
          h_star_copy[1] = h_star_copy[1] + 0.01
      else:
          h_star_copy[1] = h_star_copy[1] - 0.01  
  
  # We find a neighborhood for the current learning rate        
  if h_star_copy[2] >= dropout_rate_range[1]- 0.01:
      h_star_copy[2] = dropout_rate_range[1] - 0.01
  elif h_star_copy[2] <= dropout_rate_range[0]+ 0.01:
      h_star_copy[2] = dropout_rate_range[0] + 0.01
  else:
      if random.uniform(0,1) >= 0.5:
          h_star_copy[2] = h_star_copy[2] + 0.01
      else:
          h_star_copy[2] = h_star_copy[2] - 0.01 
  

  return h_star_copy



#%%
def cheap_sampling(batch_size_range,
                   learning_rate_range, dropout_rate_range): 
  """Generates a sample for hyperparameters from a 
     subset of the search sapace which computationally cheaper.

  Args:
      learning_rate_range (list of integers): Upper and lower bounds of the range.
      dropout_rate_range (list of integers): Upper and lower bounds of the range.
      activation_first_range (list of strings): List of all the possible strings.
      activation_hidden_range (list of strings): List of all the possible strings.
      optimizer_range (list of strings): List of all the possible strings.
  Returns:
      _type_: _description_
  """

  return [random.randint(60, 68), float(random.uniform(0.005, 0.01)), 
            float(random.uniform(0.05, 0.1))]


#%%
# def assign_hyp(hyp_names, sample):

#   """Assigns the sampled values for each hyperparameter to
#      a variable with the name of that hyperparameter.
#   """
#   for i in range(len(hyp_names)):
#     globals()[hyp_names[i]] = sample[i]
   




#%%
def get_dataset_info(dataset_name):
  """Clarifies required information
  about a dataset, such as path, dimensions, etc.

  Args:
      dataset_name (str): This script has set 13 datasets which are {"Banknote_Authentication",
      "Balance Scale", "Blood Transformation", "Climate", "Contraceptive Method Choice",
      "Electricity grid Stability", "Letter Recognition", "Magic Gamma Telescope",
      "Seeds", "Spambase", "Steel plates faults", "Wall following robot", "Wholesale Customers"}

  """
  if dataset_name == 'Banknote_Authentication':
    dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt'
    dataset_column_names = ['variance of Wavelet Transformed image', 'skewness of Wavelet Transformed image',
                         'curtosis of Wavelet Transformed image', 'entropy of image', 'class']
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
  
  elif dataset_name == "COVID19_news":
    dataset_file_path = './dataset/COVID19_news.csv'
    dataset_column_names = None
    encoding='cp1252'
    datset_header = 0
    dataset_index_col = None
    skiprows = None
    decimal =  '.'
    sep= ","
    target_column_name = ['label']
    input_dimension = 1
    output_dimension = 1
    drop_column = True
    redundant_columns = ['type', 'content']
    do_onehot_encoding = False
    normalization = False
    convert2str = True
  

  return dataset_file_path, dataset_column_names, encoding, datset_header, \
         dataset_index_col, skiprows, decimal, sep, target_column_name, \
         input_dimension, output_dimension, drop_column, redundant_columns, \
         do_onehot_encoding, normalization, convert2str



#%%
def prepare_dataset(dataset_file_path, dataset_column_names, encoding, datset_header, 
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



#%%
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


#%%
def build_bert_classifier_model(dropout_rate, tfhub_handle_preprocess, tfhub_handle_encoder):
    
    text_input = tf.keras.layers.Input(shape=(), dtype=tf.string, name='text')
    preprocessing_layer = hub.KerasLayer(tfhub_handle_preprocess, name='preprocessing')
    encoder_inputs = preprocessing_layer(text_input)
    encoder = hub.KerasLayer(tfhub_handle_encoder, trainable=True, name='BERT_encoder')
    outputs = encoder(encoder_inputs)
    
    net = outputs['pooled_output']
    net = tf.keras.layers.Dropout(0.1)(net)
    net = tf.keras.layers.Dense(32, activation="relu", name='ReLU')(net)
    net = tf.keras.layers.Dropout(dropout_rate)(net)
    net = tf.keras.layers.Dense(1, activation="sigmoid", name='classifier')(net)
    
    return tf.keras.Model(text_input, net)

#%%
def validate_hyperparameters(bert_model_name, batch_size, epochs,
                         learning_rate, dropout_rate, output_dimension,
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

    
    classifier_model = build_bert_classifier_model(dropout_rate, 
                                                   tfhub_handle_preprocess, 
                                                   tfhub_handle_encoder)
    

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

  
def multiple_val_hyp(n_val, bert_model_name, batch_size, epochs,
                         learning_rate, dropout_rate, output_dimension,
                         X_train, y_train, val_size, random_state_validation_split,
                         loss, metrics):
    """Tests the performance of a set of hyperparameters
       and reports the related accuracy.

  

    Returns:
      str: Accuracy of the DL model with the set of hyperparameters.
    """
    validation_scores = []
    for i in range(n_val):
        
    
        loss_value, accuracy = validate_hyperparameters(bert_model_name, batch_size, epochs,
                         learning_rate, dropout_rate, output_dimension,
                         X_train, y_train, val_size, random_state_validation_split,
                         loss, metrics)
        validation_scores.append(accuracy)
    
        
    return validation_scores, sum(validation_scores)/len(validation_scores), sum(validation_scores)



#%%
def crossvalidate_hyperparameters(bert_model_name, batch_size, epochs,
                         learning_rate, dropout_rate, output_dimension,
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

    
        classifier_model = build_bert_classifier_model(dropout_rate, 
                                                   tfhub_handle_preprocess, 
                                                   tfhub_handle_encoder)
    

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

# %%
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

#%%
def RBEESEC(start_run_time, dataset_name, p_g, p_l, p_b,test_size, random_state_test_split,
            random_state_validation_split, n_folds, n_iter, epochs, hyp_names,
            hidden_layers_range, batch_size_range, learning_rate_range, 
            dropout_rate_range, neurons_first_range, neurons_hidden_range,
            activation_first_range, activation_hidden_range, optimizer_range,
            m, memory, dataset_file_path, dataset_column_names, datset_header,
            dataset_index_col, skiprows, decimal, sep, target_column_name,
            input_dimension, output_dimension, drop_column, redundant_columns,
            do_onehot_encoding, X_train, X_test, y_train, y_test):

  iter_start = time.time()
  print ("Iteration {} has started".format(m))
  h_0 = global_sampling(hidden_layers_range, batch_size_range, 
                        learning_rate_range, dropout_rate_range, 
                        neurons_first_range, neurons_hidden_range, 
                        activation_first_range, activation_hidden_range, 
                        optimizer_range)
  
  for i in range(len(hyp_names)):
    globals()[hyp_names[i]]=h_0[i]


  validation_scores, average, sum = validate_hyperparameters(hidden_layers, batch_size, epochs, learning_rate,
                             dropout_rate, neurons_first, neurons_hidden,
                             activation_first, activation_hidden, optimizer,
                             input_dimension, output_dimension,
                             X_train, y_train, n_folds,random_state_validation_split)


  h_star = h_0
  f_star = average

  memory['Iteration'].append(m)
  memory['Hyp'].append(h_0)
  memory['Sum_acc'].append(sum)
  memory['Accuracy'].append(average)
  memory['Opt_hyp'].append(h_star)
  memory['Opt_acc'].append(f_star)
  memory['Num_estimates'].append(n_folds)
  memory['Iter_time'].append(time.time() - iter_start)

  m +=1

  while m <= n_iter:
    iter_start = time.time()
    print ("Iteration {} has started".format(m))
    new_sample = True

    random_number = random.uniform(0, 1)
    print("Random Number is=", random_number)

    if random_number <= p_g:
      h_m = global_sampling(hidden_layers_range, batch_size_range, 
                        learning_rate_range, dropout_rate_range, 
                        neurons_first_range, neurons_hidden_range, 
                        activation_first_range, activation_hidden_range, 
                        optimizer_range)
      print('global')
    elif p_g < random_number <= p_g + p_l:
      h_m = local_sampling(h_star, hidden_layers_range, batch_size_range,
                   learning_rate_range, dropout_rate_range, 
                   neurons_first_range, neurons_hidden_range)
      print('local')
    elif p_g + p_l < random_number <= p_g + p_l + p_b:
      h_m = cheap_sampling(learning_rate_range, dropout_rate_range, 
                    activation_first_range, activation_hidden_range, 
                    optimizer_range)
      print('cheap')
    else:
      h_m = h_star
      print('best')



    for i in range(len(hyp_names)):
      globals()[hyp_names[i]] = h_m[i]

      for i in range(len(memory['Hyp'])):
        if memory['Hyp'] [i]== h_m:
          new_sample = False
          memory['Iteration'][i]=m
          validation_scores, average, sum = validate_hyperparameters(hidden_layers, batch_size, epochs, learning_rate,
                             dropout_rate, neurons_first, neurons_hidden,
                             activation_first, activation_hidden, optimizer,
                             input_dimension, output_dimension,
                             X_train, y_train, n_folds,random_state_validation_split)
          memory['Sum_acc'][i] = memory['Sum_acc'][i] + sum
          memory['Num_estimates'][i] = memory['Num_estimates'][i] + n_folds
          memory['Accuracy'][i] = memory['Sum_acc'][i]/ memory['Num_estimates'][i]
          memory['Iter_time'].append(time.time() - iter_start)

          if  memory['Accuracy'][i] > f_star:
            f_star = memory['Accuracy'][i]
            h_star = h_m
      
          memory['Opt_hyp'].append(h_star)
          memory['Opt_acc'].append(f_star)
      
          print('memory at iteration {} with the same hyp'.format(m), memory)
    if new_sample == True:
      validation_scores, average, sum = validate_hyperparameters(hidden_layers, batch_size, epochs, learning_rate,
                             dropout_rate, neurons_first, neurons_hidden,
                             activation_first, activation_hidden, optimizer,
                             input_dimension, output_dimension,
                             X_train, y_train, n_folds,random_state_validation_split)

  
      memory['Iteration'].append(m)
      memory['Hyp'].append(h_m)
      memory['Sum_acc'].append(sum)
      memory['Accuracy'].append(average)
      memory['Num_estimates'].append(n_folds)
      memory['Iter_time'].append(time.time() - iter_start)
    
      if average > f_star:
        f_star = average
        h_star = h_m

      memory['Opt_hyp'].append(h_star)
      memory['Opt_acc'].append(f_star)
      print('memory at iteration {} with new hyp'.format(m), memory)

    m +=1

  for i in range(len(hyp_names)):
    globals()[hyp_names[i]] = h_star[i]

  accuracy = test_hyperparameters(hidden_layers, batch_size, epochs,
                         learning_rate, dropout_rate, neurons_first,
                         neurons_hidden, activation_first, activation_hidden,
                         optimizer, input_dimension, output_dimension,
                         X_train, X_test, y_train, y_test)

  memory['Iteration'].append('test_run')
  memory['Hyp'].append(h_star)
  memory['Sum_acc'].append("N_A")
  memory['Accuracy'].append("N_A")
  memory['Num_estimates'].append("N_A")
  memory['Iter_time'].append(time.time() - start_run_time)
  memory['Opt_hyp'].append(h_star)
  memory['Opt_acc'].append(accuracy)

  results = pd.DataFrame.from_dict(memory, orient='index')
  results = results.transpose()
  results.to_csv('./results/SO/{}_Pg{}_Pl{}_Pb{}_{}runs.csv'.format(dataset_name,p_g,p_l,p_b, n_iter), 
               index = False, header = True) 