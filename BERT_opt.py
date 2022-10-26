import numpy as np
import pandas as pd
import os
from numpy import mean
import time
from numpy import std
from numpy import arange
from sklearn import linear_model
import statsmodels.api as sm
from scipy.optimize import minimize
from scipy.optimize import minimize_scalar
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve, precision_score, recall_score, f1_score, accuracy_score
from sklearn.metrics import roc_curve, auc, roc_auc_score, confusion_matrix, classification_report

import tensorflow as tf
import tensorflow_hub as hub
import tensorflow_text as text
from official.nlp import optimization  # to create AdamW optimizer

import seaborn as sns
import matplotlib.pyplot as plt

tf.get_logger().setLevel('ERROR')



from utilities import prepare_BERT_dataset
from utilities import BERT_model_selection
from utilities import build_BERT_classifier_model
from utilities import validate_BERT_hyperparameters
from utilities import multiple_val_BERT_hyp
from utilities import crossvalidate_BERT_hyperparameters
from utilities import optimize_BERT_hyperparameters



start_run_time = time.time()

#BERT parameters
bert_model_name = 'small_bert/bert_en_uncased_L-4_H-512_A-8'
loss = tf.keras.losses.BinaryCrossentropy(from_logits=False)
metrics = tf.metrics.BinaryAccuracy()
epochs=1

hyperparamters_dic = {"hidden_layers":[1,11], "batch_size":[32,257],
                      "learning_rate":[0.0001, 0.6],"dropout_rate":[0, 0.5],
                      "neurons":[50,201], "activation_first":['relu', 'tanh'],
                       "activation":['relu', 'tanh'], "optimizer":["Adam", 'SGD']}

# Splitting parameters
train_size = 0.5
test_size = 0.3
val_size=0.2
n_folds = 2
random_state_test_split = 3
random_state_validation_split = 7

# Dataset parameters
dataset_name = "COVID19_news"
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
is_regression = False


X_train, X_test, y_train, y_test = prepare_BERT_dataset(dataset_file_path, dataset_column_names, encoding, datset_header, 
         dataset_index_col, skiprows, decimal, sep, target_column_name, 
         input_dimension, output_dimension, drop_column, redundant_columns, 
         do_onehot_encoding, normalization, convert2str, test_size, random_state_test_split)

print('Train&validation: Predictors_shape=%s, Response_shape=%s' % (X_train.shape, y_train.shape))
print('Test: Predictors_shape=%s, Response_shape=%s' % (X_test.shape, y_test.shape))


hyperparamters_dic = {"batch_size":[32,96], "learning_rate":[0.00001, 0.01],
                      "dropout_rate_first":[0, 0.1], "dropout_rate_last":[0, 0.1],
                      "neurons":[24,48]}

# batch_size_range =[32,96]
# learning_rate_range =[0.00001, 0.01]
# dropout_rate_first_range =[0, 0.1]
# dropout_rate_last_range =[0, 0.1]
# neurons = [24, 48]
# epochs = [10, 20]

ffv_design = gsd(levels = [2, 2, 2, 2, 2], reduction = 2)  


ffv_design_list = ffv_design.tolist()


for i in range(len(ffv_design_list)):
    for j in range(len(hyperparamters_dic.keys())):
        if ffv_design_list[i][j]==0:
            ffv_design_list[i][j]= hyperparamters_dic[list(hyperparamters_dic.keys())[j]][0]
        elif ffv_design_list[i][j]==1:
            ffv_design_list[i][j]= hyperparamters_dic[list(hyperparamters_dic.keys())[j]][1]


doe_runs = []
# for run in fractional_factorial_design:
for i in range(0,2):
    run = ffv_design_list[i]
    
    
    batch_size, learning_rate, dropout_rate_first,\
         dropout_rate_last, neurons = run[0], run[1], run[2], run[3], run[4]
    validation_scores, average, sum_acc =  crossvalidate_BERT_hyperparameters(bert_model_name, batch_size, epochs,
                         learning_rate, dropout_rate_first, neurons, dropout_rate_last, output_dimension,
                         X_train, y_train, n_folds, random_state_validation_split,
                         loss, metrics)
    doe_runs.append([ffv_design.tolist()[i][0],\
                     ffv_design.tolist()[i][1], ffv_design.tolist()[i][2],\
                     ffv_design.tolist()[i][3], ffv_design.tolist()[i][4], average])


experimental_runs = pd.DataFrame(doe_runs, columns=['batch_size', 'learning_rate', 'dropout_rate_first',\
         'dropout_rate_last', 'neuron', 'accuracy'])

predictors = experimental_runs[['batch_size', 'learning_rate', 'dropout_rate_first',\
         'dropout_rate_last', 'neuron']]
response = experimental_runs[["accuracy"]]

opt_batch_size, opt_learning_rate, \
    opt_dropout_rate_first, opt_dropout_rate_first, opt_neurons = optimize_BERT_hyperparameters(predictors, response, hyperparamters_dic) 