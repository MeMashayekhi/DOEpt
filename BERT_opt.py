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
from utilities import bert_model_selection
from utilities import build_bert_classifier_model
from utilities import define_DL_model
from utilities import crossvalidatioçn_for_DL_model
from utilities import optimize_hyperparameters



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