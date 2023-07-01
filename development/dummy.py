#%%
import numpy as np
import pandas as pd
import json
from pathlib import Path


dict_1 = dict(
    dataset_name = 'balance_scale',
    dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/balance-scale/balance-scale.data',
    dataset_column_names = [
        'class', 'left_weight',
        'left_distance', 'right_weight', 'right_distance'
    ],
    datset_header = None,
    dataset_index_col = None,
    skiprows = None,
    decimal =  '.',
    sep= ",",
    target_column_name = ['class'],
    input_dimension = 4,
    output_dimension = 3,
    drop_column = False,
    redundant_columns = [],
    do_onehot_encoding = True,
    is_regression = False,
    training_idx = None,
    test_idx = None
)



dict_2 = dict(
    dataset_name = 'banknote_authentication',
    dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt',
    dataset_column_names = [
        'variance_of_wavelet_transformed_image', 'skewness_of_wavelet_transformed_image',
        'curtosis_of_wavelet_transformed_image', 'entropy_of_image', 'class'
    ],
    datset_header = None,
    dataset_index_col = None,
    skiprows = None,
    decimal =  '.',
    sep = ',',
    target_column_name = ['class'],
    input_dimension = 4,
    output_dimension = 2,
    drop_column = False,
    redundant_columns = [],
    do_onehot_encoding = True,
    is_regression = False,
    training_idx = None,
    test_idx = None
)

dict_3 = dict(
    dataset_name = 'blood_transformation',
    dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/blood-transfusion/transfusion.data',
    dataset_column_names = None,
    datset_header = 0,
    dataset_index_col = None,
    skiprows = None,
    decimal =  '.',
    sep= ",",
    target_column_name = ['whether he/she donated blood in March 2007'],
    input_dimension = 4,
    output_dimension = 2,
    drop_column = False,
    redundant_columns = [],
    do_onehot_encoding = True,
    is_regression = False,
    training_idx = None,
    test_idx = None
)

dict_4 = dict(
    dataset_name = 'climate',
    dataset_file_path = 'https://datahub.io/machine-learning/climate-model-simulation-crashes/r/climate-model-simulation-crashes.csv',
    dataset_column_names = None,
    datset_header = [0],
    dataset_index_col = None,
    skiprows = None,
    decimal =  '.',
    sep= ",",
    target_column_name = ['Class'],
    input_dimension = 18,
    output_dimension = 2,
    drop_column = True,
    redundant_columns = ["V1", 'V2'],
    do_onehot_encoding = True,
    is_regression = False,
    training_idx = None,
    test_idx = None
)


dict_5 = dict(
    dataset_name = 'contraceptive_method_choice',
    dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/cmc/cmc.data',
    dataset_column_names = ['wife_age','wife_education',
                            'husband_education','number_of_children_ever_born',
                            'wife_religion','wife_now_working?',
                            'husband_occupation','standard_of_living_index',
                            'media_exposure','class'],
    datset_header = None,
    dataset_index_col = None,
    skiprows = None,
    decimal =  '.',
    sep= ",",
    target_column_name = ['class'],
    input_dimension = 9,
    output_dimension = 3,
    drop_column = False,
    redundant_columns = [],
    do_onehot_encoding = True,
    is_regression = False,
    training_idx = None,
    test_idx = None
)


dict_6 = dict(
    dataset_name = 'electricity_grid_stability_classification',
    dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00471/Data_for_UCI_named.csv',
    dataset_column_names = None,
    datset_header = [0],
    dataset_index_col = None,
    skiprows = None,
    decimal =  '.',
    sep = ',',
    target_column_name = ['stabf'],
    input_dimension = 12,
    output_dimension = 2,
    drop_column = True,
    redundant_columns = ['stab'],
    do_onehot_encoding = True,
    is_regression = False,
    training_idx = None,
    test_idx = None
)


dict_7 = dict(
    dataset_name = 'electricity_grid_stability_regression',
    dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00471/Data_for_UCI_named.csv',
    dataset_column_names = None,
    datset_header = [0],
    dataset_index_col = None,
    skiprows = None,
    decimal =  '.',
    sep = ',',
    target_column_name = ['stab'],
    input_dimension = 12,
    output_dimension = 1,
    drop_column = True,
    redundant_columns = ['stabf'],
    do_onehot_encoding = False,
    is_regression = True,
    training_idx = None,
    test_idx = None
)

dict_8 = dict(
    dataset_name = 'letter_recognition',
    dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/letter-recognition/letter-recognition.data',
    dataset_column_names = [str(x) for x in range(16 + 1)],
    datset_header = None,
    dataset_index_col = None,
    skiprows = None,
    decimal =  '.',
    sep= ",",
    target_column_name = ['0'],
    input_dimension = 16,
    output_dimension = 26,
    drop_column = False,
    redundant_columns = [],
    do_onehot_encoding = True,
    is_regression = False,
    training_idx = None,
    test_idx = None
)


dict_9 = dict(
    dataset_name = 'magic_gamma_telescope',
    dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/magic/magic04.data',
    dataset_column_names = [str(x) for x in range(10 + 1)],
    datset_header = None,
    dataset_index_col = None,
    skiprows = None,
    decimal =  '.',
    sep= ",",
    target_column_name = ['10'],
    input_dimension = 10,
    output_dimension = 2,
    drop_column = False,
    redundant_columns = [],
    do_onehot_encoding = True,
    is_regression = False,
    training_idx = None,
    test_idx = None
)

dict_10 = dict(
    dataset_name = 'parkinsons_telemonitoring',
    dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/telemonitoring/parkinsons_updrs.data',
    dataset_column_names = None,
    datset_header = [0],
    dataset_index_col = None,
    skiprows = None,
    decimal =  '.',
    sep = ',',
    target_column_name = ['motor_UPDRS', 'total_UPDRS'],
    input_dimension = 19,
    output_dimension = 2,
    drop_column = True,
    redundant_columns = ['subject#'],
    do_onehot_encoding = False,
    is_regression = True,
    training_idx = None,
    test_idx = None
)

dict_11 = dict(
    dataset_name = 'red_wine_quality',
    dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv',
    dataset_column_names = None,
    datset_header = [0],
    dataset_index_col = None,
    skiprows = None,
    decimal =  '.',
    sep = ';',
    target_column_name = ['quality'],
    input_dimension = 11,
    output_dimension = 1,
    drop_column = True,
    redundant_columns = [],
    do_onehot_encoding = False,
    is_regression = True,
    training_idx = None,
    test_idx = None
)

dict_12 = dict(
    dataset_name = 'seeds',
    dataset_file_path = 'http://archive.ics.uci.edu/ml/machine-learning-databases/00236/seeds_dataset.txt',
    dataset_column_names = [str(x) for x in range(7 + 1)],
    datset_header = None,
    dataset_index_col = None,
    skiprows = [7, 35, 60, 68, 106, 135, 169, 170, 172, 201, 203],
    decimal =  '.',
    sep= "\t",
    target_column_name = ['7'],
    input_dimension = 7,
    output_dimension = 3,
    drop_column = False,
    redundant_columns = [],
    do_onehot_encoding = True,
    is_regression = False,
    training_idx = None,
    test_idx = None
)

dict_13 = dict(
dataset_name = 'spambase',
dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/spambase/spambase.data',
dataset_column_names = [str(x) for x in range(57 + 1)],
datset_header = None,
dataset_index_col = None,
skiprows = None,
decimal =  '.',
sep= ",",
target_column_name = ['57'],
input_dimension = 57,
output_dimension = 2,
drop_column = False,
redundant_columns = [],
do_onehot_encoding = True,
is_regression = False,
training_idx = None,
    test_idx = None
)

dict_14 = dict(
    dataset_name = 'wall_following_robot',
    dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00194/sensor_readings_24.data',
    dataset_column_names = [str(x) for x in range(24 + 1)],
    datset_header = None,
    dataset_index_col = None,
    skiprows = None,
    decimal =  '.',
    sep= ",",
    target_column_name = ['24'],
    input_dimension = 24,
    output_dimension = 4,
    drop_column = False,
    redundant_columns = [],
    do_onehot_encoding = True,
    is_regression = False,
    training_idx = None,
    test_idx = None
)

dict_15 = dict(
    dataset_name = 'white_wine_quality',
    dataset_file_path = 'https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv',
    dataset_column_names = None,
    datset_header = [0],
    dataset_index_col = None,
    skiprows = None,
    decimal =  '.',
    sep = ';',
    target_column_name = ['quality'],
    input_dimension = 11,
    output_dimension = 1,
    drop_column = True,
    redundant_columns = [],
    do_onehot_encoding = False,
    is_regression = True,
    training_idx = None,
    test_idx = None
)

dict_16 = dict(
    dataset_name = 'wholesale_customers',
    dataset_file_path = 'http://archive.ics.uci.edu/ml/machine-learning-databases/00292/Wholesale%20customers%20data.csv',
    dataset_column_names = None,
    datset_header = 0,
    dataset_index_col = None,
    skiprows = None,
    decimal =  '.',
    sep= ",",
    target_column_name = ['Region'],
    input_dimension = 6,
    output_dimension = 3,
    drop_column = True,
    redundant_columns = ['Channel'],
    do_onehot_encoding = True,
    is_regression = False,
    training_idx = None,
    test_idx = None
)


dict_list = [dict_1, dict_2, dict_3, dict_4, dict_5, dict_6, dict_7, dict_8,
                 dict_9, dict_10, dict_11, dict_12, dict_13, dict_14, dict_15, dict_16]
datsets_dic = dict(
    balance_scale = dict_1,
    banknote_authentication = dict_2,
    blood_transformation = dict_3,
    climate = dict_4,
    contraceptive_method_choice = dict_5,
    electricity_grid_stability_classification = dict_6,
    electricity_grid_stability_regression = dict_7,
    letter_recognition = dict_8,
    magic_gamma_telescope = dict_9,
    parkinsons_telemonitoring = dict_10,
    red_wine_quality = dict_11,
    seeds = dict_12,
    spambase = dict_13,
    wall_following_robot = dict_14,
    white_wine_quality = dict_15,
    wholesale_customers = dict_16,
)
with open("./datasets/datasets.json", "w") as f:
    json.dump(datsets_dic, f)


#%%