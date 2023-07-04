#%%
import numpy as np
from sklearn.model_selection import PredefinedSplit

X = np.array([[1, 2], [3, 4], [1, 2], [3, 4]])
y = np.array([0, 0, 1, 1])
test_fold = [0, 1, 2, 1]
ps = PredefinedSplit(test_fold)
ps.get_n_splits()
print(ps)
for i, (train_index, test_index) in enumerate(ps.split()):
    print(f"Fold {i}:")
    print(f"  Train: index={train_index}")
    print(f"  Test:  index={test_index}")

#%%
def creat_test_fold_idx(numb_folds: int, features: np.array) -> list:
    test_folder_lst = []
    data_inst = features.shape[0]
    for sample_idx in enumerate(data_inst):
    