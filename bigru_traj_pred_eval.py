import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from utils import dataset_utils
import pickle

# 1. 讀取預處理資料
import os
PROCESSED_DATA_PATH = 'processed_cargo_data.npz'
print(f"正在從 {PROCESSED_DATA_PATH} 載入預處理資料...")
with np.load(PROCESSED_DATA_PATH) as data:
    X_train = data['X_train']
    y_train = data['y_train']
    X_test = data['X_test']
    y_test = data['y_test']
    X_mean = data['X_mean']
    X_std = data['X_std']
print("成功載入預處理資料。")
print(f'訓練樣本數: {len(X_train)}')
print(f'測試樣本數: {len(X_test)}')