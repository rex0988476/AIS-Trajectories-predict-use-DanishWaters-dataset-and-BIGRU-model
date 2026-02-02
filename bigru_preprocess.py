import numpy as np
from utils import dataset_utils

# 參數設定
info_file = 'data/Unlabelled Data/datasetInfo_AIS_Custom_01062021_30112021_CarFisHigMilPasPleSaiTan_600_43200_120.pkl'
shiptype_target = 70  # 最多的船型編號
seq_len = 5
feature_cols = ['lat', 'lon', 'speed', 'course']
train_ratio = 0.8

# --- 控制開關：是否載入已處理好的資料 ---
import os
LOAD_PREPROCESSED_DATA = True
PROCESSED_DATA_PATH = 'processed_cargo_data.npz'

if LOAD_PREPROCESSED_DATA and os.path.exists(PROCESSED_DATA_PATH):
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

else:
    print("未找到預處理資料或開關已關閉，正在重新執行資料清洗與拆分...")

    # 讀取資料
    print('讀取資料...')
    raw_data, params, mmsis, shiptypes, lengths = dataset_utils.readDataset(info_file)

    # 資料清洗：刪除有缺失值的軌跡
    print(f'清洗前總軌跡數量: {len(raw_data)}')
    clean_data = []
    clean_shiptypes = []
    for traj, st in zip(raw_data, shiptypes):
        df = None
        try:
            df = traj if isinstance(traj, np.ndarray) else np.array(traj)
            # 檢查是否有缺失值
            if np.isnan(df[:, :4]).any():
                continue
            clean_data.append(df)
            clean_shiptypes.append(st)
        except Exception as e:
            continue
    print(f'清洗後總軌跡數量: {len(clean_data)}')

    #只保留船型為 shiptype_target 的軌跡
    clean_data = [traj for traj, st in zip(clean_data, clean_shiptypes) if st == shiptype_target]
    clean_shiptypes = [st for st in clean_shiptypes if st == shiptype_target]
    print(f'只保留船型為 {shiptype_target} 的軌跡數量: {len(clean_data)}')

    #只保留1/4的軌跡數量
    print(f'取樣前軌跡數量: {len(clean_data)}')
    clean_data = clean_data[::4]
    clean_shiptypes = clean_shiptypes[::4]
    print(f'取樣後軌跡數量: {len(clean_data)}')

    # 依軌跡分割 clean_data 為訓練集和測試集
    from sklearn.model_selection import train_test_split
    traj_indices = np.arange(len(clean_data))
    train_traj_idx, test_traj_idx = train_test_split(traj_indices, train_size=train_ratio, random_state=42)
    X_train, y_train, X_test, y_test = [], [], [], []
    for i in train_traj_idx:
        traj = clean_data[i][:, :4]  # 只取特徵
        if len(traj) < seq_len + 1:
            continue
        for j in range(len(traj) - seq_len):
            X_train.append(traj[j:j+seq_len])
            y_train.append(traj[j+seq_len])
    for i in test_traj_idx:
        traj = clean_data[i][:, :4]
        if len(traj) < seq_len + 1:
            continue
        for j in range(len(traj) - seq_len):
            X_test.append(traj[j:j+seq_len])
            y_test.append(traj[j+seq_len])
    X_train, y_train = np.array(X_train), np.array(y_train)
    X_test, y_test = np.array(X_test), np.array(y_test)
    print(f'訓練集軌跡數: {len(train_traj_idx)}, 訓練樣本數: {len(X_train)}')
    print(f'測試集軌跡數: {len(test_traj_idx)}, 測試樣本數: {len(X_test)}')

    # 正規化（僅用訓練集統計）
    X_mean = np.mean(X_train, axis=(0, 1))
    X_std = np.std(X_train, axis=(0, 1))
    print('正規化前 X_train 統計:', 'mean:', np.mean(X_train), 'std:', np.std(X_train))
    print('正規化前 X_test 統計:', 'mean:', np.mean(X_test), 'std:', np.std(X_test))
    X_train = (X_train - X_mean) / X_std
    y_train = (y_train - X_mean) / X_std
    X_test = (X_test - X_mean) / X_std
    y_test = (y_test - X_mean) / X_std
    print('正規化後 X_train 統計:', 'mean:', np.mean(X_train), 'std:', np.std(X_train))
    print('正規化後 X_test 統計:', 'mean:', np.mean(X_test), 'std:', np.std(X_test))

    # 統計軌跡數與序列樣本數
    print(f'總軌跡數: {len(clean_data)}')
    print(f'總序列樣本數: {len(X_train) + len(X_test)}')

    # --- 新增：保存處理好的資料 ---
    print(f"正在將處理好的資料保存至 {PROCESSED_DATA_PATH}...")
    np.savez(
        PROCESSED_DATA_PATH,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        X_mean=X_mean,
        X_std=X_std
    )
    print("資料保存成功。")
