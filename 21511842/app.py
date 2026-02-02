import pickle
import pandas as pd
import os

# 指定資料檔案位置
info_path = 'datasetInfo_AIS_Custom_01062021_30112021_CarFisHigMilPasPleSaiTan_600_43200_120.pkl'
data_path = 'data_AIS_Custom_01062021_30112021_CarFisHigMilPasPleSaiTan_600_43200_120.pkl'

# 讀取 datasetInfo 檔案
with open(info_path, 'rb') as f:
    info = pickle.load(f)

# 讀取 data 檔案（軌跡本體）
with open(data_path, 'rb') as f:
    trajectories = pickle.load(f)

# 取得 test 軌跡索引與異常標籤
test_idxs = info['testIndicies']
labels = info['outlierLabels']  # 與 test_idxs 的 index 對應

# 建立輸出資料夾
output_dir = './test_trajectories_csv'
os.makedirs(output_dir, exist_ok=True)

# 遍歷所有 test 軌跡並儲存成 CSV
for i, idx in enumerate(test_idxs):
    traj = trajectories[idx]
    df = pd.DataFrame(traj, columns=['lat', 'lon', 'sog', 'cog', 'heading', 'timestamp', 'mmsi'])
    df['label'] = labels[idx]
    df.to_csv(os.path.join(output_dir, f"test_traj_{i:04d}.csv"), index=False)

print(f"✅ 共匯出 {len(test_idxs)} 筆 test 軌跡至資料夾：{output_dir}")
