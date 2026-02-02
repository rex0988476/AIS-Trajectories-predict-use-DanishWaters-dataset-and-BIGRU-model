import numpy as np
from utils import dataset_utils

# 指定未標記資料的 datasetInfo 檔案
filename = 'data/Unlabelled Data/datasetInfo_AIS_Custom_01062021_30112021_CarFisHigMilPasPleSaiTan_600_43200_120.pkl'

# 讀取整個資料集
data, params, mmsis, shiptypes, lengths = dataset_utils.readDataset(filename)

# 統計每個船型的軌跡數
unique_shiptypes, counts = np.unique(shiptypes, return_counts=True)

# 找出軌跡數最多的船型
max_count_idx = np.argmax(counts)
most_common_shiptype = unique_shiptypes[max_count_idx]
most_common_count = counts[max_count_idx]

print("各船型編號及其軌跡數：")
for st, cnt in zip(unique_shiptypes, counts):
    print(f"Shiptype: {st}, Count: {cnt}")

print(f"\n軌跡數最多的船型編號為: {most_common_shiptype}，共有 {most_common_count} 條軌跡")