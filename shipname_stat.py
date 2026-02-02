import os
import pickle
from collections import Counter
from utils.dataset_utils import convertShipTypeToName

# 設定未標記資料的路徑
unlabelled_dir = "data/Unlabelled Data"
# 只選擇 .pkl 且不是 datasetInfo 開頭的檔案
data_files = [f for f in os.listdir(unlabelled_dir) if f.endswith('.pkl') and not f.startswith('datasetInfo')]

shiptype_counter = Counter()

for file in data_files:
    with open(os.path.join(unlabelled_dir, file), "rb") as f:
        params = pickle.load(f)
    datapath = params['dataFileName']
    indicies = params['indicies']
    for idx in indicies:
        with open(datapath, "rb") as data_f:
            data_f.seek(idx)
            track = pickle.load(data_f)
        shiptype_name = convertShipTypeToName(str(track['shiptype']))
        shiptype_counter[shiptype_name] += 1

# 統計結果
print("船名統計：")
for name, count in shiptype_counter.most_common():
    print(f"{name}: {count}")

# 找出最多的船名
most_common_shiptype = shiptype_counter.most_common(1)[0][0]
print(f"\n軌跡數最多的船名：{most_common_shiptype}")