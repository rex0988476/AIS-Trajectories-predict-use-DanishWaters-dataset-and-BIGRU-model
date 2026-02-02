import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from utils import dataset_utils
import pickle

# 參數設定
info_file = 'data/Unlabelled Data/datasetInfo_AIS_Custom_01062021_30112021_CarFisHigMilPasPleSaiTan_600_43200_120.pkl'
shiptype_target = 70  # 最多的船型編號
seq_len = 5
feature_cols = ['lat', 'lon', 'speed', 'course']
train_ratio = 0.8
batch_size = 64
num_epochs = 20
lr = 1e-3

def extract_sequences(data, shiptypes):
    X, y = [], []
    for traj, st in zip(data, shiptypes):
        if st != shiptype_target:
            continue
        if len(traj) < seq_len + 1:
            continue
        for i in range(len(traj) - seq_len):
            X.append(traj[i:i+seq_len])
            y.append(traj[i+seq_len])
    return np.array(X), np.array(y)

# 讀取資料
raw_data, params, mmsis, shiptypes, lengths = dataset_utils.readDataset(info_file)

# 提取特徵
data_features = [traj[:, :4] for traj in raw_data]  # lat, lon, speed, course
X, y = extract_sequences(data_features, shiptypes)

# 切分訓練/測試
num_samples = len(X)
indices = np.arange(num_samples)
np.random.shuffle(indices)
train_size = int(num_samples * train_ratio)
train_idx, test_idx = indices[:train_size], indices[train_size:]
X_train, y_train = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]

# PyTorch Dataset
class TrajectoryDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_dataset = TrajectoryDataset(X_train, y_train)
test_dataset = TrajectoryDataset(X_test, y_test)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size)

# BiGRU Model
class BiGRU(nn.Module):
    def __init__(self, input_size=4, hidden_size=64, num_layers=2, output_size=4):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_size * 2, output_size)
    def forward(self, x):
        out, _ = self.gru(x)
        out = out[:, -1, :]  # 取最後一個時間步
        out = self.fc(out)
        return out

model = BiGRU()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
criterion = nn.MSELoss()

# 訓練流程
for epoch in range(num_epochs):
    model.train()
    train_loss = 0
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        output = model(X_batch)
        loss = criterion(output, y_batch)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * X_batch.size(0)
    train_loss /= len(train_loader.dataset)
    print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.6f}")

# 測試流程
model.eval()
test_loss = 0
with torch.no_grad():
    for X_batch, y_batch in test_loader:
        output = model(X_batch)
        loss = criterion(output, y_batch)
        test_loss += loss.item() * X_batch.size(0)
test_loss /= len(test_loader.dataset)
print(f"Test Loss: {test_loss:.6f}")
