import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# 檢查 GPU 狀態並設定 device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('是否有可用的 GPU:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('目前使用的 GPU:', torch.cuda.get_device_name(0))
else:
    print('目前使用 CPU')

# 0. 參數設定
batch_size = 64
num_epochs = 50
lr = 1e-3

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

# 2. 定義 Dataset 與 DataLoader
# 建立 PyTorch 的 Dataset 與 DataLoader 以便訓練和測試。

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

# 3. 定義 BiGRU 模型
# 使用 PyTorch 定義雙向 GRU 模型結構。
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

model = BiGRU().to(device)

total_params = sum(p.numel() for p in model.parameters())
print(f"模型總參數量: {total_params}")
for p in model.parameters():
    if p.requires_grad:
        print(f"可訓練參數量: {p.numel()}")

# 5. 設定訓練參數
# 設定損失函數、優化器、學習率等訓練參數。

optimizer = torch.optim.Adam(model.parameters(), lr=lr)
criterion = nn.MSELoss()

# 6. 訓練模型
# 編寫訓練循環，對模型進行訓練並記錄損失。

for epoch in range(num_epochs):
    model.train()
    train_loss = 0
    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        optimizer.zero_grad()
        output = model(X_batch)
        loss = criterion(output, y_batch)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * X_batch.size(0)
    train_loss /= len(train_loader.dataset)
    print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.6f}")

# 7. 評估模型性能
# 在測試集上評估模型性能，輸出損失。

model.eval()
test_loss = 0
with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        output = model(X_batch)
        loss = criterion(output, y_batch)
        test_loss += loss.item() * X_batch.size(0)
test_loss /= len(test_loader.dataset)
print(f"Test Loss: {test_loss:.6f}")

# 8. 保存模型
# 保存訓練好的模型權重到檔案。

import datetime
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
torch.save(model.state_dict(), f'bigru_cargo_{timestamp}.pth')
print(f'模型已保存至 bigru_cargo_{timestamp}_b{batch_size}_e{num_epochs}_l{lr}.pth')