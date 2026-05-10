# IoT Botnet Detection Comparison - Multi-Source Generalization
# Team: Hunter McMahon and Daniel Lovelady

import os
import time
import gc
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import xgboost as xgb
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

torch_device = torch.device('cpu')
keras_available = True

class MLPModel(nn.Module):
    def __init__(self, input_dim):
        super(MLPModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.dropout1 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout1(x)
        x = torch.relu(self.fc2(x))
        x = torch.sigmoid(self.fc3(x))
        return x

class CNNLSTMModel(nn.Module):
    def __init__(self, input_dim):
        super(CNNLSTMModel, self).__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=3, padding=1)
        self.maxpool = nn.MaxPool1d(kernel_size=2)
        self.lstm = nn.LSTM(32, 25, batch_first=True)  # Input size is 32 channels from Conv1D
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(25, 1)
    
    def forward(self, x):
        x = x.unsqueeze(1)  # Add channel dimension
        x = torch.relu(self.conv1(x))
        x = self.maxpool(x)
        x = x.transpose(1, 2)  # Reshape for LSTM
        x, _ = self.lstm(x)
        x = x[:, -1, :]  # Take last LSTM output
        x = self.dropout(x)
        x = torch.sigmoid(self.fc(x))
        return x

print("Starting Multi-Source Cross-Device Evaluation Pipeline...")

script_dir = os.path.dirname(os.path.abspath(__file__))
base_data_dir = os.path.join(script_dir, "data")

#training
SOURCE_DEVICES = [
    "Danmini_Doorbell"

]

#testing
TARGET_DEVICES = [
    "Ecobee_Thermostat",
    "Ennio_Doorbell",
    "Philips_B120N10_Baby_Monitor",
    "Provision_PT_737E_Security_Camera",
    "Provision_PT_838_Security_Camera",
    "Samsung_SNH_1011_N_Webcam",
    "SimpleHome_XCS7_1002_WHT_Security_Camera",
    "SimpleHome_XCS7_1003_WHT_Security_Camera"
]


def load_device_data(device_name):

    device_dir = os.path.join(base_data_dir, device_name)
    if not os.path.exists(device_dir):
        print(f"  -> WARNING: Could not find {device_dir}")
        return None, None

    df_list = []

    benign_path = os.path.join(device_dir, "benign_traffic.csv")
    if os.path.exists(benign_path):
        df_benign = pd.read_csv(benign_path)
        df_benign["label"] = 0
        df_list.append(df_benign)

    attack_folders = ["gafgyt_attacks", "mirai_attacks"]
    for folder in attack_folders:
        folder_path = os.path.join(device_dir, folder)
        if os.path.exists(folder_path):
            for file_name in os.listdir(folder_path):
                if file_name.endswith(".csv"):
                    df_botnet = pd.read_csv(os.path.join(folder_path, file_name))
                    df_botnet["label"] = 1
                    df_list.append(df_botnet)

    if not df_list:
        return None, None

    df = pd.concat(df_list, ignore_index=True)
    X = df.drop(columns=["label"]).values
    y = df["label"].values


    del df, df_list
    gc.collect()

    return X, y



print(f"\n{'=' * 50}")
print(f"PHASE 1: TRAINING ON COMBINED SOURCES")
print(f"{'=' * 50}")

X_source_list = []
y_source_list = []


for source in SOURCE_DEVICES:
    print(f"Loading Source Data: {source}")
    X_dev, y_dev = load_device_data(source)
    if X_dev is not None:
        X_source_list.append(X_dev)
        y_source_list.append(y_dev)
        print(f"  -> Added {X_dev.shape[0]} rows.")

if not X_source_list:
    raise FileNotFoundError("Could not load data for any source devices.")


print("\nStitching source datasets together...")
X_source_combined = np.vstack(X_source_list)
y_source_combined = np.concatenate(y_source_list)

print(f"Total Combined Training Rows: {X_source_combined.shape[0]}")


del X_source_list, y_source_list
gc.collect()

X_train, X_test, y_train, y_test = train_test_split(X_source_combined, y_source_combined, test_size=0.2,
                                                    random_state=42)


print("Selecting Top 20 Features based on Combined Source Data...")
selector = SelectKBest(score_func=f_classif, k=20)
X_train_selected = selector.fit_transform(X_train, y_train)
X_test_selected = selector.transform(X_test)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_selected)
X_test_scaled = scaler.transform(X_test_selected)

input_dim = X_train_scaled.shape[1]


print("Training Models (this will take a few minutes depending on data size)...")
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
xgb_model = xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42, n_jobs=-1)

mlp = None
cnn_lstm = None
if keras_available:
    mlp = MLPModel(input_dim).to(torch_device)
    cnn_lstm = CNNLSTMModel(input_dim).to(torch_device)
    
    # Convert data to PyTorch tensors
    X_train_tensor = torch.FloatTensor(X_train_scaled).to(torch_device)
    y_train_tensor = torch.FloatTensor(y_train.reshape(-1, 1)).to(torch_device)
    
    # Train MLP
    optimizer = optim.Adam(mlp.parameters(), lr=0.001)
    criterion = nn.BCELoss()
    mlp.train()
    for epoch in range(3):
        optimizer.zero_grad()
        outputs = mlp(X_train_tensor)
        loss = criterion(outputs, y_train_tensor)
        loss.backward()
        optimizer.step()
    mlp.eval()
    
    # Train CNN-LSTM
    optimizer = optim.Adam(cnn_lstm.parameters(), lr=0.001)
    cnn_lstm.train()
    for epoch in range(3):
        optimizer.zero_grad()
        outputs = cnn_lstm(X_train_tensor)
        loss = criterion(outputs, y_train_tensor)
        loss.backward()
        optimizer.step()
    cnn_lstm.eval()

rf.fit(X_train_scaled, y_train)
xgb_model.fit(X_train_scaled, y_train)


del X_source_combined, y_source_combined, X_train, y_train, X_train_selected, X_train_scaled
gc.collect()



def evaluate_combos(device_name, X_eval, y_eval):

    X_eval_selected = selector.transform(X_eval)
    X_eval_scaled = scaler.transform(X_eval_selected)

    results = []
    combinations = [
        ("Random Forest", rf, None, None),
        ("XGBoost", xgb_model, None, None)
    ]
    if keras_available and mlp is not None and cnn_lstm is not None:
        combinations.extend([
            ("Random Forest", rf, "MLP", mlp),
            ("Random Forest", rf, "CNN-LSTM", cnn_lstm),
            ("XGBoost", xgb_model, "MLP", mlp),
            ("XGBoost", xgb_model, "CNN-LSTM", cnn_lstm)
        ])

    for ml_name, ml_mod, dl_name, dl_mod in combinations:
        start = time.time()

        # Get ML predictions
        if hasattr(ml_mod, "predict_proba"):
            ml_pred = ml_mod.predict_proba(X_eval_scaled)[:, 1]
        elif isinstance(ml_mod, nn.Module):
            # PyTorch model
            with torch.no_grad():
                X_eval_tensor = torch.FloatTensor(X_eval_scaled).to(torch_device)
                ml_pred = ml_mod(X_eval_tensor).cpu().numpy().flatten()
        else:
            ml_pred = ml_mod.predict(X_eval_scaled)

        if dl_mod is None:
            final_preds = (ml_pred > 0.5).astype(int)
            combo_name = ml_name
        else:
            # Get DL predictions
            with torch.no_grad():
                X_eval_tensor = torch.FloatTensor(X_eval_scaled).to(torch_device)
                dl_pred = dl_mod(X_eval_tensor).cpu().numpy().flatten()
            combined = (ml_pred + dl_pred) / 2.0
            final_preds = (combined > 0.5).astype(int)
            combo_name = f"{ml_name} & {dl_name}"

        end = time.time()
        acc = accuracy_score(y_eval, final_preds)

        results.append({
            "Tested On": device_name,
            "Combination": combo_name,
            "Accuracy": acc,
            "Inference (s)": end - start
        })
    return results


global_results = []


print("\nEstablishing Baseline (Testing on withheld Source Data)...")
global_results.extend(evaluate_combos("Combined Source Baseline", X_test, y_test))


del X_test, y_test, X_test_selected, X_test_scaled
gc.collect()

print(f"\n{'=' * 50}")
print("PHASE 2: CROSS-DEVICE EVALUATION")
print(f"{'=' * 50}")

print("\nAvailable target devices for testing:")
for i, device in enumerate(TARGET_DEVICES):
    print(f"{i+1}. {device}")

while True:
    try:
        choice = int(input("\nEnter the number of the device you want to test on (1-8): ")) - 1
        if 0 <= choice < len(TARGET_DEVICES):
            selected_target = TARGET_DEVICES[choice]
            break
        else:
            print("Invalid choice. Please enter a number between 1 and 8.")
    except ValueError:
        print("Invalid input. Please enter a number.")

print(f"\nLoading unseen data from: {selected_target}")
X_target, y_target = load_device_data(selected_target)

if X_target is not None:
    print(f"Testing models against {X_target.shape[0]} unseen rows...")
    target_results = evaluate_combos(selected_target, X_target, y_target)
    global_results.extend(target_results)

    del X_target, y_target
    gc.collect()
else:
    print(f"Could not load data for {selected_target}. Exiting.")
    exit(1)


print("\n\n" + "#" * 80)
print(" " * 25 + "MULTI-SOURCE GENERALIZATION REPORT")
print(" " * 25 + f"Trained On: {', '.join(SOURCE_DEVICES)}")
print("#" * 80)

results_df = pd.DataFrame(global_results)


unique_devices = results_df["Tested On"].unique()
for dev in unique_devices:
    print(f"\n=== Tested On: {dev} ===")
    dev_data = results_df[results_df["Tested On"] == dev].sort_values(by="Accuracy", ascending=False)
    for index, row in dev_data.iterrows():
        print(f"  {row['Combination']:<25} | Accuracy: {row['Accuracy']:.4f} | Time: {row['Inference (s)']:.4f}s")