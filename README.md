# IoT Botnet Detection Comparison - Multi-Source Generalization

## Overview

This project compares several machine learning and deep learning model combinations for detecting IoT botnet traffic across different smart devices. The main goal is to test whether a model trained on one IoT device can generalize to traffic from another device.

The script trains on the `Danmini_Doorbell` dataset, creates a baseline using withheld data from that same source device, and then evaluates the trained models on a user-selected target device that was not used during training.

This project is useful because IoT security models often perform well on the device they were trained on, but real-world deployment requires the model to detect malicious traffic on devices with different traffic patterns.

## Project Goal

The project answers the question:

> Can botnet detection models trained on one IoT device still identify malicious traffic on other IoT devices?

To explore this, the project compares:

- Random Forest
- XGBoost
- Random Forest combined with MLP
- Random Forest combined with CNN-LSTM
- XGBoost combined with MLP
- XGBoost combined with CNN-LSTM

The script reports each model combination's accuracy and inference time.

## Dataset Structure

The script expects a `data` folder in the same directory as `projectCode.py`.

Your project folder should look like this:

```text
IoT_Botnet_Project_With_Dataset/
│
├── projectCode.py
├── README.md
├── requirements.txt
└── data/
    ├── Danmini_Doorbell/
    │   ├── benign_traffic.csv
    │   ├── gafgyt_attacks/
    │   │   └── *.csv
    │   └── mirai_attacks/
    │       └── *.csv
    │
    ├── Ecobee_Thermostat/
    ├── Ennio_Doorbell/
    ├── Philips_B120N10_Baby_Monitor/
    ├── Provision_PT_737E_Security_Camera/
    ├── Provision_PT_838_Security_Camera/
    ├── Samsung_SNH_1011_N_Webcam/
    ├── SimpleHome_XCS7_1002_WHT_Security_Camera/
    └── SimpleHome_XCS7_1003_WHT_Security_Camera/
```

Each device folder should contain benign traffic and attack traffic. Benign traffic is labeled as `0`, while all Gafgyt and Mirai attack traffic is labeled as `1` inside the script.

## How the Program Works

### 1. Load training data

The program first loads traffic from the source device:

```text
Danmini_Doorbell
```

It reads:

- `benign_traffic.csv`
- all CSV files in `gafgyt_attacks/`
- all CSV files in `mirai_attacks/`

### 2. Label the data

The script automatically adds a label column:

- `0` = benign traffic
- `1` = botnet attack traffic

### 3. Split the source data

The source device data is split into training and testing sets. The testing split is used as the baseline because it comes from the same device used during training.

### 4. Select the top 20 features

The program uses `SelectKBest` with ANOVA F-value scoring to keep the 20 most useful features for classification.

### 5. Scale the features

The selected features are standardized with `StandardScaler` so that the models train on normalized input values.

### 6. Train the models

The script trains:

- Random Forest
- XGBoost
- MLP neural network
- CNN-LSTM neural network

The deep learning models are built with PyTorch.

### 7. Evaluate model combinations

The program evaluates the models individually and in combined pairs. For combined models, the script averages the machine learning model's prediction probability with the deep learning model's prediction probability, then converts the final result into a benign or attack prediction.

### 8. Test on an unseen device

After training, the program asks the user to choose one of the target devices. This tests how well the trained models generalize to another IoT device.

## Available Target Devices

When the script runs, it allows testing on one of the following devices:

1. Ecobee_Thermostat
2. Ennio_Doorbell
3. Philips_B120N10_Baby_Monitor
4. Provision_PT_737E_Security_Camera
5. Provision_PT_838_Security_Camera
6. Samsung_SNH_1011_N_Webcam
7. SimpleHome_XCS7_1002_WHT_Security_Camera
8. SimpleHome_XCS7_1003_WHT_Security_Camera

## Requirements

Install the dependencies listed in `requirements.txt`:

```text
pandas
numpy
scikit-learn
xgboost
torch
torchvision
torchaudio
```

Python 3.9 or newer is recommended.

## Installation

Clone the repository:

```bash
git clone https://github.com/daniellovelady/IoT_Botnet_Project_With_Dataset.git
cd IoT_Botnet_Project_With_Dataset
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## Running the Project

Run the script with:

```bash
python projectCode.py
```

The program will train the models, print baseline results, and then ask you to choose a target device for cross-device testing.

Example prompt:

```text
Enter the number of the device you want to test on (1-8):
```

Enter the number of the device you want to test, then press Enter.

## Output

The final report prints results like this:

```text
MULTI-SOURCE GENERALIZATION REPORT
Trained On: Danmini_Doorbell

=== Tested On: Combined Source Baseline ===
Random Forest              | Accuracy: 0.xxxx | Time: 0.xxxx s
XGBoost                    | Accuracy: 0.xxxx | Time: 0.xxxx s
Random Forest & MLP        | Accuracy: 0.xxxx | Time: 0.xxxx s
Random Forest & CNN-LSTM   | Accuracy: 0.xxxx | Time: 0.xxxx s
XGBoost & MLP              | Accuracy: 0.xxxx | Time: 0.xxxx s
XGBoost & CNN-LSTM         | Accuracy: 0.xxxx | Time: 0.xxxx s

=== Tested On: Selected Target Device ===
...
```

The baseline results show performance on withheld data from the training device. The target device results show how well the model performs on a different IoT device.

## Why Cross-Device Testing Matters

Testing on a different device is important because IoT devices do not all communicate in the same way. A model may learn patterns specific to one camera, thermostat, or doorbell instead of learning general botnet behavior. Cross-device evaluation helps show whether the model is actually detecting malicious behavior or simply memorizing one device's traffic patterns.

## Current Limitations

- The current version trains only on `Danmini_Doorbell` as the source device.
- The script evaluates one selected target device per run.
- The deep learning models train for only 3 epochs, which keeps runtime shorter but may limit performance.
- The project reports accuracy and inference time, but additional metrics such as precision, recall, F1-score, and confusion matrices would give a fuller view of performance.
- The current script runs on CPU.

## Future Improvements

Possible improvements include:

- Train on multiple source devices instead of only one.
- Test all target devices automatically in one run.
- Add precision, recall, F1-score, and confusion matrix results.
- Save results to a CSV file for easier comparison.
- Add charts showing model accuracy across devices.
- Increase the number of training epochs for the PyTorch models.
- Add command-line arguments for selecting source and target devices.
- Add GPU support when available.

## Technologies Used

- Python
- pandas
- NumPy
- scikit-learn
- XGBoost
- PyTorch

## Team

- Hunter McMahon
- Daniel Lovelady
