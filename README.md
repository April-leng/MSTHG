# Multi-Source Information Driven Spatio-Temporal Hypergraph Learning for Traffic Forecasting

This repository contains the official PyTorch implementation for the paper/project: "Multi-Source Information Driven Spatio-Temporal Hypergraph Learning for Traffic Forecasting". The model, MSTHG, is designed to capture complex spatial-temporal dependencies in traffic data by fusing periodicity-based information within a dynamic hypergraph neural network framework.

## Model Overview

The core idea of MSTHG is to leverage a multi-source information-driven approach to model spatio-temporal dependencies:

* **Trend-based Hypergraph**: Constructed using **Mutual Information (MI)** to capture the non-linear similarity in traffic patterns (trends) between nodes.
* **Periodicity-based Features**: Extracted using **Fast Fourier Transform (FFT)** to quantify the daily and weekly periodic characteristics of each node.
* **Adaptive Fusion**: The model adaptively learns the weights of hyperedges and fuses spatial, temporal, trend, and periodicity information through an enhanced hypergraph convolution layer and a temporal module based on GRU and MLP.

## File Structure

The repository is organized as follows:

```
MSTHG/
│
├── Data/
│   └── PEMS07/
│       ├── PEMS07.csv      # Distance matrix file
│       └── PEMS07.npz      # Traffic data file
│
├── layers.py               # Defines custom model layers (e.g., EnhancedHypergraphConv)
├── model.py                # Defines the main MSTHG model architecture
├── utils.py                # Contains utility functions for data loading, processing, and evaluation
├── train.py                # Main script for training and evaluating the model
└── README.md               # This file
```

## Requirements

To run this project, you need the following libraries installed. Using a virtual environment (e.g., conda) is highly recommended.

* Python 3.10.13
* PyTorch 2.5.1
* NumPy 2.2.6
* SciPy 1.15.2
* scikit-learn 1.7.2

## Usage

### 1. Data Preparation
Place the traffic dataset files (`.npz`) and distance matrix files (`.csv`) into the `Data/<Dataset_Name>/` directory, as shown in the file structure.

### 2. Training the Model
You can start training the model by running the `train.py` script.

```bash
python train.py --device 0 --data_path ./Data/PEMS07/PEMS07.npz --dist_path ./Data/PEMS07/PEMS07.csv
```

You can customize the training process with various arguments:

* `--epochs`: Number of training epochs (default: 110)
* `--batch_size`: Batch size for training (default: 32)
* `--lr`: Learning rate (default: 5e-4)
* `--k`: Number of neighbors for hypergraph construction (default: 8)

For a full list of options, please refer to the `train.py` script.

## Results

After training, the model's performance on the test set will be printed to the console. The evaluation metrics include Mean Absolute Error (MAE), Mean Absolute Percentage Error (MAPE), and Root Mean Squared Error (RMSE).
