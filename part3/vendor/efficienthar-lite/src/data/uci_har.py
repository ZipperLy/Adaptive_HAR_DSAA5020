"""
UCI-HAR Dataset Loader

The UCI-HAR dataset contains accelerometer and gyroscope data from 30 subjects
performing 6 activities: WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, 
SITTING, STANDING, LAYING

Data is pre-segmented into 128-sample windows at 50Hz (2.56 seconds each)
"""

import os
import numpy as np
import urllib.request
import zipfile
from pathlib import Path


UCI_HAR_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip"

ACTIVITY_LABELS = {
    1: 'WALKING',
    2: 'WALKING_UPSTAIRS', 
    3: 'WALKING_DOWNSTAIRS',
    4: 'SITTING',
    5: 'STANDING',
    6: 'LAYING'
}


def download_uci_har(data_dir: str = "datasets") -> str:
    """Download UCI-HAR dataset if not present."""
    data_path = Path(data_dir)
    dataset_path = data_path / "UCI HAR Dataset"
    
    if dataset_path.exists():
        print(f"Dataset already exists at {dataset_path}")
        return str(dataset_path)
    
    data_path.mkdir(parents=True, exist_ok=True)
    zip_path = data_path / "uci_har.zip"
    
    print(f"Downloading UCI-HAR dataset...")
    urllib.request.urlretrieve(UCI_HAR_URL, zip_path)
    
    print(f"Extracting...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(data_path)
    
    zip_path.unlink()  # Remove zip file
    print(f"Dataset extracted to {dataset_path}")
    return str(dataset_path)


def load_signals(dataset_path: str, subset: str) -> np.ndarray:
    """
    Load all signal files for a given subset (train/test).
    
    Returns shape: (n_samples, 128, 9) for 9 signal channels
    """
    signals = []
    signal_types = [
        'body_acc_x', 'body_acc_y', 'body_acc_z',
        'body_gyro_x', 'body_gyro_y', 'body_gyro_z',
        'total_acc_x', 'total_acc_y', 'total_acc_z'
    ]
    
    signal_dir = Path(dataset_path) / subset / "Inertial Signals"
    
    for signal_type in signal_types:
        filepath = signal_dir / f"{signal_type}_{subset}.txt"
        signal_data = np.loadtxt(filepath)
        signals.append(signal_data)
    
    # Stack to shape (n_samples, 128, 9)
    return np.stack(signals, axis=-1)


def load_uci_har(data_dir: str = "datasets", download: bool = True) -> dict:
    """
    Load UCI-HAR dataset.
    
    Args:
        data_dir: Directory containing/to contain the dataset
        download: Whether to download if not present
        
    Returns:
        Dictionary with keys:
        - X_train: (7352, 128, 9) - training signals
        - y_train: (7352,) - training labels (0-5)
        - X_test: (2947, 128, 9) - test signals  
        - y_test: (2947,) - test labels (0-5)
        - subject_train: (7352,) - subject IDs for training
        - subject_test: (2947,) - subject IDs for test
        - activity_labels: dict mapping 0-5 to activity names
    """
    dataset_path = Path(data_dir) / "UCI HAR Dataset"
    
    if not dataset_path.exists():
        if download:
            download_uci_har(data_dir)
        else:
            raise FileNotFoundError(f"Dataset not found at {dataset_path}")
    
    print("Loading UCI-HAR dataset...")
    
    # Load signals
    X_train = load_signals(str(dataset_path), "train")
    X_test = load_signals(str(dataset_path), "test")
    
    # Load labels (convert to 0-indexed)
    y_train = np.loadtxt(dataset_path / "train" / "y_train.txt").astype(int) - 1
    y_test = np.loadtxt(dataset_path / "test" / "y_test.txt").astype(int) - 1
    
    # Load subject IDs
    subject_train = np.loadtxt(dataset_path / "train" / "subject_train.txt").astype(int)
    subject_test = np.loadtxt(dataset_path / "test" / "subject_test.txt").astype(int)
    
    # Create 0-indexed activity labels
    activity_labels = {i-1: name for i, name in ACTIVITY_LABELS.items()}
    
    print(f"Loaded: X_train={X_train.shape}, X_test={X_test.shape}")
    print(f"Classes: {list(activity_labels.values())}")
    
    return {
        'X_train': X_train,
        'y_train': y_train,
        'X_test': X_test,
        'y_test': y_test,
        'subject_train': subject_train,
        'subject_test': subject_test,
        'activity_labels': activity_labels,
        'n_classes': 6,
        'window_size': 128,
        'n_channels': 9,
        'sampling_rate': 50  # Hz
    }


def get_6channel_data(data: dict) -> dict:
    """
    Extract only accelerometer and gyroscope (6 channels) from full 9-channel data.
    Removes total_acc which is redundant with body_acc for most purposes.
    """
    # Channels: body_acc (0,1,2), body_gyro (3,4,5), total_acc (6,7,8)
    # Keep only first 6 channels
    return {
        **data,
        'X_train': data['X_train'][:, :, :6],
        'X_test': data['X_test'][:, :, :6],
        'n_channels': 6
    }


if __name__ == "__main__":
    # Quick test
    data = load_uci_har()
    print(f"\nDataset summary:")
    print(f"  Train samples: {len(data['X_train'])}")
    print(f"  Test samples: {len(data['X_test'])}")
    print(f"  Window size: {data['window_size']}")
    print(f"  Channels: {data['n_channels']}")
    print(f"  Classes: {data['n_classes']}")
    
    # Class distribution
    print(f"\nClass distribution (train):")
    for i, name in data['activity_labels'].items():
        count = np.sum(data['y_train'] == i)
        print(f"  {name}: {count} ({count/len(data['y_train'])*100:.1f}%)")
